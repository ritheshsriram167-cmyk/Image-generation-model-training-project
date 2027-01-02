"""DDP rectified-flow training loop with background prefetch, async checkpoints, and NaN/OOM recovery."""
import copy
import gc
import errno
import threading
import inspect
import math
import os
import signal
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import pickle
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from src.config import latent_hw, record_timing, resolve_scratch, check_disk, cpu_count, worker_cpu_count, digest, patch_grid, read_json, write_json, validate_config, objective_tags
from src.train.schedule import Event, events, lr_at_step, periodic_events, trim_history
from src.data.shards import ShardStore
from src.data.worker import RealTextEncoder, RealVAE
from src.model.dit import build_dit, count_parameters
from src.model.flow import SCHFRCalibration, TrainingObjective, flow_losses
from src.model.sample import image_to_data_url
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import load_checkpoint, publish_verified_checkpoint, snapshot_checkpoint, unwrap_model, write_checkpoint, write_named_checkpoint
from src.train.evaluate import Evaluator, _maybe_empty_cache, append_history
from src.train.optim import CPUAdamW, CombinedOptimizer, EMAUpdater, build_optimizer


def _feistel_permute(idx: int, n: int, seed: int) -> int:
    """Bijective 4-round Feistel permutation with cycle-walking for huge datasets (n > 10M)."""
    if n <= 1:
        return 0
    bits = (n - 1).bit_length()
    half_bits = (bits + 1) // 2
    mask = (1 << half_bits) - 1
    x = idx
    while True:
        left = (x >> half_bits) & mask
        right = x & mask
        for r in range(4):
            h = ((right * 2654435761) ^ (seed + r * 0x9E3779B9)) & 0xFFFFFFFF
            h = ((h ^ (h >> 16)) * 0x45D9F3B) & mask
            left, right = right, left ^ h
        cand = (left << half_bits) | right
        if cand < n:
            return cand
        x = cand


class _StepShardDataset(Dataset):
    """Yields true seeded per-epoch shuffled (mean, logvar, emb) tuples from memory-mapped shards."""

    def __init__(self, data_run_dir: Path, manifest: dict, c: dict, rank: int, world: int, start_pos: int):
        self.data_run_dir = data_run_dir
        self.manifest = {"shards": manifest["shards"]}
        self.group_reads = c["train"].get("group_shard_reads")
        self.repa = float(c["train"].get("repa_weight", 0.0)) > 0.0
        self.read_dino = torch.ones((), dtype=torch.bool) if self.repa else None
        shard_names = {name: name for name in manifest["shards"]}
        self.items = [(shard_names[item["shard"]], item["row"], item.get("flip_ok", False))
                      for item in manifest["train_items"]]
        self.n = len(self.items)
        self.seed = int(c["train"]["seed"])
        self.flips = bool(c["data"]["flips"])
        self.drop_prob = float(c["train"]["caption_dropout"])
        self.rank = rank
        self.world = world
        self.start_pos = int(start_pos)
        self._store: ShardStore | None = None
        self._perm_epoch: int = -1
        self._perm = None

    def _get_store(self) -> ShardStore:
        if self._store is None:
            info = torch.utils.data.get_worker_info()
            nw = max(1, int(info.num_workers)) if info is not None else 1
            self._store = ShardStore(self.data_run_dir, self.manifest, num_workers=nw)
        return self._store

    def close(self) -> None:
        if self._store is not None:
            try:
                self._store.close()
            except Exception:
                pass
            self._store = None

    def __del__(self):
        self.close()

    def _epoch_index(self, epoch: int, offset: int) -> int:
        if self.n <= 1:
            return 0
        if self.n > 10_000_000:
            return _feistel_permute(offset, self.n, self.seed + epoch * 7919)
        if self._perm_epoch != epoch or self._perm is None:
            g = torch.Generator().manual_seed(self.seed + epoch * 7919 + 1)
            self._perm = torch.randperm(self.n, generator=g).numpy()
            self._perm_epoch = epoch
        return int(self._perm[offset])

    def __len__(self) -> int:
        return (1 << 62)  # sequential indices, epoch is derived from the durable cursor

    def __getitems__(self, indices):
        if not self.group_reads:
            return [self[i] for i in indices]
        # Resolve epoch permutations in cursor order before grouping disk reads.
        groups = {}
        for slot, idx in enumerate(indices):
            pos = self.start_pos + idx * self.world + self.rank
            epoch, offset = divmod(pos, self.n)
            entry = self.items[self._epoch_index(epoch, offset)]
            groups.setdefault(entry[0], []).append((slot, entry, epoch, offset))
        rows = [None] * len(indices)
        for group in groups.values():
            for slot, entry, epoch, offset in group:
                rows[slot] = self._read(entry, epoch, offset)
        return rows

    def __getitem__(self, idx: int) -> dict:
        global_pos = self.start_pos + idx * self.world + self.rank
        epoch, offset = divmod(global_pos, self.n)
        item_idx = self._epoch_index(epoch, offset)
        return self._read(self.items[item_idx], epoch, offset)

    def _read(self, entry, epoch, offset):
        rng = torch.Generator().manual_seed((self.seed + (epoch * self.n + offset) * 0x9E3779B97F4A7C15 + 3) % (1 << 64))
        store = self._get_store()
        u_flip, u_drop = torch.rand(2, generator=rng).tolist()
        shard, row, flip_ok = entry
        repa_on = self.repa and bool(self.read_dino) and store.has_dino(shard)
        # Only pair a flipped latent with a feature map computed from that same crop.
        do_flip = (self.flips and flip_ok and u_flip < 0.5 and store.has_flips(shard)
                   and (not repa_on or store.has_flip_dino(shard)))
        rec = store.get_item(shard, row, flipped=do_flip, with_dino=repa_on)
        emb = store.empty_emb if u_drop < self.drop_prob else rec["emb"]
        out = {"mean": rec["mean"], "logvar": rec["logvar"], "emb": emb}
        if "dino_patch" in rec:
            out["dino_patch"] = rec["dino_patch"]
        return out


def _collate_batch(rows: list[dict]) -> tuple:
    means = torch.stack([r["mean"] for r in rows], dim=0)
    logvars = torch.stack([r["logvar"] for r in rows], dim=0)
    embeddings = [r["emb"] for r in rows]
    lengths = torch.tensor([len(x) for x in embeddings])
    hidden = torch.nn.utils.rnn.pad_sequence(embeddings,batch_first=True).to(torch.float16)
    mask = torch.arange(hidden.shape[1])[None,:] < lengths[:,None]
    if all("dino_patch" in r for r in rows):
        dino = torch.stack([r["dino_patch"] for r in rows], dim=0)
        return means, logvars, hidden, mask, dino
    return means, logvars, hidden, mask


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cublas_status_alloc_failed" in msg
    return False


def _build_optimizer(net, t: dict, lr: float, amp: bool):
    return build_optimizer(net, t, lr, amp)


def _clear_opt_state(optimizer) -> None:
    if isinstance(optimizer, CombinedOptimizer):
        optimizer.adamw.state.clear()
        optimizer.muon.state.clear()
    elif isinstance(optimizer, CPUAdamW):
        optimizer.inner.state.clear()
        with torch.no_grad():
            for group in optimizer.param_groups:
                for live in group["params"]:
                    optimizer.master_map[id(live)].copy_(live)
    else:
        optimizer.state.clear()


def _grad_norm_and_clip(net, grad_clip: float | None) -> torch.Tensor:
    params = [p for p in net.parameters() if p.grad is not None]
    if not params:
        return torch.zeros((), device=next(net.parameters()).device, dtype=torch.float32)
    if grad_clip is not None and float(grad_clip) > 0.0:
        return torch.nn.utils.clip_grad_norm_(params, float(grad_clip), error_if_nonfinite=False)
    grads = [p.grad.detach() for p in params]
    if hasattr(torch, "_foreach_norm") and all(g.dtype == torch.float32 and g.device == grads[0].device for g in grads):
        return torch.stack(list(torch._foreach_norm(grads, 2.0))).norm(2)
    norms = [g.float().norm(2) for g in grads]
    return torch.stack(norms).norm(2)


def _resume_batch(train_dir: Path, manifest_hash: str, world: int, accum: int) -> int | None:
    """Reuse the training checkpoint batch when the local batch cache is missing."""
    from src.train.checkpoint import list_checkpoints
    candidates = list_checkpoints(train_dir) or [train_dir / "checkpoints" / "last.pt"]
    path = candidates[0]
    if not path.is_file() or path.is_symlink():
        return None
    try:
        # Read metadata without materializing optimizer and EMA tensors on each rank.
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        topology = (state.get("scheduler") or {}).get("topology") or {}
        bs = topology.get("batch")
        if (state.get("manifest_hash") == manifest_hash and topology.get("world") == world
                and topology.get("accum") == accum and type(bs) is int and 1 <= bs <= 192):
            return bs
    except (OSError, RuntimeError, ValueError, EOFError, TypeError, AttributeError, pickle.UnpicklingError):
        pass  # Full checkpoint validation still runs before any training update.
    return None


class _BatchMemoryError(RuntimeError):
    pass


def _estimate_image_flops(m: dict, seq_len: int) -> float:
    """Estimate useful forward+backward FLOPs per image (excluding recompute from grad_checkpointing)."""
    lh, lw = latent_hw(m)
    p = max(1, int(m.get("patch", 2)))
    n_img = patch_grid(lh, p) * patch_grid(lw, p)
    n_q = n_img + max(0, int(m.get("registers", 0)))
    w = int(m["width"])
    d = int(m["depth"])
    arch = str(m.get("architecture", "t4_dit_v2"))
    if arch == "nn4_umem":
        n_kv = max(0, int(m.get("mem_slots", 0))) + max(1, int(seq_len))
        hidden = max(64, ((int(w * float(m.get("mlp_ratio", 2.5))) + 63) // 64) * 64)
        lin_params = 8 * w * w + (3 * w * hidden)
        fwd = 2.0 * d * n_q * lin_params + 4.0 * d * n_q * (n_q + n_kv) * w + 2.0 * d * n_img * hidden * 9
    else:
        n_kv = max(1, int(seq_len))
        hidden = max(64, ((int(w * 8 / 3) + 63) // 64) * 64) if m.get("swiglu") else 4 * w
        lin_params = 8 * w * w + (3 * w * hidden if m.get("swiglu") else 2 * 4 * w * w)
        fwd = 2.0 * d * n_q * lin_params + 4.0 * d * n_q * (n_q + n_kv) * w
    return 3.0 * fwd


def _device_fp16_peak_tflops(device: torch.device) -> float | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    name = torch.cuda.get_device_name(device).lower()
    cap = torch.cuda.get_device_capability(device)
    if "t4" in name:
        return 65.0
    if "a100" in name:
        return 312.0
    if "l4" in name:
        return 121.0
    if "h100" in name:
        return 989.0
    if "p100" in name:
        return 21.2
    if cap[0] >= 8:
        return 150.0
    if cap == (7, 5):
        return 65.0
    return None


def choose_batch_size(c: dict, device: torch.device, *, world: int = 1, limit: int | None = None) -> int:
    """Resolve batch_per_gpu='auto' at worst-case text.max_tokens with fine-grained Tensor-Core candidates."""
    raw = c["train"]["batch_per_gpu"]
    if str(raw).isdigit():
        return max(1, int(raw))
    ceiling = 192 if limit is None else min(192, max(1, limit))
    if device.type != "cuda" or c.get("tiny"):
        return min(4, ceiling)
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    seq_len = int(c["text"]["max_tokens"])
    headroom_ratio = 0.12 if world > 1 else 0.10
    best = None
    best_tps = 0.0
    m = c["model"]
    tokens = math.prod(patch_grid(n, m["patch"]) for n in latent_hw(m))
    first = min(16, ceiling, max(1, 4096 // tokens))
    first = 1 << (first.bit_length() - 1)
    # Fine-grained Tensor-Core-friendly ladder so e.g. 12, 20, 24 are tested instead of skipping 16 -> 32.
    ladder = (1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192)
    candidates = [n for n in ladder if first <= n < ceiling]
    candidates.append(ceiling)
    fallback = first // 2
    declining = 0
    net = opt = ema_buf = ema_buf2 = None
    gc.collect()
    torch.cuda.empty_cache()
    while candidates:
        candidate = candidates.pop(0)
        z = h = mask = loss = dino = None
        try:
            torch.cuda.reset_peak_memory_stats(device)
            if net is None:
                repa = float(c["train"].get("repa_weight", 0.0)) > 0.0 or bool(m.get("repa"))
                net = build_dit(m, repa=repa).to(device)
                net.grad_checkpointing = bool(c["train"].get("grad_checkpointing", False))
                if not c["train"].get("ema_cpu", False):
                    ema_buf = copy.deepcopy(net).eval().requires_grad_(False)
                    if c["train"].get("dual_ema", False):
                        ema_buf2 = copy.deepcopy(net).eval().requires_grad_(False)
                opt = _build_optimizer(net, c["train"], 1e-4, True)
            z = torch.randn((candidate, 4, *latent_hw(m)), device=device, dtype=torch.float32)
            h = torch.randn((candidate, seq_len, m["text_dim"]), device=device, dtype=torch.float16)
            mask = torch.ones((candidate, seq_len), device=device, dtype=torch.bool)
            t = c["train"]
            if candidate >= 2 and t.get("caption_delta_weight", 0) > 0 and seq_len > 1:
                # Exercise similar but distinct caption pairs in the memory probe.
                h[1::2].mul_(0.2).add_(h[:candidate - candidate % 2:2])
            weight = float(t.get("repa_weight", 0.0))
            if weight > 0:
                dino = torch.randn((candidate, tokens, m.get("repa_dim", 768)), device=device, dtype=torch.float16)

            probe_cal = SCHFRCalibration(device)
            probe_scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=4096.0)

            def probe_loss(probe_idx: int):
                return flow_losses(
                    net, z, h, mask, dino_feats=dino, schfr_cal=probe_cal,
                    curriculum_alpha=0.5,
                    self_correct=probe_idx in (1, 3),
                    caption_delta_weight=float(t.get("caption_delta_weight", 0.0)),
                    defer_reduce=True,
                    loss_type=t["loss_type"], time_shift=t.get("time_shift", 0.0),
                    min_snr_gamma=t.get("min_snr_gamma", 0.0), direction_weight=t.get("direction_loss_weight", 0.0),
                    repa_weight=weight, use_repa=weight > 0,
                )[0]

            for pi in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = probe_loss(pi)
                probe_scaler.scale(loss).backward()
                probe_scaler.step(opt)
                probe_scaler.update()
                probe_cal.discard_pending()
            torch.cuda.synchronize(device)
            t0 = time.monotonic()
            for pi in range(2, 5):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = probe_loss(pi)
                probe_scaler.scale(loss).backward()
                probe_scaler.step(opt)
                probe_scaler.update()
                probe_cal.discard_pending()
            torch.cuda.synchronize(device)
            dt = max(time.monotonic() - t0, 1e-6)
            peak = torch.cuda.max_memory_allocated(device)
            free, _ = torch.cuda.mem_get_info(device)
            available = min(total_bytes, free + torch.cuda.memory_reserved(device))
            free_ratio = (available - peak) / total_bytes
            tps = (3 * candidate) / dt
            fits = free_ratio >= headroom_ratio
            if fits and tps > best_tps:
                best, best_tps = candidate, tps
                declining = 0
            elif fits and tps < .95 * best_tps:
                declining += 1
            else:
                declining = 0
            opt.zero_grad(set_to_none=True)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            net = opt = ema_buf = ema_buf2 = None
            fits = False
        finally:
            del z, h, mask, loss, dino
        if not fits:
            if best is not None or fallback == 0:
                break
            gc.collect()
            torch.cuda.empty_cache()
            candidates = [fallback]
            fallback //= 2
        elif declining >= 2:
            break
    del net, opt, ema_buf, ema_buf2
    torch.cuda.empty_cache()
    if best is None:
        raise _BatchMemoryError("No batch fits the GPU memory reserve. Try optimizer_cpu or reduce resolution.")
    peak_tf = _device_fp16_peak_tflops(device)
    img_flops = _estimate_image_flops(m, seq_len)
    est_tf = (best_tps * img_flops) / 1e12
    mfu_note = f" · ~{est_tf:.1f} TF ({100.0 * est_tf / peak_tf:.1f}% MFU est.)" if peak_tf else ""
    print(f"Auto batch_per_gpu selected (seq_len={seq_len}): {best} ({best_tps:.1f} img/s probe{mfu_note})", flush=True)
    return best


def _write_heartbeat(train_dir: Path, rank: int, step: int, total: int, phase: str = "training") -> None:
    hb_dir = train_dir / "heartbeats"
    hb_dir.mkdir(parents=True, exist_ok=True)
    write_json(hb_dir / f"train-rank{rank}.json", {"attempt": os.getenv("LAB_WORKER_ATTEMPT"), "rank": rank, "step": step, "total": total, "phase": phase, "ts": time.time()})


def _resolve_scaling_factor(c: dict, data_run_dir: Path, manifest: dict) -> float:
    if isinstance(manifest.get("scaling_factor"), (int, float)):
        return float(manifest["scaling_factor"])
    sf_doc = read_json(data_run_dir / "scaling_factor.json", {})
    if isinstance(sf_doc.get("scaling_factor"), (int, float)):
        return float(sf_doc["scaling_factor"])
    return 0.5 if c.get("tiny") else 0.18215


def _reinit_model(c: dict, net, ema, optimizer, scaler, amp: bool, seed: int, ema_fast=None) -> None:
    """Reset weights cleanly when 10 consecutive NaNs happen before the first checkpoint."""
    torch.manual_seed(seed)
    m = c["model"]
    fresh = build_dit(m, repa=bool(m.get("repa") or float(c["train"].get("repa_weight", 0.0)) > 0.0))
    base_net = unwrap_model(net)
    base_net.load_state_dict(fresh.state_dict())
    if ema is not None:
        unwrap_model(ema).load_state_dict(fresh.state_dict())
    if ema_fast is not None:
        unwrap_model(ema_fast).load_state_dict(fresh.state_dict())
    _clear_opt_state(optimizer)
    if amp:
        reduced = max(1.0, float(scaler.get_scale()) * 0.5)
        scaler.load_state_dict(torch.amp.GradScaler("cuda", init_scale=reduced).state_dict())


def _swap_in_ema_across_ranks(net, ema, *, rank: int, multi: bool):
    """Temporarily place rank 0's EMA weights on EVERY rank's canonical model for identical evaluation."""
    base_net = unwrap_model(net)
    saved_live = {k: v.detach().to("cpu", copy=True) for k, v in base_net.state_dict().items()}
    if rank == 0 and ema is not None:
        base_net.load_state_dict(unwrap_model(ema).state_dict())
    if multi:
        for param in base_net.parameters():
            dist.broadcast(param.data, src=0)
        for buf in base_net.buffers():
            dist.broadcast(buf.data, src=0)
    return saved_live


def _restore_live_weights(net, saved_live: dict[str, torch.Tensor]) -> None:
    base_net = unwrap_model(net)
    base_net.load_state_dict(saved_live)


@contextmanager
def _ema_for_inference(net, ema, offloaded):
    """Reuse the existing GPU allocation for rank-zero inference under memory pressure."""
    if not offloaded:
        yield ema
        return
    base = unwrap_model(net)
    was_training = base.training
    saved = _swap_in_ema_across_ranks(base, ema, rank=0, multi=False)
    try:
        yield base.eval()
    finally:
        _restore_live_weights(base, saved)
        base.train(was_training)


def _ema_copy(net, model_config, repa, offloaded):
    if not offloaded:
        return copy.deepcopy(net).eval().requires_grad_(False)
    # Copy directly into CPU storage without briefly duplicating the model on CUDA.
    with torch.random.fork_rng(devices=[]):
        target = build_dit(model_config, repa=repa)
    target.load_state_dict(net.state_dict())
    target.grad_checkpointing = net.grad_checkpointing
    return target.eval().requires_grad_(False)


def _shutdown_loader(loader: DataLoader | None) -> None:
    if loader is None:
        return
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        try:
            it._shutdown_workers()
        except Exception:
            pass
    ds = getattr(loader, "dataset", None)
    if ds is not None and hasattr(ds, "close"):
        try:
            ds.close()
        except Exception:
            pass


def _make_loader(data_run_dir: Path, manifest: dict, c: dict, rank: int, world: int, start_pos: int, batch_size: int, amp: bool, *, read_dino=True):
    num_workers = 0 if c.get("tiny") else min(8, max(1, worker_cpu_count() // max(1, world)))
    prefetch = max(1, int(c["train"].get("prefetch_factor", 4)))
    if num_workers and os.name == "posix" and Path("/dev/shm").is_dir():
        req_workers = num_workers
        m = c["model"]
        row_bytes = 16 * math.prod(latent_hw(m)) + (2 * m["text_dim"] + 1) * c["text"]["max_tokens"]
        if c["train"].get("repa_weight", 0) > 0:
            dino = c["dino"]
            row_bytes += 2 * math.prod(patch_grid(side, m["patch"]) for side in latent_hw(m)) * dino["dim"]
        shm = os.statvfs("/dev/shm")
        free_bytes = shm.f_bavail * shm.f_frsize
        free_mb = free_bytes / (1024 * 1024)
        denom = max(1, row_bytes * batch_size * world)
        slots = int(0.65 * free_bytes) // denom
        if free_mb < 256 and rank == 0:
            print(f"Warning: /dev/shm is low ({free_mb:.0f} MiB free); sizing DataLoader defensively.", flush=True)
        if slots >= 2:
            num_workers = min(num_workers, max(1, slots - 1))
            prefetch = max(1, min(prefetch, (slots - 1) // num_workers))
        elif slots >= 1:
            num_workers = min(num_workers, 1)
            prefetch = 1
        else:
            num_workers = 0
        if rank == 0 and num_workers < req_workers:
            print(
                f"Warning: /dev/shm ({free_mb:.0f} MiB free) clamped DataLoader num_workers "
                f"from {req_workers} to {num_workers} (prefetch={prefetch}). "
                "Increase /dev/shm or lower batch_per_gpu if data_wait_pct rises.",
                flush=True,
            )
    ds = _StepShardDataset(data_run_dir, manifest, c, rank, world, start_pos=start_pos)
    if ds.read_dino is not None:
        ds.read_dino.fill_(bool(read_dino))
    loader_kw: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_batch,
        pin_memory=amp,
        drop_last=False,
    )
    if num_workers > 0:
        if ds.read_dino is not None:
            ds.read_dino.share_memory_()
        loader_kw["timeout"] = int(c["server"]["heartbeat_timeout_seconds"])
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = prefetch
    loader = DataLoader(ds, **loader_kw)
    return loader, iter(loader)


def train_loop(
    c: dict,
    data_run_dir: Path,
    train_dir: Path,
    *,
    rank: int = 0,
    world: int = 1,
    device: torch.device | None = None,
    force: bool = False,
    backup_cb=None,
    is_pending_upload: Callable[[Path], bool] | None = None,
    session_deadline: float | None = None,
    _step_hook: Callable[[int, Any, Any, Any], None] | None = None,
) -> dict:
    train_dir.mkdir(parents=True, exist_ok=True)
    (train_dir / "eval").mkdir(parents=True, exist_ok=True)
    (train_dir / "requests").mkdir(parents=True, exist_ok=True)
    validate_config(c)
    from src.data.verify import verify_run
    dev = device or (torch.device("cuda", rank) if torch.cuda.is_available() and not c.get("tiny") else torch.device("cpu"))
    amp = dev.type == "cuda"
    main = rank == 0
    multi = world > 1 and dist.is_initialized()
    torch.set_num_threads(max(1, worker_cpu_count() // max(1, world)))
    if main:
        last_check = time.monotonic()
        _write_heartbeat(train_dir, rank, 0, 0, "checking_data")
        def checking(done):
            nonlocal last_check
            if any((train_dir / name).exists() for name in ("user_stop", "stop", "cancel", "sigterm")):
                raise InterruptedError("Stopped during shard verification")
            if time.monotonic() - last_check >= 1:
                _write_heartbeat(train_dir, rank, 0, 0, f"Checking shards · {done}")
                if multi:
                    dist.broadcast(torch.tensor(1, device=dev), src=0)
                last_check = time.monotonic()
        try:
            manifest = verify_run(c, data_run_dir, progress=checking)
        except BaseException:
            if multi:
                dist.broadcast(torch.tensor(-1, device=dev), src=0)
            raise
        if multi:
            dist.broadcast(torch.tensor(0, device=dev), src=0)
    else:
        if multi:
            checking_flag = torch.empty((), device=dev, dtype=torch.long)
            while True:
                dist.broadcast(checking_flag, src=0)
                state = checking_flag.item()
                if state < 0:
                    raise RuntimeError("Rank zero could not complete dataset verification")
                if state == 0:
                    break
        manifest = read_json(data_run_dir / "manifest.json")
    if not manifest:
        raise ValueError("Dataset manifest missing. Prepare and verify data first.")
    t = c["train"]
    if amp:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        cap = torch.cuda.get_device_capability(dev)
        torch.backends.cuda.enable_flash_sdp(cap[0] >= 8)

    oom_batch_file = train_dir / "oom_batch.json"
    if main:
        _write_heartbeat(train_dir,rank,0,0,"batch_probe")
    choice = read_json(train_dir / "batch.json", {})
    rows_per_cycle = len(manifest["train_items"])
    if not rows_per_cycle:
        raise ValueError("No training rows after cleaning and validation")
    accum = int(t["grad_accum"])
    m = c["model"]
    gpu_name = torch.cuda.get_device_name(dev) if amp else "cpu"
    batch_recipe_hash = digest({k: t.get(k) for k in ("loss_type", "repa_weight", "grad_checkpointing", "ema_cpu", "dual_ema", "optimizer", "optimizer_cpu")} | objective_tags(t), 12)
    batch_model_hash = digest(m, 12)
    batch_key = {
        "world": world,
        "recipe_hash": batch_recipe_hash,
        "model_hash": batch_model_hash,
        "image_size": int(c["data"]["image_size"]),
        "gpu_name": gpu_name,
        "text_tokens": int(c["text"]["max_tokens"]),
        "dino": digest(c.get("dino", {}), 12),
        "accum": accum,
    }
    offload_ema = bool(amp and t.get("ema_cpu", False))
    limit = max(1, rows_per_cycle // (world * accum)) if t.get("cycles") is not None else None
    if (isinstance(choice, dict) and t["batch_per_gpu"] == "auto"
            and all(choice.get(k) == v for k, v in batch_key.items())
            and type(choice.get("batch")) is int and choice["batch"] > 0):
        batch_size = min(choice["batch"], limit) if limit is not None else choice["batch"]
        offload_ema |= bool(amp and choice.get("offload_ema"))
    else:
        saved = (_resume_batch(train_dir, manifest["manifest_hash"], world, accum)
                 if t["batch_per_gpu"] == "auto" else None)
        try:
            batch_size = saved or choose_batch_size(c, dev, world=world, limit=limit)
        except _BatchMemoryError:
            if not amp or offload_ema:
                raise
            offload_ema = True
            probe = dict(c, train=dict(t, ema_cpu=True))
            batch_size = choose_batch_size(probe, dev, world=world, limit=limit)
    oom_state = read_json(oom_batch_file, {}) or {}
    if oom_state.get("manifest_hash") in (None, manifest["manifest_hash"]):
        saved_bs = oom_state.get("batch_per_gpu")
        if type(saved_bs) is int and saved_bs > 0 and amp and oom_state.get("offload_ema"):
            offload_ema = True
        if type(saved_bs) is int and 1 <= saved_bs < batch_size:
            batch_size = saved_bs
            if main:
                print(f"Resuming with reduced batch_per_gpu={batch_size} from prior OOM.", flush=True)
    if multi:
        # Both ranks must use the smaller safe batch. Only rank zero owns EMA.
        bs_tensor = torch.tensor([batch_size, int(not offload_ema)], device=dev, dtype=torch.int32)
        dist.all_reduce(bs_tensor, op=dist.ReduceOp.MIN)
        batch_size, keep_on_device = bs_tensor.tolist()
        offload_ema = not keep_on_device
    if main:
        write_json(train_dir / "batch.json", {**batch_key, "batch": batch_size, "offload_ema": offload_ema})
    effective = batch_size * world * accum
    if main and str(t["batch_per_gpu"]) == "auto" and abs(effective - 128) >= 64:
        print(
            f"Note: effective batch is {effective} (baseline 128). Consider retuning lr (currently {float(t['lr']):.2e}).",
            flush=True,
        )

    torch.manual_seed(int(t["seed"]))
    m = c["model"]
    repa_weight = float(t.get("repa_weight", 0.0))
    dir_weight = float(t.get("direction_loss_weight", 0.0))
    dual_ema = bool(t.get("dual_ema", False))
    repa = repa_weight > 0.0 or bool(m.get("repa", False))
    net = build_dit(m, repa=repa).to(dev)
    net.grad_checkpointing = bool(t.get("grad_checkpointing", False))
    delta_weight = float(t.get("caption_delta_weight", 0.0))
    raw_cycles = t.get("cycles")
    max_cycles_mode = raw_cycles == "max"
    steps_per_cycle = math.ceil(rows_per_cycle / effective)
    report_interval = int(t.get("results_every_cycles",0))
    eval_every_cycles = max(1, int(t.get("eval_every_cycles", 25)))
    patience = max(1, int(t.get("patience", 6)))
    if raw_cycles is None:
        total_cycles: int | None = None
        total_steps = int(t["total_steps"])
    elif max_cycles_mode:
        total_cycles = None
        total_steps = max(int(t["total_steps"]), eval_every_cycles * steps_per_cycle)
    else:
        total_cycles = int(raw_cycles)
        total_steps = math.ceil(total_cycles * rows_per_cycle / effective)
    if main:
        cyc_label = "max" if max_cycles_mode else (str(total_cycles) if total_cycles is not None else "n/a")
        print(
            f"{type(net).__name__} parameters: {count_parameters(net):,} | batch_per_gpu={batch_size} | "
            f"world={world} | accum={accum} | effective={effective} | cycles={cyc_label} "
            f"({steps_per_cycle} steps/cycle) | grad_ckpt={net.grad_checkpointing} | "
            f"training rows={rows_per_cycle:,} | planned steps={total_steps:,} | caption delta={delta_weight:g}",
            flush=True,
        )

    ema = ema_fast = None
    if main:
        if amp and not offload_ema:
            free, total = torch.cuda.mem_get_info(dev)
            ema_bytes = sum(p.numel() * p.element_size() for p in net.parameters()) * (1 + int(dual_ema))
            offload_ema = free < ema_bytes + total * 0.15
        try:
            ema = _ema_copy(net, m, repa, offload_ema)
            if dual_ema:
                ema_fast = _ema_copy(net, m, repa, offload_ema)
        except torch.cuda.OutOfMemoryError:
            if not amp or offload_ema:
                raise
            ema = ema_fast = None
            offload_ema = True
        if ema is None:
            torch.cuda.empty_cache()
            ema = _ema_copy(net, m, repa, True)
            if dual_ema:
                ema_fast = _ema_copy(net, m, repa, True)
        print(f"EMA on {'CPU (offloaded)' if offload_ema else dev} | "
              f"optimizer on {'CPU' if t.get('optimizer_cpu') else dev}", flush=True)
    optimizer = _build_optimizer(net, t, float(t["lr"]), amp)
    ema_updater = EMAUpdater(unwrap_model(net), ema, optimizer) if main else None
    ema_fast_updater = EMAUpdater(unwrap_model(net), ema_fast, optimizer) if (main and ema_fast is not None) else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=4096.0)
    gen = torch.Generator(device=dev).manual_seed(int(t["seed"]) + rank)

    # Load checkpoint BEFORE wrapping with DDP or torch.compile so keys/optimizer match identically.
    legacy_snr = False

    def topology(*, legacy=False):
        fields = (
            "seed", "lr", "lr_schedule", "final_lr", "warmup_steps", "weight_decay", "grad_clip",
            "loss_type", "min_snr_gamma", "time_shift",
            "caption_dropout",
            "ema_decay", "ema_decay_fast", "ema_update_every", "ema_cpu",
            "optimizer", "optimizer_cpu", "muon_lr", "muon_momentum",
            "direction_loss_weight", "repa_weight", "repa_off_after", "autoguidance_frac", "dual_ema",
        )
        recipe = {k:t.get(k) for k in fields} | objective_tags(t, legacy_snr=legacy_snr or legacy)
        recipe["optimizer"] = "muon" if isinstance(optimizer, CombinedOptimizer) else "adamw"
        return {"world":world,"batch":batch_size,"accum":accum,"effective":effective,
                "oom": (oom_state.get("manifest_hash") in (None, manifest["manifest_hash"])
                        and oom_state.get("batch_per_gpu") == batch_size),
                "recipe":digest(recipe)}

    # Match old checkpoints only when the old objective tag is the sole difference.
    legacy_recipe = topology(legacy=True)["recipe"] if t.get("min_snr_gamma") else None

    def restore_shared():
        # Validate the archive once and tell every peer which generation was
        # accepted, including fallback to an older intact checkpoint.
        def load_one(path=None):
            return load_checkpoint(
                c, train_dir, net, ema, optimizer, scaler, manifest["manifest_hash"],
                force=force, gen=gen, topology=topology(), ema_fast=ema_fast,
                allow_extend_horizon=raw_cycles is not None, path=path, verify_zip=main,
                legacy_recipe=legacy_recipe,
            )

        selected = [None]
        if main:
            try:
                restored = load_one()
                if c.get("require_training_checkpoint") and restored["path"] is None:
                    raise RuntimeError("Recovery checkpoint disappeared. Restore it before resuming training.")
                selected[0] = str(restored["path"]) if restored["path"] else ""
            finally:
                if multi:
                    dist.broadcast_object_list(selected, src=0)
            return restored
        dist.broadcast_object_list(selected, src=0)
        if selected[0] is None:
            raise RuntimeError("Rank zero could not restore a compatible checkpoint")
        if not selected[0]:
            return {"attempts": 0, "step": 0, "data_pos": 0, "lr_factor": 1.0, "scheduler": {}, "path": None}
        return load_one(Path(selected[0]))

    if main:
        _write_heartbeat(train_dir,rank,0,0,"restoring")
    loaded = restore_shared()
    legacy_snr = bool(legacy_recipe and (loaded.get("scheduler", {}).get("topology") or {}).get("recipe") == legacy_recipe)
    legacy_recipe = None
    if main and legacy_snr:
        print("Continuing with this checkpoint's original capped flow weighting.", flush=True)
    step = loaded["step"]
    attempts = loaded["attempts"]
    data_pos = loaded["data_pos"]
    saved_sched = loaded.get("scheduler", {})
    loss_type = t["loss_type"]
    is_new_dataset = bool(loaded.get("new_dataset"))
    cal_file = train_dir / "calibration_state.json"
    raw_cal_doc = (read_json(cal_file, {}) or {}) if main else {}
    if multi:
        shared_cal = [raw_cal_doc]
        dist.broadcast_object_list(shared_cal, src=0)
        raw_cal_doc = shared_cal[0]
    cal_matches = (
        not is_new_dataset
        and isinstance(raw_cal_doc, dict)
        and raw_cal_doc.get("step") == step
        and raw_cal_doc.get("manifest_hash") == manifest["manifest_hash"]
        and str(raw_cal_doc.get("loss_type") or "").lower() == loss_type
    )
    saved_cal_doc = raw_cal_doc if cal_matches else {}
    saved_schfr = None if is_new_dataset else saved_sched.get("schfr_state")
    if saved_schfr is None and isinstance(saved_cal_doc.get("schfr"), dict):
        saved_schfr = saved_cal_doc["schfr"]
    schfr_cal = SCHFRCalibration(dev, saved_schfr, distributed=multi)
    sc_alpha_floor = float(schfr_cal.curriculum_alpha) if (not is_new_dataset and schfr_cal.updates > 0) else 0.0

    def _export_calibration_json(step_val: int) -> dict:
        cal_doc: dict[str, Any] = {
            "step": int(step_val),
            "loss_type": loss_type,
            "scaling_factor": float(scaling_factor_ref[0]),
            "best_score": round(best_score, 6) if math.isfinite(best_score) else None,
            "best_val_score": round(best_val_score, 6) if math.isfinite(best_val_score) else None,
            "best_kid_score": round(best_kid_score, 6) if math.isfinite(best_kid_score) else None,
            "lr_scale": float(lr_scale),
            "best_ema": best_ema_name,
            "manifest_hash": manifest["manifest_hash"],
            "updated_at": time.time(),
        }
        cal_doc["schfr"] = schfr_cal.to_dict()
        return cal_doc

    scaling_factor_ref = [0.5 if c.get("tiny") else 0.18215]

    def schedule_state():
        extra = {"schedule_batch": schedule_batch}
        extra["schfr_state"] = schfr_cal.snapshot_tensor()
        return extra

    dataset_start = int(saved_sched.get("dataset_start_step", 0))
    if total_cycles is None:
        total_steps += dataset_start
    best_score = float(saved_sched["best_score"]) if saved_sched.get("best_score") is not None else float("-inf")
    best_val_score = float(saved_sched["best_val_score"]) if saved_sched.get("best_val_score") is not None else float("-inf")
    best_kid_score = float(saved_sched["best_kid_score"]) if saved_sched.get("best_kid_score") is not None else float("-inf")
    stale_checks = int(saved_sched.get("stale_checks", 0))
    lr_scale = float(saved_sched.get("lr_scale", 1.0))
    best_ema_name = saved_sched.get("best_ema") or str(t["ema_decay"])
    ag_saved = bool(saved_sched.get("autoguidance_saved", (train_dir / "checkpoints" / "autoguidance.pt").is_file()))
    # Count successful images across batch changes. Rejected updates only advance data_pos.
    saved_batch = (saved_sched.get("topology") or {}).get("effective", effective)
    schedule_batch = saved_sched.get("schedule_batch", saved_batch)
    trained_images = int(saved_sched.get("trained_images", min(data_pos, step * saved_batch)))
    start_images = trained_images
    cycle = trained_images // rows_per_cycle
    if total_cycles is not None:
        total_steps = step + math.ceil((total_cycles*rows_per_cycle-trained_images)/effective)
        if trained_images >= total_cycles*rows_per_cycle and saved_sched.get("total_cycles")==total_cycles:
            total_steps = step
    if (not max_cycles_mode) and raw_cycles is not None and step > total_steps:
        raise ValueError(f"Checkpoint step {step} exceeds requested cycles target ({total_steps} steps). Use Add more cycles or a larger cycle count.")
    history_file = train_dir / "eval/history.json"
    if main:
        if loaded.get("new_dataset"):
            for path in (cal_file, history_file, train_dir / "eval/results.json", train_dir / "eval/samples.json",
                         train_dir / "stats.json", train_dir / "events.json"):
                if path.is_file():
                    prior = path.with_name(f"{path.stem}-through-{step}.json")
                    if not prior.exists():
                        write_json(prior, read_json(path, {}))
                    write_json(path, {key: [] for key in ("step", "loss", "clip", "val", "kid")} if path == history_file else {})
        previous = trim_history(read_json(history_file),step)
        write_json(history_file, previous or {key: [] for key in ("step", "loss", "clip", "val", "kid")})
    lr_factor = loaded["lr_factor"]
    # Replay only the final evaluation if a stop/crash interrupted its publication.
    completed = read_json(train_dir / "events.json", {})
    final_stats = read_json(train_dir/"stats.json",{})
    replay_final = False
    eval_events = Event.VALIDATE | Event.PREVIEW | Event.SCORE | Event.KID | Event.REPORT
    deferred_final = Event(int((completed if completed.get("step") == step else saved_sched).get("deferred") or 0)) & eval_events
    if main and (not max_cycles_mode) and step == total_steps:
        replay_final = bool(completed.get("step") != step or completed.get("deferred")
                            or final_stats.get("step") != step or not previous.get("step")
                            or previous["step"][-1] != step)
    if multi:
        resume_position = [step, data_pos, trained_images, total_steps]
        decision = torch.tensor([int(replay_final), int(deferred_final), *resume_position], device=dev, dtype=torch.long)
        dist.broadcast(decision,src=0)
        replay_final = bool(decision[0].item())
        deferred_final = Event(decision[1].item())
        if decision[2:].tolist() != resume_position:
            raise RuntimeError("Ranks loaded inconsistent checkpoints")
    if (not max_cycles_mode) and step >= total_steps and not replay_final:
        if main:
            print(f"Training already finished at step {step}/{total_steps}.", flush=True)
        result = {"step": step, "total": total_steps, "cycle": cycle, "total_cycles": total_cycles, "status": "finished", "data_pos": data_pos, "dataset_start_step": dataset_start}
        if main:
            write_json(train_dir / "exit_status.json", result)
        return result

    if t.get("compile") and amp and hasattr(torch, "compile"):
        net = torch.compile(net, dynamic=True)
    # NN4 only registers fixed timestep frequencies, identical across ranks.
    objective = TrainingObjective(net, distributed=multi)
    ddp_kw: dict[str, Any] = dict(device_ids=[rank] if amp else None, gradient_as_bucket_view=True)
    sync_bufs = m.get("architecture") != "nn4_umem"
    try:
        ddp_params = inspect.signature(DDP.__init__).parameters
    except (TypeError, ValueError):
        ddp_params = {}
    if "forward_sync_buffers" in ddp_params:
        ddp_kw["forward_sync_buffers"] = sync_bufs
    else:
        ddp_kw["broadcast_buffers"] = sync_bufs
    wrapped = DDP(objective, **ddp_kw) if multi else objective

    scaling_factor = _resolve_scaling_factor(c, data_run_dir, manifest)
    scaling_factor_ref[0] = float(scaling_factor)
    # Keep text_enc and vae on CPU between evaluations on GPU 0; rank 1 loads NO VAE/text_enc during normal training.
    text_enc = vae = None
    eval_store = ShardStore(data_run_dir, manifest)
    if main:
        if c.get("tiny"):
            text_enc = TinyTextEncoder(c, dev)
            vae = TinyVAE(c, dev)

    evaluator = Evaluator(c, text_enc, vae, dev, rank=rank, world=world, scaling_factor=scaling_factor)
    def ensure_helpers():
        if main and evaluator.text_enc is None:
            _write_heartbeat(train_dir,rank,step,total_steps,"helpers")
            evaluator.text_enc = RealTextEncoder(c, torch.device("cpu"))
            evaluator.vae = RealVAE(c, torch.device("cpu"))
    rank_vae_loader = (lambda: TinyVAE(c, dev)) if c.get("tiny") else (lambda: RealVAE(c, dev))

    if main:
        _write_heartbeat(train_dir,rank,step,total_steps,"loading_batches")
    loader, data_iter = (None,None) if replay_final else _make_loader(data_run_dir, manifest, c, rank, world, data_pos, batch_size, amp)
    copy_stream = torch.cuda.Stream(device=dev) if amp else None
    compute_stream = torch.cuda.current_stream(device=dev) if amp else None

    def _fetch_next(*, with_dino=True):
        t_wait = time.perf_counter()
        batch_tuple = next(data_iter)
        if not with_dino:
            batch_tuple = batch_tuple[:4]
        wait_s = time.perf_counter() - t_wait
        if copy_stream is not None:
            with torch.cuda.stream(copy_stream):
                return tuple(ten.to(dev, non_blocking=True) for ten in batch_tuple), wait_s
        return tuple(ten.to(dev) for ten in batch_tuple), wait_s

    def _ready(tensors):
        if copy_stream is not None:
            compute_stream.wait_stream(copy_stream)
            for ten in tensors:
                ten.record_stream(compute_stream)
        return tensors

    next_batch, initial_wait = (None, 0.0) if replay_final else _fetch_next()
    data_wait_acc = 0.0
    step_time_acc = 0.0
    nan_streak = 0
    reloaded_on_nan = False
    oom_shrinks = 0
    started = time.monotonic()
    last_ckpt_time = started
    last_step_start = step
    stats_path = train_dir / "stats.json"
    metrics: dict[str, Any] = read_json(stats_path, {})
    if (metrics.get("step") or 0) > step or is_new_dataset:
        metrics = {}
    times = {"save":0.0,"evaluation":0.0,"warmup":0.0,"steady":0.0}
    durations = []
    from collections import deque
    steady_durs: deque[float] = deque(maxlen=64)
    img_flops_useful = _estimate_image_flops(m, int(c["text"]["max_tokens"]))
    peak_tflops_dev = _device_fp16_peak_tflops(dev)
    last_hb = last_disk = last_control = 0.
    last_completed = loaded["scheduler"].get("completed", {})
    if (completed.get("step") or 0) <= step:
        last_completed.update(completed.get("completed",{}))
    if loaded["path"]:
        last_ckpt_time -= max(0., time.time()-loaded["path"].stat().st_mtime)
    pending_events = 0
    timeout = float(c["server"]["heartbeat_timeout_seconds"])

    def _poll_pending(pending_ref: Future | None) -> Future | None:
        if pending_ref is not None and pending_ref.done():
            nonlocal last_ckpt_time
            last_ckpt_time = pending_ref.result()
            return None
        return pending_ref

    last_ema_step = step
    ema_interval = int(t.get("ema_update_every", 1))
    # Avoid every-step PCIe D2H + stream sync storms when EMA is offloaded to CPU RAM.
    if offload_ema and ema_interval == 1:
        ema_interval = 8

    def _advance_ema(pool=None):
        nonlocal last_ema_step
        if ema_updater is None or step <= last_ema_step:
            return
        elapsed = step - last_ema_step
        ramp = (1.0 + step) / (10.0 + step)
        ema_updater(min(float(t["ema_decay"]), ramp) ** elapsed, pool=pool)
        if ema_fast_updater is not None:
            ema_fast_updater(min(float(t.get("ema_decay_fast", 0.999)), ramp) ** elapsed, pool=pool)
        last_ema_step = step

    def _finish_ema() -> None:
        _advance_ema()
        if ema_updater is not None:
            ema_updater.finish()
        if ema_fast_updater is not None:
            ema_fast_updater.finish()

    disk_pause = threading.Event()
    committed_step = step if loaded.get("path") else None

    def storage_full(exc):
        if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
            return True
        return any(token in str(exc).lower() for token in (
            "low scratch disk", "no space left on device", "disk quota exceeded",
        ))

    def _save_state(save_pool: ThreadPoolExecutor, pending_ref: Future | None, s_val: int, pos_val: int,
                    factor_val: float, sync: bool = False, *, best=False, numbered=True):
        if not main:
            return None
        nonlocal last_ckpt_time
        if pending_ref is not None:
            last_ckpt_time = pending_ref.result(timeout=timeout)
        _finish_ema()
        snap = snapshot_checkpoint(
            c, net, ema, optimizer, scaler, {
               "lr_factor": factor_val, "lr_scale": lr_scale, "attempts": attempts,
               "noise_schema": 1, "topology": topology(), "horizon": max(total_steps, s_val),
               "cycle": cycle, "total_cycles": total_cycles, "trained_images":trained_images, "dataset_start_step":dataset_start,
               "best_score": best_score if math.isfinite(best_score) else None,
               "best_val_score": best_val_score if math.isfinite(best_val_score) else None,
               "best_kid_score": best_kid_score if math.isfinite(best_kid_score) else None,
               "stale_checks": stale_checks, "best_ema": best_ema_name,
               "autoguidance_saved": ag_saved,
               "completed": dict(last_completed), "deferred": pending_events, **schedule_state()},
            step=s_val, data_pos=pos_val, manifest_hash=manifest["manifest_hash"],
            lr_factor=factor_val, gen=gen, ema_fast=ema_fast,
        )
        # Materialize pure CPU/JSON calibration snapshot on main thread BEFORE spawning save_pool work.
        cal_snapshot = _export_calibration_json(s_val)

        def write_snapshot():
            nonlocal committed_step
            start = time.perf_counter()
            if numbered:
                path = write_checkpoint(c, train_dir, snap, backup_cb=None if sync else backup_cb,
                                        is_pending_upload=is_pending_upload)
                committed_step = s_val
                if best:
                    publish_verified_checkpoint(train_dir, "best", path, c=c)
            else:
                write_named_checkpoint(train_dir, "best", snap, c=c)
            write_json(cal_file, cal_snapshot)
            if c.get("supervised"):
                record_timing(resolve_scratch(c), "save", time.perf_counter()-start)
            return time.monotonic() if numbered else last_ckpt_time
        def commit():
            if disk_pause.is_set():
                return last_ckpt_time
            try:
                return write_snapshot()
            except (OSError, RuntimeError) as exc:
                if not storage_full(exc):
                    raise
                disk_pause.set()
                print(f"Checkpoint paused for disk space. Last committed step: {committed_step}.", flush=True)
                return last_ckpt_time

        if sync:
            last_ckpt_time = commit()
            return None
        return save_pool.submit(commit)

    stop_requested = False
    halt_reason = None

    def stop_cause():
        if disk_pause.is_set():
            return "disk_space"
        if (train_dir / "user_stop").exists():
            return "user"
        if (train_dir / "cancel").exists():
            return "watchdog"
        if session_deadline is not None and time.monotonic() >= session_deadline:
            return "lab_timer"
        if (train_dir / "sigterm").exists():
            return "shutdown"
        if (train_dir / "stop").exists():
            return "controller"
        return None

    def cancelled():
        return stop_cause() is not None

    def kid_progress():
        if cancelled():
            raise InterruptedError("KID cancelled at a batch boundary")
        _write_heartbeat(train_dir,rank,step,total_steps,"kid")

    report_in_progress = 2

    def report_progress(done,total):
        if cancelled():
            raise InterruptedError("Report stopped at a batch boundary")
        if multi:
            dist.broadcast(torch.tensor(report_in_progress, device=dev), src=0)
        _write_heartbeat(train_dir,rank,step,total_steps,f"results {done}/{total}")

    results_doc: dict[str, Any] = read_json(train_dir / "eval" / "results.json", {})
    pending_save: Future | None = None
    use_async_ema = main and ema is not None and offload_ema
    try:
        with ThreadPoolExecutor(1) as save_pool, (ThreadPoolExecutor(1) if use_async_ema else nullcontext(None)) as ema_pool:
            optimizer.zero_grad(set_to_none=True)
            while max_cycles_mode or step < total_steps or replay_final:
                pending_save = _poll_pending(pending_save)
                t_step0 = time.perf_counter()
                eff_lr_factor = lr_factor * lr_scale
                local_step = step - dataset_start + int(not replay_final)
                horizon = total_steps - dataset_start
                next_count = trained_images + (0 if replay_final else effective)
                progress = min(1.0, next_count / (total_cycles * rows_per_cycle)) if total_cycles else None
                lr_horizon = math.ceil(total_cycles * rows_per_cycle / schedule_batch) if total_cycles else horizon
                lr_cfg = t
                if m.get("architecture") == "nn4_umem" and not max_cycles_mode:
                    # Short selections should not spend half the run warming up.
                    warm = min(t["warmup_steps"], max(1, math.ceil(0.05 * lr_horizon)))
                    lr_cfg = dict(t, warmup_steps=warm)
                lr = lr_at_step(lr_cfg, local_step, eff_lr_factor, total_override=lr_horizon,
                                no_decay=max_cycles_mode, progress=progress)
                if isinstance(optimizer, CombinedOptimizer):
                    for g in optimizer.adamw.param_groups:
                        g["lr"] = lr
                    muon_peak = float(t.get("muon_lr", t["lr"]))
                    muon_lr = lr * (muon_peak / max(float(t["lr"]), 1e-12))
                    for g in optimizer.muon.param_groups:
                        g["lr"] = muon_lr
                else:
                    for g in optimizer.param_groups:
                        g["lr"] = lr
                loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
                pair_count = torch.zeros((), device=dev, dtype=torch.long)
                oom_hit = False
                repa_end = float(t.get("repa_off_after", 0.8))
                fraction = progress if progress is not None else local_step / max(1, horizon)
                use_repa_step = repa_weight > 0 and repa_end > 0 and (max_cycles_mode or fraction <= repa_end)
                min_snr_g = float(t.get("min_snr_gamma", 0.0))
                t_shift = float(t.get("time_shift", 0.0))

                if not replay_final:
                    attempts += 1
                try:
                    sc_alpha = sc_alpha_floor
                    for j in range(0 if replay_final else accum):
                        batch = _ready(next_batch)
                        if len(batch) == 5:
                            means, logvars, hidden, mask, dino_feats = batch
                        else:
                            means, logvars, hidden, mask = batch
                            dino_feats = None
                        # Counter-based stream per global microbatch start and rank.
                        seed = digest([1, t["seed"], data_pos + j*batch_size*world, rank] + ([dataset_start] if dataset_start else []), 16)
                        gen.manual_seed(int(seed, 16))
                        eps = torch.randn(means.shape, device=dev, dtype=torch.float32, generator=gen)
                        std = (0.5 * logvars.float().clamp(-30.0, 20.0)).exp()
                        latents = (means.float() + std * eps) * scaling_factor
                        sync = not multi or (j + 1 == accum)
                        sc_frac = progress if progress is not None else local_step / max(1, horizon)
                        sc_horizon = max(200, int(0.18 * eval_every_cycles * steps_per_cycle)) if max_cycles_mode else max(1.0, 0.18 * horizon)
                        raw_alpha = min(1.0, max(0.0, (local_step - 1) / sc_horizon))
                        sc_alpha = max(sc_alpha_floor, raw_alpha)
                        do_sc = (j + 1 == accum and local_step >= 15 and local_step % 6 == 0)
                        t_draw = schfr_cal.sample_timesteps(latents.size(0), generator=gen, shift=t_shift)
                        # One DDP forward boundary and one backward per microbatch.
                        # Correction uses the same parameters inside this loss graph.
                        with nullcontext() if sync else wrapped.no_sync():
                            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                                loss, parts = wrapped(
                                    latents, hidden, mask, dino_feats=dino_feats, rng=gen,
                                    schfr_cal=schfr_cal, curriculum_alpha=sc_alpha, progress=sc_frac,
                                    self_correct=do_sc, defer_reduce=True,
                                    caption_delta_weight=delta_weight, use_iw=True, t=t_draw,
                                    loss_type=loss_type, min_snr_gamma=min_snr_g, legacy_snr=legacy_snr, time_shift=t_shift,
                                    direction_weight=dir_weight, repa_weight=repa_weight, use_repa=use_repa_step,
                                )
                                loss = loss / accum
                            if "paired_images" in parts:
                                pair_count += parts["paired_images"]
                            loss_acc += loss.detach()
                            scaler.scale(loss).backward()
                            del parts, loss
                        if (not max_cycles_mode) and step + 1 == total_steps and j + 1 == accum:
                            next_batch = None
                        else:
                            next_batch, w_s = _fetch_next(with_dino=use_repa_step)
                            data_wait_acc += w_s
                        if _step_hook is not None:
                            _step_hook(step, net, optimizer, loss_acc)
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    oom_hit = True
                    optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    if amp:
                        torch.cuda.empty_cache()

                if oom_hit:
                    schfr_cal.discard_pending()
                    oom_shrinks += 1
                    new_bs = max(1, int(batch_size * 0.75))
                    if multi:
                        if batch_size <= 1:
                            raise RuntimeError(f"CUDA OOM on rank {rank} at minimum batch_per_gpu=1; enable grad_checkpointing or optimizer_cpu.")
                        # Do NOT enter an NCCL collective after an asymmetric single-rank backward failure.
                        # Persist the smaller batch and exit so controller restarts DDP cleanly on all ranks.
                        write_json(oom_batch_file, {
                            "manifest_hash": manifest["manifest_hash"], "batch_per_gpu": new_bs,
                            "rank": rank, "attempt": c.get("attempt"), "pending_restart": True,
                            "offload_ema": True,
                        })
                        raise RuntimeError(f"CUDA OOM on rank {rank}; saved reduced batch_per_gpu={new_bs} for DDP restart.")
                    if amp and not offload_ema:
                        _finish_ema()
                        ema.to("cpu")
                        if ema_fast is not None:
                            ema_fast.to("cpu")
                        ema_updater = EMAUpdater(unwrap_model(net), ema, optimizer)
                        ema_fast_updater = EMAUpdater(unwrap_model(net), ema_fast, optimizer) if dual_ema else None
                        offload_ema = True
                        oom_shrinks -= 1
                        new_bs = batch_size
                        torch.cuda.empty_cache()
                        print("Moving EMA to CPU before reducing the batch.", flush=True)
                    elif oom_shrinks > 3 or batch_size <= 1:
                        raise RuntimeError("CUDA OOM persisted after shrinking batch_per_gpu 3 times.")
                    batch_size = new_bs
                    effective = batch_size * world * accum
                    steps_per_cycle = math.ceil(rows_per_cycle/effective)
                    if total_cycles is not None:
                        total_steps = step + math.ceil((total_cycles*rows_per_cycle-trained_images)/effective)
                    oom_state = {"manifest_hash": manifest["manifest_hash"], "batch_per_gpu": batch_size,
                                 "offload_ema": offload_ema, "pending_restart": False}
                    write_json(oom_batch_file, oom_state)
                    if main:
                        print(f"Live OOM recovered: shrank batch_per_gpu to {batch_size} ({oom_shrinks}/3)", flush=True)
                    _shutdown_loader(loader)
                    loader, data_iter = _make_loader(data_run_dir, manifest, c, rank, world, data_pos, batch_size, amp, read_dino=use_repa_step)
                    next_batch, _ = _fetch_next(with_dino=use_repa_step)
                    continue

                if not replay_final:
                    scaler.unscale_(optimizer)
                    norm = _grad_norm_and_clip(net, t.get("grad_clip"))
                    bad = (~(torch.isfinite(loss_acc) & torch.isfinite(norm))).float()
                    control_tick = main and time.monotonic() - last_control >= .5
                    if multi:
                        decision = torch.stack((loss_acc, bad, torch.full_like(bad, float(control_tick))))
                        dist.all_reduce(decision)
                        loss_acc = decision[0] / world
                        rejected, tick = torch.stack((decision[1] + (~torch.isfinite(loss_acc)).float(), decision[2])).tolist()
                        skipped, control_tick = bool(rejected), bool(tick)
                    else:
                        skipped = bool(bad.item())
                    if skipped:
                        schfr_cal.discard_pending()
                        if amp:
                            # The skip decision is global. All ranks must back off together.
                            backoff = max(1.0, scaler.get_scale() * scaler.get_backoff_factor())
                            if multi:
                                common_scale = torch.tensor(backoff, device=dev)
                                dist.all_reduce(common_scale, op=dist.ReduceOp.MIN)
                                backoff = common_scale.item()
                            scaler.update(new_scale=backoff)
                            if getattr(scaler, "_growth_tracker", None) is not None:
                                scaler._growth_tracker.zero_()
                    else:
                        scaler.step(optimizer)
                        scaler.update()
                        schfr_cal.commit(curriculum_alpha=sc_alpha, sync=multi)
                        sc_alpha_floor = max(sc_alpha_floor, sc_alpha)
                    optimizer.zero_grad(set_to_none=True)
                    # Rejected attempts consume their inputs but never advance optimizer time.
                    data_pos += effective
                    if c.get("benchmark") and amp:
                        torch.cuda.synchronize(dev)
                    dt = time.perf_counter() - t_step0
                    step_time_acc += dt
                    if len(durations) < 5:
                        times["warmup"] += dt
                    else:
                        times["steady"] += dt
                        steady_durs.append(dt)
                    if c.get("benchmark") or len(durations)<5:
                        durations.append(dt)
                else:
                    skipped = False
                    control_tick = True
                    norm = torch.zeros((),device=dev)
                    loss_acc.fill_(float(metrics.get("loss") or 0.))
                if skipped:
                    cancel = cancelled()
                    flag = torch.tensor(int(cancel), device=dev)
                    if multi:
                        dist.broadcast(flag,src=0)
                    if flag.item():
                        stop_requested = True
                        pending_save = _save_state(save_pool,pending_save,step,data_pos,lr_factor,sync=True)
                        break
                    if next_batch is None:
                        next_batch, _ = _fetch_next(with_dino=use_repa_step)
                    nan_streak += 1
                    if main:
                        print(f"Non-finite step skipped ({nan_streak}/10)", flush=True)
                    if nan_streak >= 10:
                        if reloaded_on_nan:
                            raise FloatingPointError("Repeated NaN losses even after halving LR; stopping safely.")
                        reloaded_on_nan = True
                        _finish_ema()
                        nan_streak = 0
                        lr_factor *= 0.5
                        if pending_save is not None:
                            pending_save.result(timeout=timeout)
                            pending_save = None
                        if multi:
                            dist.barrier()
                        backoff_scale = max(1.0, float(scaler.get_scale()) * 0.5) if amp else None
                        restored = restore_shared()
                        if restored["path"] is not None:
                            if main:
                                print(f"Reloaded {restored['path'].name} on all ranks with halved LR factor={lr_factor}", flush=True)
                            if amp and backoff_scale is not None:
                                target_scale = max(1.0, min(float(scaler.get_scale()), backoff_scale))
                                scaler.update(new_scale=target_scale)
                                if getattr(scaler, "_growth_tracker", None) is not None:
                                    scaler._growth_tracker.zero_()
                            attempts = restored["attempts"]
                            step = restored["step"]
                            data_pos = restored["data_pos"]
                            r_sched = restored.get("scheduler", {})
                            schfr_cal.restore(r_sched.get("schfr_state"))
                            sc_alpha_floor = float(schfr_cal.curriculum_alpha) if schfr_cal.updates > 0 else 0.0
                            dataset_start = int(r_sched.get("dataset_start_step", 0))
                            best_score = float(r_sched["best_score"]) if r_sched.get("best_score") is not None else float("-inf")
                            best_val_score = float(r_sched["best_val_score"]) if r_sched.get("best_val_score") is not None else float("-inf")
                            best_kid_score = float(r_sched["best_kid_score"]) if r_sched.get("best_kid_score") is not None else float("-inf")
                            stale_checks = int(r_sched.get("stale_checks", 0))
                            lr_scale = float(r_sched.get("lr_scale", 1.0))
                            best_ema_name = r_sched.get("best_ema") or str(t["ema_decay"])
                            ag_saved = bool(r_sched.get("autoguidance_saved", (train_dir / "checkpoints" / "autoguidance.pt").is_file()))
                            saved_batch = (r_sched.get("topology") or {}).get("effective", effective)
                            schedule_batch = r_sched.get("schedule_batch", saved_batch)
                            trained_images = int(r_sched.get("trained_images", min(data_pos, step * saved_batch)))
                            cycle = trained_images // rows_per_cycle
                            last_completed = dict(r_sched.get("completed",{}))
                            last_ckpt_time = (
                                time.monotonic() - max(0., time.time() - restored["path"].stat().st_mtime)
                                if restored["path"] is not None else time.monotonic()
                            )
                        else:
                            if main:
                                print(f"No checkpoint yet; re-initializing weights with halved LR factor={lr_factor}", flush=True)
                            _reinit_model(c, net, ema, optimizer, scaler, amp, int(t["seed"]), ema_fast=ema_fast)
                            schfr_cal.restore()
                            sc_alpha_floor = 0.0
                            step = attempts = dataset_start = 0
                            schedule_batch = effective
                            ag_saved = False
                            best_ema_name = str(t["ema_decay"])
                            trained_images = cycle = stale_checks = 0
                            lr_scale = 1.0
                            best_score = best_val_score = best_kid_score = float("-inf")
                            data_pos = 0
                            last_completed = {}
                            last_ckpt_time = time.monotonic()
                        last_ema_step = step
                        if main:
                            previous = trim_history(read_json(history_file),step)
                            write_json(history_file, previous or {key: [] for key in ("step", "loss", "clip", "val", "kid")})
                        if total_cycles is not None:
                            total_steps = step + math.ceil((total_cycles*rows_per_cycle-trained_images)/effective)
                        metrics = {}
                        pending_events = 0
                        data_wait_acc = step_time_acc = 0.0
                        durations.clear()
                        times = dict.fromkeys(times,0.0)
                        last_step_start = step
                        start_images = trained_images
                        started = time.monotonic()
                        # Recompute use_repa_step from restored position before rebuilding the loader
                        # so rolling back across repa_off_after never leaves read_dino=False.
                        restored_local = step - dataset_start + 1
                        restored_horizon = max(1, total_steps - dataset_start)
                        restored_prog = (
                            min(1.0, (trained_images + effective) / (total_cycles * rows_per_cycle))
                            if total_cycles else None
                        )
                        restored_frac = restored_prog if restored_prog is not None else restored_local / restored_horizon
                        use_repa_step = repa_weight > 0 and repa_end > 0 and (max_cycles_mode or restored_frac <= repa_end)
                        # Recreate DataLoader from restored data_pos so shards match checkpoint state.
                        _shutdown_loader(loader)
                        loader, data_iter = _make_loader(data_run_dir, manifest, c, rank, world, data_pos, batch_size, amp, read_dino=use_repa_step)
                        next_batch, _ = _fetch_next(with_dino=use_repa_step)
                    continue

                nan_streak = 0
                prior_cycle = cycle
                if not replay_final:
                    step += 1
                    trained_images += effective
                    cycle = trained_images // rows_per_cycle
                    if repa_weight > 0 and not use_repa_step and loader.dataset.read_dino is not None:
                        # Only switch off after success. A retry with a smaller batch may need these features.
                        if bool(loader.dataset.read_dino):
                            loader.dataset.read_dino.fill_(False)
                if main and step % ema_interval == 0:
                    _advance_ema(ema_pool)

                # Save early autoguidance checkpoint once at ~1/8 of training.
                ag_fraction = float(t.get("autoguidance_frac", 0.125))
                if (main and not ag_saved and ag_fraction > 0 and fraction >= ag_fraction
                        and (max_cycles_mode or step < total_steps) and not cancelled()):
                    if pending_save is not None:
                        last_ckpt_time = pending_save.result(timeout=timeout)
                        pending_save = None
                    try:
                        estimate = sum(p.numel() * p.element_size() for p in net.parameters()) * (6 if dual_ema else 5)
                        check_disk(c, train_dir, extra_gb=estimate / 2**30)
                    except OSError as exc:
                        print(f"Skipping autoguidance snapshot due to low disk: {exc}", flush=True)
                    else:
                        _finish_ema()
                        ag_snap = snapshot_checkpoint(
                            c, net, ema, optimizer, scaler, {
                                **schedule_state(),
                                "lr_factor": lr_factor, "lr_scale": lr_scale, "attempts": attempts,
                                "noise_schema": 1, "topology": topology(), "horizon": max(total_steps, step),
                                "cycle": cycle, "total_cycles": total_cycles, "trained_images":trained_images, "dataset_start_step":dataset_start, "autoguidance_saved": True,
                            },
                            step=step, data_pos=data_pos, manifest_hash=manifest["manifest_hash"],
                            lr_factor=lr_factor, gen=gen, ema_fast=ema_fast,
                        )
                        try:
                            write_named_checkpoint(train_dir, "autoguidance", ag_snap, c=c)
                            ag_saved = True
                        except (OSError, RuntimeError) as exc:
                            if not storage_full(exc):
                                raise
                            disk_pause.set()
                        finally:
                            del ag_snap

                # The control tick was agreed by all ranks in the finite-value reduction.
                at_end = not max_cycles_mode and step >= total_steps
                cycle_eval_due = raw_cycles is not None and cycle // eval_every_cycles > prior_cycle // eval_every_cycles
                report_due = bool(report_interval and cycle // report_interval > prior_cycle // report_interval)
                scheduled = periodic_events(t, local_step, final=at_end, cycle_due=cycle_eval_due, report_due=report_due)
                if replay_final:
                    scheduled = Event.LOG | (deferred_final or (scheduled & eval_events))
                if control_tick or scheduled or local_step % 10 == 0:
                    now = time.monotonic()
                    command = torch.zeros((), dtype=torch.int32, device=dev)
                    if main:
                        last_control = now
                        if now - last_hb >= min(2,c["server"].get("heartbeat_seconds", 8)) or (not max_cycles_mode and step == total_steps):
                            _write_heartbeat(train_dir, rank, step, total_steps)
                            last_hb = now
                        halt_reason = stop_cause()
                        stop_requested = halt_reason is not None
                        if now - last_disk >= 2:
                            last_disk = now
                            try:
                                check_disk(c, train_dir)
                            except OSError as exc:
                                if not storage_full(exc):
                                    raise
                                disk_pause.set()
                                halt_reason = "disk_space"
                                print(f"Disk guard triggered: {exc}", flush=True)
                                stop_requested = True
                        due = events(t, local_step, now, last_ckpt_time, stop=stop_requested, deadline=session_deadline,
                                     pending=pending_save is not None, scheduled=scheduled, final=at_end,
                                     request=any((train_dir/"requests").glob("request-*.json")))
                        if due & Event.KID and session_deadline is not None and session_deadline-now < t.get("kid_reserve_seconds", 0):
                            due |= Event.DEFER_KID
                        if replay_final or disk_pause.is_set():
                            due &= ~Event.SAVE
                        command.fill_(int(due))
                    if multi:
                        dist.broadcast(command, src=0)
                    due = Event(command.item())
                else:
                    due = Event(0)
                stop_now = stop_requested = bool(due & Event.STOP)
                is_final = stop_now or ((not max_cycles_mode) and step >= total_steps)
                do_log,do_ckpt,do_eval,do_preview,do_score,do_kid = (
                    bool(due & e) for e in (Event.LOG,Event.SAVE,Event.VALIDATE,Event.PREVIEW,Event.SCORE,Event.KID))
                pending_events = int(due & (Event.VALIDATE|Event.PREVIEW|Event.SCORE|Event.KID|Event.REPORT))
                deferred = int(scheduled & eval_events) if stop_now else 0
                if due & Event.DEFER_KID:
                    do_kid = False
                    deferred |= int(Event.KID)
                before_eval = time.perf_counter()
                save_before_eval = times["save"]
                if main and (do_preview or do_score or do_kid or due & Event.REQUEST):
                    ensure_helpers()
                selected_name = best_ema_name
                selected_ema = ema_fast if dual_ema and best_ema_name == str(t.get("ema_decay_fast", 0.999)) else ema
                if main and due & Event.REQUEST and not cancelled():
                    _write_heartbeat(train_dir,rank,step,total_steps,"generating")
                    _finish_ema()
                    with _ema_for_inference(net, selected_ema, offload_ema) as model:
                        evaluator.serve_requests(model, train_dir, manifest_hash=manifest["manifest_hash"], model_step=step)
                val_loss = clip_val = clip_top1 = clip_error = kid_val = None
                if do_eval or do_kid:
                    _finish_ema()
                    _write_heartbeat(train_dir, rank, step, total_steps, "eval")
                    if do_eval:
                        saved_live = _swap_in_ema_across_ranks(net, ema, rank=rank, multi=multi)
                        try:
                            val_loss = evaluator.validation_loss(
                                unwrap_model(net), eval_store, manifest,
                                heartbeat_cb=lambda: _write_heartbeat(train_dir, rank, step, total_steps, "eval"),
                            )
                        finally:
                            _restore_live_weights(net, saved_live)
                            del saved_live
                            net.train()
                        # Symmetric across all DDP ranks: ema_fast lives on rank 0 and broadcasts to peers.
                        if dual_ema:
                            saved_live_f = _swap_in_ema_across_ranks(net, ema_fast, rank=rank, multi=multi)
                            try:
                                val_fast = evaluator.validation_loss(
                                    unwrap_model(net), eval_store, manifest,
                                    heartbeat_cb=lambda: _write_heartbeat(train_dir, rank, step, total_steps, "eval"),
                                )
                            finally:
                                _restore_live_weights(net, saved_live_f)
                                del saved_live_f
                                net.train()
                            if val_fast is not None and math.isfinite(val_fast) and (
                                    val_loss is None or not math.isfinite(val_loss) or val_fast < val_loss):
                                val_loss = val_fast
                                selected_ema = ema_fast
                                selected_name = str(t.get("ema_decay_fast", 0.999))
                            elif val_loss is not None and math.isfinite(val_loss):
                                selected_ema = ema
                                selected_name = str(t["ema_decay"])
                    if do_kid:
                        saved_live_k = _swap_in_ema_across_ranks(net, selected_ema, rank=rank, multi=multi)
                        try:
                            kid_val = evaluator.kid_score(
                                unwrap_model(net),
                                data_run_dir,
                                manifest,
                                vae_loader=rank_vae_loader,
                                heartbeat_cb=kid_progress,
                            )
                        except InterruptedError:
                            deferred |= int(Event.KID)
                        finally:
                            _restore_live_weights(net, saved_live_k)
                            del saved_live_k
                            net.train()

                # Update best checkpoint & max-cycles patience symmetrically across all DDP ranks.
                patience_stop = False
                save_best = False
                if do_eval or do_kid:
                    p_ctrl = torch.tensor([0, 0], dtype=torch.int32, device=dev)
                    if main:
                        has_kid = kid_val is not None and math.isfinite(kid_val)
                        has_val = val_loss is not None and math.isfinite(val_loss)
                        kid_improved = has_kid and -kid_val > best_kid_score
                        val_improved = has_val and -val_loss > best_val_score
                        if val_improved:
                            best_val_score = -val_loss
                        if kid_improved:
                            best_kid_score = -kid_val
                        if has_val or has_kid:
                            # Keep best.pt and patience responsive between sparse kid_every checks:
                            # use KID when this check actually ran KID, otherwise use val_loss.
                            if do_kid and has_kid:
                                use_kid = True
                                best_score = best_kid_score
                                improved = kid_improved
                            else:
                                use_kid = False
                                best_score = best_val_score if math.isfinite(best_val_score) else best_kid_score
                                improved = val_improved
                            if improved:
                                stale_checks = 0
                                save_best = True
                                best_ema_name = selected_name
                            elif (has_kid if use_kid else has_val):
                                stale_checks += 1
                                if max_cycles_mode and stale_checks >= patience:
                                    if lr_scale <= 0.25:
                                        patience_stop = True
                                        p_ctrl[0] = 1
                                    else:
                                        lr_scale *= 0.5
                                        stale_checks = 0
                                        p_ctrl[1] = 1
                                        print(f"Patience reached; halving lr_scale to {lr_scale:.2f}", flush=True)
                    if multi:
                        dist.broadcast(p_ctrl, src=0)
                    if p_ctrl[0].item():
                        stop_now = True
                        patience_stop = True
                    elif p_ctrl[1].item() and not main:
                        lr_scale *= 0.5
                        stale_checks = 0
                is_final = stop_now or patience_stop or ((not max_cycles_mode) and step >= total_steps)
                if patience_stop:
                    do_ckpt = True
                if main and (do_ckpt or save_best):
                    before_save = time.perf_counter()
                    _write_heartbeat(train_dir,rank,step,total_steps,"saving")
                    pending_save = _save_state(save_pool, pending_save, step, data_pos, lr_factor,
                                               sync=is_final, best=save_best, numbered=do_ckpt)
                    times["save"] += time.perf_counter()-before_save
                    if do_ckpt:
                        last_completed["save_requested"] = step

                # Samples & SigLIP fire independently on do_eval / do_score on rank 0.
                if main and (do_preview or do_score) and cancelled():
                    deferred |= int(due & (Event.PREVIEW | Event.SCORE))
                    do_preview = do_score = False
                if main and selected_ema is not None and (do_preview or do_score):
                    _finish_ema()
                    _write_heartbeat(train_dir, rank, step, total_steps, "samples")
                    prompts = c["score"]["prompts"]
                    with _ema_for_inference(net, selected_ema, offload_ema) as model:
                        imgs = evaluator.samples(
                            model, prompts, int(c["score"]["seed"]),
                            int(c["sample"]["steps"] if do_score else (t.get("preview_steps") or c["sample"]["steps"])), float(c["sample"]["guidance"]),
                            use_preview_decoder=(do_preview and not do_score and c["sample"].get("preview_decoder") == "taesd"),
                        )
                    if do_preview:
                        write_json(train_dir / "eval" / "samples.json", {
                            "step": step,
                            "prompts": prompts,
                            "samples": [image_to_data_url(im) for im in imgs],
                            "size": int(c["data"]["image_size"]),
                        })
                    if do_score and cancelled():
                        deferred |= int(Event.SCORE)
                        do_score = False
                    if do_score:
                        try:
                            clip_val, clip_top1 = evaluator.siglip_metrics(prompts, imgs)
                        except Exception as exc:
                            clip_error = type(exc).__name__
                            print(f"SigLIP scoring skipped ({clip_error})", flush=True)
                final_report = is_final and t.get("show_results_after_training", True)
                if at_end and stop_requested and final_report:
                    deferred |= int(Event.REPORT)
                run_report = not stop_requested and (bool(due & Event.REPORT) or
                    (final_report and not (replay_final and deferred_final)))
                if main and run_report and cancelled():
                    deferred |= int(Event.REPORT)
                elif main and run_report and selected_ema is not None:
                    ensure_helpers()
                    _finish_ema()
                    _write_heartbeat(train_dir, rank, step, total_steps, "results")
                    try:
                        report_val_loss = val_loss
                        if replay_final and report_val_loss is None and final_stats.get("val_step") == step:
                            raw_v = final_stats.get("val")
                            if isinstance(raw_v, (int, float)) and math.isfinite(raw_v):
                                report_val_loss = float(raw_v)
                        with _ema_for_inference(net, selected_ema, offload_ema) as model:
                            results_doc = evaluator.quality_results(
                                model, eval_store, data_run_dir, manifest,
                                step=step, cycle=cycle, val_loss=report_val_loss, kid_val=kid_val, best_ema=selected_name,
                                kid_score_active=math.isfinite(best_kid_score),
                                best_score=(best_score if math.isfinite(best_score) else None),
                                progress=report_progress,
                            )
                    except InterruptedError:
                        if not cancelled():
                            raise
                        deferred |= int(Event.REPORT)
                    else:
                        write_json(train_dir / "eval" / "results.json", results_doc)
                elif main and replay_final and kid_val is not None and math.isfinite(kid_val) and results_doc.get("step") == step:
                    results_doc = dict(results_doc)
                    results_doc["kid"] = round(kid_val, 6)
                    results_doc["score"] = round(-kid_val, 6)
                    results_doc["score_source"] = "negative_kid"
                    if math.isfinite(best_score):
                        results_doc["best_score"] = round(best_score, 6)
                    write_json(train_dir / "eval" / "results.json", results_doc)

                if run_report or (not stop_now and due & (Event.REQUEST|Event.VALIDATE|Event.PREVIEW|Event.SCORE|Event.KID|Event.SAVE)):
                    late_stop = torch.tensor(int(main and cancelled()), device=dev)
                    if multi:
                        if not main:
                            _write_heartbeat(train_dir, rank, step, total_steps, "waiting_rank0")
                        dist.broadcast(late_stop, src=0)
                        while not main and late_stop.item() == report_in_progress:
                            _write_heartbeat(train_dir, rank, step, total_steps, "results")
                            dist.broadcast(late_stop, src=0)
                    if late_stop.item():
                        stop_now = stop_requested = True
                        if main:
                            if do_kid and kid_val is None:
                                deferred |= int(Event.KID)
                            if not do_ckpt and not replay_final:
                                pending_save = _save_state(save_pool,pending_save,step,data_pos,lr_factor,sync=True)
                                do_ckpt = True

                if main and (deferred or do_log or do_eval or do_preview or do_score or do_kid or do_ckpt):
                    times["evaluation"] += max(0.,time.perf_counter()-before_eval-(times["save"]-save_before_eval))
                    for name, fired, value in (("val",do_eval,val_loss),("clip",do_score,clip_val),("kid",do_kid,kid_val)):
                        if fired and value is not None and math.isfinite(value):
                            metrics[name+"_step"] = step
                            last_completed[name] = step
                    if do_preview:
                        last_completed["preview"] = step
                    if do_score or deferred & Event.SCORE:
                        metrics["clip_error"] = "deferred" if deferred & Event.SCORE else clip_error
                        if clip_val is not None:
                            metrics.update(clip_top1_pct=clip_top1, clip_count=len(c["score"]["prompts"]))
                    if do_kid or deferred & Event.KID:
                        metrics["kid_skip"] = ("budget" if (due & Event.DEFER_KID) else
                            "deferred" if (deferred & Event.KID) else
                            "insufficient data or evaluator unavailable" if kid_val is None else None)
                        if kid_val is not None:
                            metrics.update(kid_backend=evaluator.kid_backend, kid_count=evaluator.kid_count)
                    metrics.update(data_pos=data_pos, attempts=attempts, phase_seconds=times)
                    loss_item = metrics.get("loss") if replay_final else float(loss_acc.item())
                    norm_item = metrics.get("grad_norm") if replay_final else float(norm.item())
                    if norm_item is not None and not math.isfinite(norm_item):
                        norm_item = None
                    elapsed = max(time.monotonic() - started, 1e-6)
                    ips = (trained_images - start_images) / elapsed
                    data_wait_pct = 100.0 * data_wait_acc / max(step_time_acc, 1e-6)
                    step_ms_p50 = step_ms_p95 = steady_ips = achieved_tflops = mfu_pct = peak_vram_gb = None
                    if steady_durs:
                        sd = sorted(steady_durs)
                        step_ms_p50 = round(sd[len(sd) // 2] * 1000.0, 2)
                        step_ms_p95 = round(sd[min(len(sd) - 1, int(0.95 * (len(sd) - 1)))] * 1000.0, 2)
                        mean_dt = sum(sd) / len(sd)
                        if mean_dt > 0:
                            steady_ips = round(effective / mean_dt, 2)
                            per_gpu_ips = (batch_size * accum) / mean_dt
                            achieved_tflops = round((per_gpu_ips * img_flops_useful) / 1e12, 2)
                            if peak_tflops_dev:
                                mfu_pct = round(100.0 * achieved_tflops / peak_tflops_dev, 1)
                    if amp and torch.cuda.is_available():
                        peak_vram_gb = round(torch.cuda.max_memory_allocated(dev) / (2**30), 2)
                    if replay_final:
                        ips = float(metrics.get("images_per_sec") or 0)
                        data_wait_pct = float(metrics.get("data_wait_pct") or 0)
                        step_ms_p50 = metrics.get("step_ms_p50")
                        step_ms_p95 = metrics.get("step_ms_p95")
                        steady_ips = metrics.get("steady_ips")
                        achieved_tflops = metrics.get("achieved_tflops")
                        mfu_pct = metrics.get("mfu_pct")
                        peak_vram_gb = metrics.get("peak_vram_gb")
                    eta_s = None if max_cycles_mode else round(elapsed * max(0, total_steps - step) / max(1, step - last_step_start))
                    metrics.update({
                        "step": step,
                        "total": total_steps,
                        "cycle": cycle,
                        "trained_images": trained_images,
                        "dataset_start_step": dataset_start,
                        "manifest_hash": manifest["manifest_hash"],
                        "total_cycles": total_cycles,
                        "open_ended": max_cycles_mode,
                        "loss_type": loss_type,
                        "lr_schedule": str(t.get("lr_schedule", "wsd")),
                        "optimizer": str(t.get("optimizer", "adamw")),
                        "weight_decay": float(t.get("weight_decay", 0.01)),
                        "grad_clip": t.get("grad_clip"),
                        "time_shift": t_shift,
                        "min_snr_gamma": min_snr_g,
                        "snr_rule": ("legacy_flow_cap" if legacy_snr else "min_snr") if min_snr_g else "off",
                        "direction_loss_weight": float(dir_weight),
                        "repa_weight": float(repa_weight),
                        "caption_dropout": float(t.get("caption_dropout", 0.1)),
                        "ema_decay": float(t.get("ema_decay", 0.9999)),
                        "ema_update_every": int(ema_interval),
                        "dual_ema": bool(dual_ema),
                        "steps_per_cycle": steps_per_cycle,
                        "best_score": round(best_score, 6) if math.isfinite(best_score) else None,
                        "stale_checks": stale_checks,
                        "lr_scale": lr_scale,
                        "best_ema": best_ema_name,
                        "results": results_doc or None,
                        "loss": round(loss_item, 6) if loss_item is not None else None,
                        "grad_norm": norm_item,
                        "lr": lr,
                        "images_per_sec": round(ips, 2),
                        "steady_ips": steady_ips,
                        "step_ms_p50": step_ms_p50,
                        "step_ms_p95": step_ms_p95,
                        "achieved_tflops": achieved_tflops,
                        "mfu_pct": mfu_pct,
                        "peak_vram_gb": peak_vram_gb,
                        "data_wait_pct": round(min(100.0, data_wait_pct), 2),
                        "eta_seconds": eta_s,
                        "eta": ("Open-ended" if eta_s is None else
                                f"{eta_s // 3600} h {(eta_s % 3600) // 60} min" if eta_s >= 3600 else
                                f"{eta_s // 60} min {eta_s % 60} s"),
                        "architecture": m.get("architecture", "t4_dit_v2"),
                        "caption_delta_weight": delta_weight,
                        "paired_images_rank0": int(pair_count.item()),
                        "backward_calls_per_rank": accum,
                        "warmup_steps": lr_cfg["warmup_steps"],
                        "batch_per_gpu": batch_size,
                        "effective_batch": effective,
                        "image_size": c["data"]["image_size"],
                    })
                    if val_loss is not None and math.isfinite(val_loss):
                        metrics["val"] = round(val_loss, 6)
                    if clip_val is not None and math.isfinite(clip_val):
                        metrics["clip"] = round(clip_val, 4)
                    if kid_val is not None and math.isfinite(kid_val):
                        metrics["kid"] = round(kid_val, 6)
                    if replay_final:
                        for key in ("lr", "paired_images_rank0", "phase_seconds", "data_pos", "attempts"):
                            if key in final_stats:
                                metrics[key] = final_stats[key]
                        clip_val, val_loss, kid_val = (
                            metrics.get(name) if metrics.get(name+"_step") == step else None
                            for name in ("clip", "val", "kid")
                        )
                        previous = trim_history(read_json(history_file),step-1)
                        write_json(history_file, previous or {key: [] for key in ("step", "loss", "clip", "val", "kid")})
                    write_json(stats_path, metrics)
                    append_history(
                        train_dir, step, loss_item, clip_val, val_loss, kid_val,
                        lr=metrics["lr"],
                        images_per_sec=round(ips, 2),
                        grad_norm=norm_item,
                        data_wait_pct=round(min(100.0, data_wait_pct), 2),
                        cycle=cycle,
                    )
                    write_json(train_dir/"events.json",{"step":step,"completed":last_completed,
                               "deferred":deferred})
                    print(
                        f"step {step}/{total_steps} | loss={metrics['loss']} | ips={ips:.1f} | "
                        f"data_wait={metrics['data_wait_pct']:.1f}% | lr={lr:.2e}",
                        flush=True,
                    )

                if stop_now or ((not max_cycles_mode) and step >= total_steps):
                    break
            if pending_save is not None:
                pending_save.result(timeout=timeout)
                pending_save = None
        if c.get("benchmark"):
            write_json(train_dir/f"rank-{rank}.json",dict(rank=rank,
                       peak_bytes=torch.cuda.max_memory_allocated(dev) if amp else None,
                       memory_headroom=1.-torch.cuda.max_memory_allocated(dev)/torch.cuda.get_device_properties(dev).total_memory if amp else None,
                       data_wait_pct=100*data_wait_acc/max(step_time_acc,1e-8),initial_wait_s=initial_wait,
                       queue_age_s=max([0]+[time.time()-p.stat().st_mtime for p in (train_dir/"requests").glob("request-*.json")]),
                       step_seconds=durations))
        if multi:
            disk_flag = torch.tensor(int(disk_pause.is_set()), device=dev)
            dist.broadcast(disk_flag, src=0)
            if disk_flag.item():
                disk_pause.set()
        if disk_pause.is_set():
            stop_requested = True
            halt_reason = "disk_space"
        final_status = "stopped" if stop_requested else "finished"
        if main and stop_requested:
            halt_reason = halt_reason or stop_cause() or "controller"
            (train_dir / "sigterm").unlink(missing_ok=True)
        if main:
            from src.train.checkpoint import list_checkpoints
            final_file = train_dir / "checkpoints" / f"step-{step:09d}.pt"
            if not final_file.is_file():
                final_file = train_dir / "checkpoints" / "last.pt"
            if not disk_pause.is_set():
                if not final_file.is_file() or final_file.is_symlink():
                    raise RuntimeError("Missing final checkpoint")
                if backup_cb:
                    backup_cb(final_file, step)
            else:
                print(f"Disk pause at step {step}. Last committed checkpoint step: {committed_step}.", flush=True)
            write_json(train_dir / "exit_status.json", {"status":final_status,"step":step,"total":total_steps,"stop_reason":halt_reason,
                       "committed_step": committed_step,
                       "dataset_start_step": dataset_start,
                       "cycle": cycle, "total_cycles": total_cycles,
                       "data_pos":data_pos,"attempts":attempts,"phase_seconds":times,
                       "step_seconds":durations if c.get("benchmark") else []})
        return {"step": step, "total": total_steps, "cycle": cycle, "total_cycles": total_cycles,
                "status": final_status, "stop_reason": halt_reason, "committed_step": committed_step}
    except BaseException:
        if pending_save is not None:
            try:
                pending_save.result(timeout=timeout)
            except Exception as save_exc:
                print(f"Pending checkpoint save failed during exit: {save_exc}", flush=True)
        raise
    finally:
        _shutdown_loader(loader if "loader" in locals() else None)
        eval_store.close()
        del text_enc, vae, evaluator
        gc.collect()
        _maybe_empty_cache(dev)


def launch_ddp(c: dict, data_run_dir: Path, train_dir: Path, *, force: bool = False) -> None:
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    use_cuda = torch.cuda.is_available() and not c.get("tiny")
    if use_cuda:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
    else:
        dev = torch.device("cpu")

    # Separate process SIGTERM from explicit user_stop so crashes are NEVER masked as "stopped cleanly".
    def _on_sigterm(*_):
        # Signal handlers must not interrupt a checkpoint writer or a collective.
        # A shared marker lets rank zero coordinate the pause on every rank.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            (train_dir / "sigterm").touch()
        except OSError:
            pass

    def _on_sigint(*_):
        (train_dir / "user_stop").touch()
        (train_dir / "stop").touch()

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigint)

    if world > 1:
        backend = "nccl" if use_cuda else "gloo"
        kwargs = dict(timeout=timedelta(seconds=int(c["server"]["heartbeat_timeout_seconds"])))
        if use_cuda:
            try:
                if "device_id" in inspect.signature(dist.init_process_group).parameters:
                    kwargs["device_id"] = dev
            except (TypeError, ValueError):
                pass
        try:
            dist.init_process_group(backend, **kwargs)
        except TypeError:
            kwargs.pop("device_id", None)
            dist.init_process_group(backend, **kwargs)

    from src.config import session_budget
    deadline = session_budget(c)["stop"]
    backup_mgr = None
    backup_cb = None
    is_pending = None
    if rank == 0 and not c.get("supervised") and c["storage"]["backup"] != "none":
        from src.control.backup import BackupManager
        backup_mgr = BackupManager(c, train_dir.name, train_dir.parent.parent / "backup_train_status.json",kind="model")
        is_pending = backup_mgr.is_pending

        def _backup_ckpt(ckpt_path: Path, _step: int):
            from src.train.checkpoint import list_checkpoints
            keep_n = max(1, int(c["train"]["keep_checkpoints"]))
            keep_rels = {f"checkpoints/{p.name}" for p in list_checkpoints(train_dir)[:keep_n]}
            backup_mgr.prune_checkpoints(keep_rels, kind="model")
            items = [(ckpt_path, f"checkpoints/{ckpt_path.name}")]
            for extra in (train_dir / "stats.json", train_dir / "eval" / "history.json"):
                doc = read_json(extra, {}) or {}
                recorded = doc.get("step")
                if isinstance(recorded, list):
                    recorded = recorded[-1] if recorded else None
                if recorded == _step:
                    items.append((extra, extra.relative_to(train_dir).as_posix()))
            backup_mgr.queue_files_batch(items, kind="model")

        backup_cb = _backup_ckpt
    try:
        train_loop(
            c, data_run_dir, train_dir, rank=rank, world=world, device=dev,
            force=force, backup_cb=backup_cb, is_pending_upload=is_pending, session_deadline=deadline,
        )
    except Exception as exc:
        # torchrun returns the same exit code for most failures. Keep the cause
        # per rank so a secondary NCCL disconnect cannot hide a bad checkpoint.
        if c.get("supervised"):
            transient = isinstance(exc, (TimeoutError, ConnectionError)) or (
                isinstance(exc, OSError) and exc.errno in {errno.EAGAIN, errno.EINTR, errno.ETIMEDOUT}
            ) or type(exc).__name__ in {"DistNetworkError", "DistStoreError"} or any(
                token in str(exc).lower() for token in (
                    "watchdog caught collective operation timeout", "nccl system error",
                    "connection closed by peer", "connection reset by peer", "nccl remote error",
                    "cuda error: the launch timed out", "dataloader worker (pid(s)"
                )
            )
            try:
                write_json(train_dir / f"worker_exit_{rank}.json", {
                    "attempt": c.get("attempt"), "type": type(exc).__name__, "transient": transient,
                })
            except OSError:
                pass
        traceback.print_exc()
        raise
    finally:
        if backup_mgr is not None:
            backup_mgr.close(wait=True)
        if dist.is_initialized():
            dist.destroy_process_group()
