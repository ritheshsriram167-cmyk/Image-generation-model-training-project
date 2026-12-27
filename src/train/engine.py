import copy
import inspect
import math
import os
import signal
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from src.core import read, run_dir, workspace, write
from src.data.prepare import status
from src.model.dit import DiT
from src.model.flow import objective
from src.train.batches import Batches, Text
from src.train.backup import Backups, recover
from src.train.evaluate import Evaluation
from src.train.offload import CPUAdamW
from src.train.storage import checkpoints, export, load_export, remote, restore, save_snapshot, snapshot, snapshot_state


def schedule(t: dict, step: int) -> float:
    if step <= t["warmup"]:
        return t["lr"] * step / max(t["warmup"], 1)
    fraction = (step-t["warmup"]) / max(1, t["steps"]-t["warmup"])
    return t["lr"] * (0.55 + 0.45 * math.cos(math.pi * fraction))


class EMAUpdate:
    """Stage GPU weights in reusable pinned memory and synchronize once per update."""
    def __init__(self, net, ema, optimizer):
        self.net, self.ema = net, ema
        self.pending = None
        self.stage = None
        self.masters = None
        if next(ema.parameters()).device.type == "cpu":
            if isinstance(optimizer, CPUAdamW):
                self.masters = optimizer.masters
            elif next(net.parameters()).is_cuda:
                self.stage = [torch.empty_like(p, device="cpu", pin_memory=True) for p in net.parameters()]

    def finish(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    @torch.no_grad()
    def __call__(self, decay: float, pool=None) -> None:
        self.finish()
        target = list(self.ema.parameters())
        source = list(self.net.parameters())
        if self.stage is not None:
            for host, gpu in zip(self.stage, source, strict=True):
                host.copy_(gpu, non_blocking=True)
            torch.cuda.current_stream(source[0].device).synchronize()
            source = self.stage
            if pool is not None:
                # Only the independent pinned snapshot can be read asynchronously.
                self.pending = pool.submit(torch._foreach_lerp_, target, source, 1-decay)
                return
        elif self.masters is not None:
            source = self.masters
        torch._foreach_lerp_(target, source, 1 - decay)


def build_optimizer(net, t: dict, amp: bool):
    if t["optimizer_cpu"]:
        return CPUAdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"],
                        betas=(0.9, 0.99), foreach=True)
    if amp:
        try:
            return torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"],
                                     betas=(0.9, 0.99), fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"],
                             betas=(0.9, 0.99), foreach=amp)


def _stage_microbatch(take, micro: int, copy_stream, compute_stream):
    if copy_stream is None:
        return take(micro)
    with torch.cuda.stream(copy_stream):
        batch = take(micro)
    return batch


def _consume_microbatch(batch, copy_stream, compute_stream):
    if copy_stream is not None:
        compute_stream.wait_stream(copy_stream)
        for tensor in batch:
            if torch.is_tensor(tensor) and tensor.is_cuda:
                tensor.record_stream(compute_stream)
    return batch


def train(c: dict, ids: list[str], device: torch.device, rank: int) -> None:
    t, run = c["train"], run_dir(c, ids)
    run.mkdir(parents=True, exist_ok=True)
    multi, main = t["gpus"] > 1, rank == 0
    amp = device.type == "cuda"
    if amp:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    if status(c, ids)["stage"] != "ready":
        raise ValueError("Complete preparation for this selection first.")
    data = Batches(c, workspace(c, ids))
    safety = c["backup"]
    cloud = main and safety.get("active")
    if main:
        recover(c, run, data.fingerprint)
        if cloud and read(run / "backup.json", {}).get("state") == "unconfigured":
            cloud = False
        if not checkpoints(run):
            remote(c, run)
    if multi:
        dist.barrier()
    torch.manual_seed(t["seed"])
    if t["init_weights"] and not checkpoints(run):
        meta = copy.deepcopy(c)
        net = load_export(meta, Path(t["init_weights"])).train().requires_grad_(True)
        if (meta["network"] != c["network"] or meta["models"] != c["models"]
                or meta["data"]["tokens"] != c["data"]["tokens"]):
            raise ValueError("The attached model does not match the current configuration.")
        if main:
            print("Starting at step 0 from attached EMA weights with a new optimizer.", flush=True)
    else:
        net = DiT(**c["network"])
    net.checkpoint_blocks = t["checkpoint_blocks"]
    ema_device = torch.device("cpu") if t["ema_cpu"] else device
    ema = copy.deepcopy(net).eval().requires_grad_(False).to(ema_device) if main else None
    net.to(device)
    if main:
        print(f"{sum(p.numel() for p in net.parameters()):,} parameters, "
              f"{len(data.train)} train / {len(data.val)} validation, "
              f"effective batch {t['batch']*t['gpus']*t['accumulate']} "
              f"(batch={t['batch']} x gpus={t['gpus']} x accum={t['accumulate']}, "
              f"ckpt_blocks={t['checkpoint_blocks']})", flush=True)
    wrapped = DDP(net, device_ids=[rank] if amp else None, gradient_as_bucket_view=True,
                  static_graph=False) if multi else net
    optimizer = build_optimizer(net, t, amp)
    if main:
        print(f"Optimizer {type(optimizer).__name__}, EMA {ema_device}, T5 CPU {t['text_cpu']}, "
              f"text cache {t['text_cache_mb']} MiB", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=4096)
    step, attempt = restore(run, net, ema, optimizer, scaler, data.fingerprint)
    if main:
        history = [m for m in read(run / "history.json", []) if m["step"] <= step]
        metrics = history[-1].copy() if history else {}
        write(run / "history.json", history)
        write(run / "stats.json", dict(metrics, step=step))
        if step:
            model = export(c, ema, step)
            if cloud and step == t["steps"]:
                snapshot(model, run / "final.safetensors")
                with ThreadPoolExecutor(1) as pool:
                    Backups(run, data.fingerprint, pool).schedule(step, True, True)
    if step >= t["steps"]:
        return
    if main:
        update_ema = EMAUpdate(net, ema, optimizer)
    text = Text(c, device)
    evaluation = Evaluation(c, text) if main else None
    started, initial, skips = time.monotonic(), step, 0
    effective = t["gpus"] * t["batch"] * t["accumulate"]
    gen = torch.Generator(device=device)
    copy_stream = torch.cuda.Stream(device=device) if amp else None
    compute_stream = torch.cuda.current_stream(device=device) if amp else None
    if amp:
        torch.cuda.reset_peak_memory_stats(device)
    with (data.prefetch(rank, text) as take, ThreadPoolExecutor(1) as ema_pool,
          ThreadPoolExecutor(1) as save_pool, ThreadPoolExecutor(1) as sync_pool):
        backups = Backups(run, data.fingerprint, sync_pool)
        pending_save = None
        next_batch = _stage_microbatch(take, attempt * t["accumulate"], copy_stream, compute_stream)
        optimizer.zero_grad(set_to_none=True)
        while step < t["steps"]:
            lr = schedule(t, step + 1)
            optimizer.param_groups[0]["lr"] = lr
            total = torch.zeros((), device=device)
            accum = t["accumulate"]
            base_micro = attempt * accum
            for j in range(accum):
                micro = base_micro + j
                seed = t["seed"] + micro * t["gpus"] + rank
                batch = _consume_microbatch(next_batch, copy_stream, compute_stream)
                # Overlap H2D DMA of the upcoming microbatch with forward/backward of this one.
                next_batch = _stage_microbatch(take, micro + 1, copy_stream, compute_stream)
                sync = not multi or j + 1 == accum
                with nullcontext() if sync else wrapped.no_sync():
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        loss = objective(wrapped, *batch, gen.manual_seed(seed))
                        loss = loss / accum
                    total += loss.detach()
                    scaler.scale(loss).backward()
            attempt += 1
            if multi:
                dist.all_reduce(total)
                total /= t["gpus"]
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"], error_if_nonfinite=not amp)
            old = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < old:
                skips += 1
                optimizer.zero_grad(set_to_none=True)
                if main:
                    print("Skipped overflowing update, new FP16 scale", scaler.get_scale(), flush=True)
                if skips > 12:
                    raise FloatingPointError("Repeated FP16 overflow. Lower train.lr and restart.")
                continue
            skips = 0
            step += 1
            optimizer.zero_grad(set_to_none=True)
            del batch, loss
            logging = step == 1 or step % t["log_every"] == 0 or step == t["steps"]
            if logging and not torch.isfinite(total):
                raise FloatingPointError("Non-finite loss. Check latents and lower the learning rate.")
            flag = torch.zeros((), dtype=torch.int32, device=device)
            if amp and logging:
                peaks = torch.zeros(t["gpus"], device=device)
                peaks[rank] = torch.cuda.max_memory_allocated(device) / 2**30
                if multi:
                    dist.all_reduce(peaks)
                if main:
                    metrics["memory"] = [round(v, 2) for v in peaks.tolist()]
            if main:
                update_ema(min(t["ema"], (1 + step) / (10 + step)), ema_pool)
                elapsed = time.monotonic() - started
                stop = (run / "stop").exists() or (t["max_minutes"] > 0 and elapsed >= 60*t["max_minutes"])
                final = stop or step == t["steps"]
                saving = final or step % t["save_every"] == 0
                syncing = cloud and (final or step == safety["first_save"] or step % safety["cloud_every"] == 0)
                local = saving or syncing or step == safety["first_save"] or step % safety["local_every"] == 0
                evaluate = saving or any(run.glob("request-*.json"))
                if evaluate or local:
                    update_ema.finish()
                if local:
                    if pending_save is not None:
                        pending_save.result()
                        pending_save = None
                    state_cpu = snapshot_state(net, ema, optimizer, scaler, step, attempt, run.name, data.fingerprint)
                    if syncing or final:
                        save_snapshot(c, run, state_cpu, publish=saving)
                        if syncing:
                            backups.schedule(step, step == t["steps"], final)
                    else:
                        pending_save = save_pool.submit(save_snapshot, c, run, state_cpu, publish=saving)
                if evaluate:
                    if ema_device != device:
                        ema.to(device)
                    try:
                        if saving and not stop:
                            scores = evaluation.report(ema, data, run, step)
                            if "clip" in scores:
                                metrics["score_step"] = step
                            metrics.update(scores)
                        evaluation.serve(ema, run)
                    finally:
                        if ema_device != device:
                            ema.to(ema_device)
                        if amp and ema_device != device:
                            free_mem, _ = torch.cuda.mem_get_info(device)
                            if free_mem < 2 * 2**30:
                                torch.cuda.empty_cache()
                if saving or logging:
                    elapsed = max(1e-6, time.monotonic() - started)
                    metrics["throughput"] = round((step - initial) * effective / elapsed, 3)
                    eta = round(elapsed * (t["steps"] - step) / (step - initial))
                    loss_val = total.item()
                    if not math.isfinite(loss_val):
                        raise FloatingPointError("Non-finite loss. Check latents and lower the learning rate.")
                    norm_val = norm.item()
                    metrics.update(step=step, loss=loss_val, lr=lr,
                                   grad_norm=norm_val if math.isfinite(norm_val) else None)
                    hits = getattr(text, "cache_hits", 0)
                    misses = getattr(text, "cache_misses", 0)
                    if hits + misses:
                        metrics["text_cache_hit"] = round(hits / (hits + misses), 3)
                    history.append(metrics.copy())
                    write(run / "history.json", history)
                    write(run / "stats.json", dict(metrics, eta=f"{eta//60}m {eta%60}s"))
                    print(metrics, flush=True)
                if final:
                    flag.fill_(1)
            if multi:
                dist.broadcast(flag, src=0)
            if flag.item():
                break
        if pending_save is not None:
            pending_save.result()


def launch(c: dict, ids: list[str]) -> None:
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != c["train"]["gpus"] or torch.cuda.device_count() < world:
        raise RuntimeError(f"Select GPU T4 x{c['train']['gpus']} in Kaggle, then restart.")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
    torch.cuda.set_device(rank)
    torch.backends.cuda.enable_flash_sdp(False)
    props = torch.cuda.get_device_properties(rank)
    print(f"Rank {rank}/{world}: {props.name} ({props.total_memory/2**30:.1f} GiB)", flush=True)
    run = run_dir(c, ids)
    run.mkdir(exist_ok=True, parents=True)
    def stop(*_):
        (run / "stop").touch()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if world > 1:
        kwargs = dict(timeout=timedelta(minutes=45))
        try:
            params = inspect.signature(dist.init_process_group).parameters
        except (TypeError, ValueError):
            params = {}
        if "device_id" in params:
            kwargs["device_id"] = torch.device("cuda", rank)
        try:
            dist.init_process_group("nccl", **kwargs)
        except TypeError:
            kwargs.pop("device_id", None)
            dist.init_process_group("nccl", **kwargs)
    try:
        train(c, ids, torch.device("cuda", rank), rank)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            f"GPU {rank} ran out of memory. Switch to lean or lower train.batch and "
            "increase train.accumulate proportionally. Check for another GPU process."
        ) from exc
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
