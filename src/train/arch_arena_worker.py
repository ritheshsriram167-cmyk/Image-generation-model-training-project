"""Isolated single-GPU worker for the 360p Neural Network Arena (NN1-NN4) & Backward Pass Test.

Supports both single-GPU execution and Dual-T4 parallel execution via `--prep-only`,
`--cache-file` (atomic shared CPU tensor cache written once by GPU 0), `--task-file`
(subset of case chains assigned to this GPU slot), and `--slot <0|1>`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import io
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.train.diagnostic_pool import (
    ARENA_PROTOCOL, BW_MODES, DEFAULT_MAX_CYCLES, PATIENCE, choose_photos, load_model, publish_status,
    refine_photos, shared_inputs, take_groups,
)
from src.config import pin_worker_thread, read_json, write_json
from src.data.coordinator import read_raw_bytes
from src.data.labels import clean_external_caption, read_sidecar_caption
from src.data.worker import RealCaptioner, RealTextEncoder, RealVAE, medium_caption, normalize_caption, to_rgb_white
from src.metrics import compute_cqi
from src.model.architectures import (
    ARCH_META,
    TARGET_360P_SIZE,
    build_architecture,
    model_size_report,
)
from src.model.flow import SCHFRCalibration, compute_sc_loss, flow_losses
from src.model.sample import sample_latents
from src.train.fidelity_worker import _fit_code
from src.train.optim import CPUAdamW, EMAUpdater
from src.train.schedule import lr_at_step

DEVICE = torch.device("cuda:0")


def _configure_cuda_backends() -> None:
    if not torch.cuda.is_available():
        return
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    try:
        cap = torch.cuda.get_device_capability(0)
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(cap[0] >= 8)
        if cap[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def _available_host_ram_gib() -> float | None:
    try:
        import psutil
        return float(psutil.virtual_memory().available) / 2**30
    except Exception:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return float(int(parts[1]) * 1024) / 2**30
        except OSError:
            pass
    return None


def _make_adamw_grouped(net: torch.nn.Module, *, lr: float, weight_decay: float, offload_cpu: bool):
    """Exclude norms, biases, gates, register tokens & memory banks from weight decay."""
    no_decay_tokens = ("bias", "norm", "cond_gate", "skip_gates", "v_res_logit", "reg_tokens", "memory_bank", "final_table")
    decay_p, no_decay_p = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        if p.ndim <= 1 or any(tok in low for tok in no_decay_tokens):
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    groups = []
    if decay_p:
        groups.append({"params": decay_p, "weight_decay": weight_decay})
    if no_decay_p:
        groups.append({"params": no_decay_p, "weight_decay": 0.0})
    if offload_cpu:
        return CPUAdamW(groups, lr=lr)
    try:
        return torch.optim.AdamW(groups, lr=lr, fused=True)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=lr, foreach=True)


def _hash_weights(net: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for p in net.parameters():
        t = p.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            t = t.view(torch.uint8)
        digest.update(t.numpy())
    return digest.hexdigest()


def _read_photo(row, source, data, *, size: tuple[int, int]):
    path, member, expected = row
    limit = data["max_file_mb"] * 2**20
    skip_external = bool(data.get("_skip_external_captions"))
    caption = None
    if source is not None:
        ds, column = source
        example = ds[member]
        val = example[data["hf_column"]] or {}
        raw = val.get("bytes")
        if raw is None and val.get("path"):
            raw, _ = read_raw_bytes(val["path"], -1, limit)
        if column and not skip_external:
            caption = clean_external_caption(example.get(column))
    else:
        raw, _ = read_raw_bytes(path, member, limit)
        if member < 0 and raw and not skip_external:
            caption = read_sidecar_caption(path)
    if not raw or len(raw) > limit:
        return None
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Dataset changed after scanning. Refresh it before running the Arena.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > data["max_pixels"]:
                return None
            rgb = to_rgb_white(ImageOps.exif_transpose(im))
            upscaled = rgb.width < size[0] or rgb.height < size[1]
            cropped = ImageOps.fit(rgb, size, method=Image.Resampling.LANCZOS)
            cropped.info.clear()
            return cropped, caption, hashlib.sha256(cropped.tobytes()).hexdigest(), upscaled, rgb.size
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return None


def _sharpness_ratio(gen_rgb: torch.Tensor, ref_rgb: torch.Tensor) -> float:
    def _lap_var(t: torch.Tensor) -> float:
        gray = t.float().mean(dim=0)
        if min(gray.shape) < 3:
            return 1.0
        lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
        return float(lap.var(unbiased=False).item())
    r = _lap_var(ref_rgb)
    return round(100.0 * _lap_var(gen_rgb) / max(r, 1e-6), 2)


def _chunked_vae_encode(vae: RealVAE, padded_np: np.ndarray, *, batch_size: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    means, logvars = [], []
    bs = max(1, int(batch_size))
    n = padded_np.shape[0]
    i = 0
    while i < n:
        chunk = padded_np[i : min(n, i + bs)]
        try:
            m, lv = vae.encode(torch.from_numpy(chunk))
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            torch.cuda.empty_cache()
            continue
        means.append(m.detach().cpu())
        logvars.append(lv.detach().cpu())
        i += chunk.shape[0]
    return torch.cat(means, dim=0), torch.cat(logvars, dim=0)


def _chunked_vae_decode_cpu(vae: RealVAE, latents: torch.Tensor, *, batch_size: int = 2) -> torch.Tensor:
    outs = []
    bs = max(1, int(batch_size))
    n = latents.shape[0]
    i = 0
    while i < n:
        chunk = latents[i : min(n, i + bs)]
        try:
            dec = vae.decode(chunk)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            torch.cuda.empty_cache()
            continue
        outs.append(dec.detach().cpu())
        i += chunk.shape[0]
    return torch.cat(outs, dim=0)


def _prepare_shared(cfg: dict, work: Path, status):
    started = time.monotonic()
    plan = read_json(work / "candidates.json")
    max_photos = max(int(s["count"]) for s in cfg["cases"])
    size = tuple(TARGET_360P_SIZE)
    source = None
    if plan.get("hf"):
        from src.data.catalog import hf_dataset
        ds, _, column = hf_dataset(plan["hf"], cfg["data"])
        source = ds, column
    status(f"Selecting {max_photos} distinct 360p photos")
    fresh_florence = str(cfg.get("caption", {}).get("mode", "florence")).lower() == "florence"
    caption_data = {**cfg["data"], "_skip_external_captions": fresh_florence}
    picked = choose_photos(plan, source, caption_data, size, max_photos, _read_photo)
    photos, captions, hashes, upscaled, sizes = map(list, zip(*picked))

    # Write exact 360p reference crops concurrently for side-by-side contact sheets.
    def _save_target(pair):
        idx, im = pair
        tmp = work / f"arena_target_{idx}.png.tmp"
        im.save(tmp, format="PNG")
        tmp.replace(work / f"arena_target_{idx}.png")

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(photos)))) as pool:
        list(pool.map(_save_target, enumerate(photos, 1)))

    missing = [i for i, txt in enumerate(captions) if not txt]
    if missing:
        status(f"Captioning {len(missing)} selected photo(s)")
        captioner = load_model(RealCaptioner, cfg, "caption", DEVICE)
        num_beams = int(cfg.get("caption", {}).get("num_beams", 3))
        cap_bs = max(1, min(8, len(missing)))
        for s_i in range(0, len(missing), cap_bs):
            sub_idx = missing[s_i : s_i + cap_bs]
            sub_out = captioner.caption_batch([photos[i] for i in sub_idx], num_beams=num_beams)
            for i, txt in zip(sub_idx, sub_out, strict=True):
                captions[i] = txt
        del captioner
        gc.collect()
        torch.cuda.empty_cache()
    prompts = [medium_caption(t) if fresh_florence else normalize_caption(t) for t in captions]
    if any(not t.strip() for t in prompts):
        raise ValueError("Selected photos need usable captions.")

    status("Encoding prompts once for all architectures")
    encoder = load_model(RealTextEncoder, cfg, "text", DEVICE)
    h, mask = encoder.encode_padded(prompts + [""])
    seen_texts = set()
    tagged = False
    for p in prompts:
        k = p.casefold()
        if k in seen_texts:
            tagged = True
        seen_texts.add(k)
    if tagged or any(torch.equal(h[i], h[j]) for i in range(max_photos) for j in range(i + 1, max_photos)):
        tagged = True
        prompts = [f"Photo {i+1}. {text}" for i, text in enumerate(prompts)]
        h, mask = encoder.encode_padded(prompts + [""])
        if any(torch.equal(h[i], h[j]) for i in range(max_photos) for j in range(i + 1, max_photos)):
            raise ValueError("Multiple prompts still encode identically after tagging.")
    if not torch.isfinite(h).all():
        raise FloatingPointError("Non-finite text features")
    del encoder
    gc.collect()
    torch.cuda.empty_cache()

    status("Encoding 640x360 latents & measuring SD-VAE ceiling")
    vae = load_model(RealVAE, cfg, "vae", DEVICE)
    scale = float(vae.config.scaling_factor)
    rgb = np.stack([np.asarray(im) for im in photos])
    target_cpu = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
    target = target_cpu.to(DEVICE)
    width, height = size
    extra = -width % 8
    padded = np.pad(rgb, ((0, 0), (0, 0), (extra // 2, extra - extra // 2), (0, 0)), mode="edge")
    mean_cpu, logvar_cpu = _chunked_vae_encode(vae, padded, batch_size=4)
    if not torch.isfinite(mean_cpu).all() or not torch.isfinite(logvar_cpu).all():
        raise FloatingPointError("Non-finite SD-VAE encodings")
    latents = mean_cpu.to(DEVICE)
    recon_cpu = _chunked_vae_decode_cpu(vae, latents, batch_size=2)
    recon = ((recon_cpu.to(DEVICE).clamp(-1, 1) + 1) * 127.5).round().byte()[:, :, :, extra // 2 : extra // 2 + width]
    vae_cqi = [compute_cqi(r, t, round_score=False) for r, t in zip(recon, target, strict=True)]
    del recon_cpu, recon
    fitted_cqi, oom_photos = refine_photos(
        cfg, work, status, vae, _fit_code, latents, target, extra // 2, vae_cqi, height)

    info = {
        "resolution": f"{width}x{height}",
        "latent_hw": list(latents.shape[-2:]),
        "source_sizes": [list(s) for s in sizes],
        "upscaled": [bool(u) for u in upscaled],
        "train_hashes": hashes,
        "tagged": tagged,
        "prompts": prompts,
        "vae_cqi": [round(float(x), 2) for x in vae_cqi],
        "fitted_cqi": [round(float(x), 2) for x in fitted_cqi],
        "fit_oom_photos": oom_photos,
        "elapsed_s": round(time.monotonic() - started, 3),
    }
    write_json(work / "inputs.json", info)
    return dict(
        vae=vae,
        h=h.detach(),
        mask=mask.detach(),
        latents=(latents * scale).detach(),
        target=target.detach(),
        offset=extra // 2,
        info=info,
    )


def _save_shared_cache(cache: dict, cache_file: Path) -> None:
    payload = {
        "h": cache["h"].detach().cpu(),
        "mask": cache["mask"].detach().cpu(),
        "latents": cache["latents"].detach().cpu(),
        "target": cache["target"].detach().cpu(),
        "offset": int(cache["offset"]),
        "info": cache["info"],
    }
    tmp = cache_file.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_file)


def _load_shared_cache(cfg: dict, cache_file: Path, *, vae=None) -> dict:
    payload = torch.load(cache_file, map_location="cpu", weights_only=True)
    if vae is None:
        vae = load_model(RealVAE, cfg, "vae", DEVICE)
    return {
        "vae": vae,
        "h": payload["h"].to(DEVICE),
        "mask": payload["mask"].to(DEVICE),
        "latents": payload["latents"].to(DEVICE),
        "target": payload["target"].to(DEVICE),
        "offset": int(payload["offset"]),
        "info": payload["info"],
    }


def _chunked_sample_rgb(ema_net, fixed_noise, h, mask, vae, *, steps: int, chunk: int) -> tuple[torch.Tensor, int]:
    """Sample latents and decode directly to uint8 RGB GPU tensors (avoids CPU/PIL round-trip)."""
    n = fixed_noise.shape[0]
    scale = float(vae.config.scaling_factor)
    rgb_chunks = []
    decode_bs = max(1, min(chunk, 4))
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        k = j - i
        with torch.autocast("cuda", dtype=torch.float16):
            z = sample_latents(
                ema_net, fixed_noise[i:j],
                h[-1:].expand(k, -1, -1), mask[-1:].expand(k, -1),
                h[i:j], mask[i:j],
                sampler="am2_pc", guidance=1.0, rescale_cfg=0.0, steps=steps,
            )
        scaled = z.float() / scale
        for di in range(0, k, decode_bs):
            dj = min(k, di + decode_bs)
            dec = vae.decode(scaled[di:dj])
            if not torch.isfinite(dec).all():
                raise FloatingPointError("Non-finite VAE decoded output")
            rgb_chunks.append(((dec.clamp(-1, 1) + 1.0) * 127.5).round().byte())
    rgb = torch.cat(rgb_chunks, dim=0)
    return rgb, int(rgb.shape[-1])


class ArenaStage:
    """Runs one (architecture, photo_count / backward_passes) stage at 640x360 with matched settings."""

    def __init__(self, cfg: dict, cache: dict, spec: dict, parent_state: dict | None):
        self.cfg = cfg
        self.spec = spec
        self.arch_id = spec["arch_id"]
        self.scale = cfg["scale"]
        self.seed = int(cfg["seed"])
        self.train_count = int(spec["count"])
        self.default_steps = int(cfg["eval_steps"])
        self.end = float(cfg["schedule_seconds"])
        self.max_cycles = int(cfg.get("max_cycles", DEFAULT_MAX_CYCLES))
        self.backward_passes = spec.get("backward_passes", cfg.get("backward_passes", 1))
        if type(self.backward_passes) is not int or not 1 <= self.backward_passes <= 32:
            raise ValueError("Invalid backward pass count")
        self.backward_mode = spec.get("backward_mode", cfg.get("backward_mode", "repeat_graph"))
        if self.backward_passes == 1:
            self.backward_mode = "baseline"
        elif self.backward_mode not in BW_MODES:
            raise ValueError("Invalid backward pass mode")
        # Start fast on 14.56 GiB T4: let _probe() enable grad_ckpt / shrink batches only on OOM!
        self.use_grad_ckpt = bool(self.scale == "max_5gb")
        self.offload_cpu = bool(self.scale == "max_5gb")
        default_mb = self.train_count if self.scale == "screen" else (5 if self.scale == "medium" else (4 if self.scale == "large" else 1))
        self.micro_bs = max(1, min(self.train_count, int(cfg.get("micro_bs") or default_mb)))
        self.sample_chunk = max(1, min(self.train_count, 2 if self.offload_cpu else (5 if self.scale in ("medium", "large") else self.train_count)))
        n = self.train_count
        indices = list(range(n)) + [-1]
        self.h = cache["h"][indices]
        self.mask = cache["mask"][indices]
        self.latents = cache["latents"][:n]
        self.target = cache["target"][:n]
        self.offset = cache["offset"]
        self.vae = cache["vae"]
        self.text_dim = int(self.h.shape[-1])
        self.lat_h = int(self.latents.shape[-2])
        rng = torch.Generator(device=DEVICE).manual_seed(self.seed + 1701)
        base_noise = torch.randn(self.latents[:1].shape, device=DEVICE, generator=rng)
        self.fixed_noise = base_noise.expand(n, -1, -1, -1).contiguous()
        self.parent_loaded = False
        self._parent_ref = parent_state
        self.net = self.ema = self.opt = self.scaler = self.ema_updater = None
        self._init_model(parent_state)
        clean_sd = (
            {k: v.detach().clone() for k, v in parent_state.items()}
            if parent_state is not None
            else (None if self.offload_cpu else {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()})
        )
        # Exercise configured retained-graph passes (or up to 4 passes for recomputing modes).
        # Warm-up never contributes to the measured model or work counters.
        configured = self.backward_passes
        try:
            self.backward_passes = configured if self.backward_mode == "repeat_graph" else min(4, configured)
            self._probe()
        finally:
            self.backward_passes = configured
        if not self._reset_after_probe(clean_sd):
            self._free_models()
            self._init_model(parent_state)
        del clean_sd
        self._parent_ref = None
        self.parent_loaded = parent_state is not None
        self.initial_hash = _hash_weights(self.net)
        self.size_info = model_size_report(self.net)
        torch.cuda.synchronize()

    def _reset_after_probe(self, clean_sd: dict | None) -> bool:
        if clean_sd is None:
            return False
        self.net.load_state_dict(clean_sd)
        if self.offload_cpu:
            ema_sd = self.ema.state_dict()
            self.ema.load_state_dict({k: v.detach().to(device="cpu", dtype=ema_sd[k].dtype) for k, v in clean_sd.items()})
            if hasattr(self.opt, "inner"):
                self.opt.inner.state.clear()
                with torch.no_grad():
                    flat_params = [p for g in self.opt.param_groups for p in g["params"]]
                    for p, master in zip(flat_params, self.opt.masters, strict=True):
                        master.copy_(p.detach().float())
            else:
                self.opt.state.clear()
        else:
            self.ema.load_state_dict(clean_sd)
            self.opt.state.clear()
        for group in self.opt.param_groups:
            group["lr"] = 1e-4
        self.opt.zero_grad(set_to_none=True)
        self.grad_scale = 1024.0
        self.scaler = torch.amp.GradScaler("cuda", init_scale=self.grad_scale)
        self.cal = SCHFRCalibration(DEVICE)
        self.step = 0
        self.opt_steps = 0
        self.total_backward_passes = 0
        self.accepted_passes = 0
        self.backward_calls = 0
        self.loss_evaluations = 0
        self.pass_progress = None
        self.img_passes = 0
        self.skipped = 0
        self.consecutive_skips = 0
        self.elapsed = 0.0
        self.last_loss_t = None
        self.lr = 0.0
        return True

    def _free_models(self) -> None:
        self.net = self.ema = self.opt = self.scaler = self.ema_updater = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _init_model(self, parent_state: dict | None):
        torch.manual_seed(self.seed)
        self.net = build_architecture(
            self.arch_id, self.scale, text_dim=self.text_dim, latent=self.lat_h
        ).to(DEVICE).train()
        self.net.grad_checkpointing = self.use_grad_ckpt
        if parent_state is not None:
            self.net.load_state_dict(parent_state)
        self.opt = _make_adamw_grouped(self.net, lr=1e-4, weight_decay=0.01, offload_cpu=self.offload_cpu)
        # Build EMA directly on CPU when offloading to avoid doubling max_5gb VRAM (~9 GB spike).
        if self.offload_cpu:
            self.ema = build_architecture(
                self.arch_id, self.scale, text_dim=self.text_dim, latent=self.lat_h
            ).to("cpu").eval().requires_grad_(False)
            with torch.no_grad():
                for ep, np_ in zip(self.ema.parameters(), self.net.parameters()):
                    ep.copy_(np_.detach(), non_blocking=False)
                for eb, nb in zip(self.ema.buffers(), self.net.buffers()):
                    eb.copy_(nb.detach(), non_blocking=False)
        else:
            self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.ema_updater = EMAUpdater(self.net, self.ema, optimizer=self.opt)
        self.grad_scale = 1024.0
        self.scaler = torch.amp.GradScaler("cuda", init_scale=self.grad_scale)
        self.cal = SCHFRCalibration(DEVICE)
        self.step = 0
        self.opt_steps = 0
        self.total_backward_passes = 0
        self.accepted_passes = 0
        self.backward_calls = 0
        self.loss_evaluations = 0
        self.pass_progress = None
        self.img_passes = 0
        self.skipped = 0
        self.consecutive_skips = 0
        self.elapsed = 0.0
        self.rng = torch.Generator(device=DEVICE)
        self.last_loss_t: torch.Tensor | None = None
        self.lr = 0.0

    def _batch(self, *, pass_idx: int = 0, rng_step: int | None = None, force_noise: bool = False):
        n = self.train_count
        z = self.latents
        st = self.step if rng_step is None else int(rng_step)
        # The first draw matches the baseline. Each extra pass owns a disjoint
        # stream, including at X=32. A scale retry repeats the original sample.
        self.rng.manual_seed(self.seed + 1_000_003 * (pass_idx + 1) + st)
        if n > 1 and st % int(self.cfg["paired_every"]) == 0:
            noise = torch.randn(z[:1].shape, device=z.device, generator=self.rng).expand_as(z)
            draws = dict(t=z.new_full((n,), 0.999), noise=noise)
        else:
            t = self.cal.sample_timesteps(n, generator=self.rng)
            draws = dict(t=t, use_iw=True)
            if force_noise:
                draws["noise"] = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=self.rng)
        return z, self.h[:n], self.mask[:n], draws

    def _single_backward(
        self, z_all, h_all, m_all, draws_all, *, scale_div: float, progress: float, alpha: float, do_sc: bool,
        repeats: int = 1,
    ) -> torch.Tensor:
        n = z_all.shape[0]
        mb = max(1, min(n, self.micro_bs))
        total_t = torch.zeros((), device=z_all.device, dtype=torch.float32)
        sc_batches = []
        # The comparison must have exactly one combined loss graph per microbatch.
        # Keep the memory-saving, deferred correction in the ordinary architecture arena.
        comparison = "backward_passes" in self.spec
        for i in range(0, n, mb):
            j = min(n, i + mb)
            w = float(j - i) / (float(n) * float(scale_div))
            c_draws: dict = {}
            if draws_all.get("t") is not None:
                c_draws["t"] = draws_all["t"][i:j]
            if draws_all.get("noise") is not None:
                c_draws["noise"] = draws_all["noise"][i:j]
            if "use_iw" in draws_all:
                c_draws["use_iw"] = draws_all["use_iw"]
            with torch.autocast("cuda", dtype=torch.float16):
                loss, parts = flow_losses(
                    self.net, z_all[i:j], h_all[i:j], m_all[i:j], rng=self.rng,
                    loss_type="sc_hfr_latent",
                    schfr_cal=self.cal, progress=progress, curriculum_alpha=alpha,
                    self_correct=do_sc,
                    defer_self_correct=not comparison,
                    defer_reduce=True, **c_draws,
                )
            self.loss_evaluations += 1
            scaled = self.scaler.scale(loss * w)
            for replay in range(repeats):
                # Keep parameters unchanged until the last traversal releases this graph.
                scaled.backward(retain_graph=replay + 1 < repeats)
                self.backward_calls += 1
                if self.pass_progress is not None:
                    self.pass_progress()
            total_t = total_t + loss.detach().float() * (w * repeats)
            sc_b = parts.get("sc_batch")
            if sc_b is not None:
                sc_batches.append((sc_b, float(j - i) / float(n)))
        if sc_batches:
            # Weight deferred self-correction by raw microbatch fraction (matches flow_losses/train.py).
            for sc_b, frac in sc_batches:
                sc_w = 0.20 * frac / float(scale_div)
                l_sc = compute_sc_loss(
                    self.net, sc_b[0], sc_b[1], sc_b[2], sc_b[3], sc_b[4],
                    amp_on=sc_b[6], amp_dtype=sc_b[7], target_sobel_cache=sc_b[5],
                ) * sc_w
                self.scaler.scale(l_sc).backward()
                self.backward_calls += 1
                total_t = total_t + l_sc.detach().float()
        return total_t

    def _finish_opt_step(self, alpha: float, *, max_skipped: int = 25) -> bool:
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        old_scale = self.grad_scale
        self.scaler.step(self.opt)
        self.scaler.update()
        self.grad_scale = self.scaler.get_scale()
        if self.grad_scale < old_scale:
            self.cal.discard_pending()
            self.skipped += 1
            self.consecutive_skips += 1
            if self.consecutive_skips > max_skipped or self.grad_scale <= 0:
                raise FloatingPointError(f"Too many consecutive skipped FP16 updates ({self.arch_id})")
            return False
        self.consecutive_skips = 0
        self.opt_steps += 1
        self.cal.commit(curriculum_alpha=alpha)
        self.ema_updater(min(0.999, (1 + self.opt_steps) / (10 + self.opt_steps)))
        return True

    def _schedule_progress(self, elapsed: float, step_for_prog: int) -> float:
        if float(self.cfg.get("limit_s") or 0) > 0:
            return min(1.0, elapsed / max(1.0, self.end))
        # Cycle/step-based progress prevents slow Xx modes from decaying LR 10x earlier than 1x baseline.
        max_c = int(getattr(self, "max_cycles", 0) or self.cfg.get("max_cycles") or 0)
        cycles = max_c or 1000
        updates_per_cycle = self.backward_passes if self.backward_mode == "inner_steps" else 1
        return min(1.0, step_for_prog / (cycles * updates_per_cycle))

    def update(self, elapsed: float):
        k = self.backward_passes
        mode = self.backward_mode
        inner = mode == "inner_steps"
        updates = k if inner else 1
        passes = 1 if inner else k
        replays = passes if mode == "repeat_graph" else 1
        cycle_loss = torch.zeros((), device=self.latents.device, dtype=torch.float32)
        schedule = self.cfg["schedule"]
        if inner:
            # Match the baseline warm-up and decay as fractions of a comparison cycle.
            schedule = dict(schedule, warmup_steps=schedule["warmup_steps"] * k,
                            total_steps=schedule["total_steps"] * k)
        started = time.monotonic()
        accepted = 0
        while accepted < updates:
            index = self.opt_steps
            now = elapsed + (time.monotonic() - started) if inner else elapsed
            progress = self._schedule_progress(now, index + 1)
            # Fixed cycle-based blur ramp prevents long wall-clock budgets from blurring memorization stages.
            alpha = min(1.0, (index + 1) / 200.0)
            self.lr = lr_at_step(schedule, index + 1, progress=progress)
            for group in self.opt.param_groups:
                group["lr"] = self.lr
            self.opt.zero_grad(set_to_none=True)
            total = torch.zeros_like(cycle_loss)
            for pass_idx in range(passes // replays):
                # The recompute control resets the entire RNG stream on every pass,
                # including timestep, noise and any stochastic self-correction.
                draw = pass_idx if mode == "accum_fresh_noise" else 0
                batch = self._batch(pass_idx=draw, rng_step=index)
                total = total + self._single_backward(
                    *batch, scale_div=float(passes), progress=progress, alpha=alpha,
                    do_sc=index >= 14 and (index + 1) % 6 == 0, repeats=replays,
                )
                self.total_backward_passes += replays
                self.img_passes += int(batch[0].shape[0]) * replays
            if not self._finish_opt_step(alpha):
                # An overflow consumed work but did not update weights. Retry this
                # update without repeating previously accepted inner updates.
                continue
            self.accepted_passes += passes
            cycle_loss = cycle_loss + total
            accepted += 1
        self.step += 1
        self.last_loss_t = cycle_loss / updates

    def measured_work(self) -> dict:
        return {
            "loss_evaluations": self.loss_evaluations,
            "backward_calls": self.backward_calls,
            "total_backward_passes": self.total_backward_passes,
            "accepted_passes": self.accepted_passes,
            "opt_steps": self.opt_steps,
            "skipped": self.skipped,
            "img_passes": self.img_passes,
            "microbatches": math.ceil(self.train_count / self.micro_bs),
        }

    def counter_error(self) -> str | None:
        """Verify a completed comparison without counting warm-up or scoring."""
        k = self.backward_passes
        inner = self.backward_mode == "inner_steps"
        accepted = self.step * k
        attempted = accepted + self.skipped * (1 if inner else k)
        calls = attempted * math.ceil(self.train_count / self.micro_bs)
        expected = {
            "accepted_passes": accepted,
            "total_backward_passes": attempted,
            "opt_steps": self.step * (k if inner else 1),
            "img_passes": attempted * self.train_count,
            "backward_calls": calls,
            "loss_evaluations": calls // k if self.backward_mode == "repeat_graph" else calls,
        }
        actual = self.measured_work()
        errors = [f"{key} was {actual[key]}, expected {n}" for key, n in expected.items() if actual[key] != n]
        return ", ".join(errors) or None

    def _probe(self):
        # Warm up normal pass, self-correction pass, and chunked inference/VAE; adaptively enable grad_ckpt / shrink on OOM.
        # Each OOM strictly reduces a batch size, enables a fallback or raises.
        while True:
            try:
                self.update(0.0)
                self.step = 17
                self.opt_steps = 17
                self.update(self.end)
                self.opt.zero_grad(set_to_none=True)
                self._sample_rgb(2)
                torch.cuda.synchronize()
                return
            except torch.cuda.OutOfMemoryError:
                if not self.use_grad_ckpt and self.scale in ("medium", "large"):
                    self.use_grad_ckpt = True
                elif self.micro_bs > 1:
                    self.micro_bs = max(1, self.micro_bs // 2)
                elif self.sample_chunk > 1:
                    self.sample_chunk = max(1, self.sample_chunk // 2)
                elif not self.use_grad_ckpt:
                    self.use_grad_ckpt = True
                elif not self.offload_cpu:
                    self.offload_cpu = True
                else:
                    raise
            # Release the failed graph and traceback before rebuilding on a smaller batch.
            self._free_models()
            self._init_model(self._parent_ref)

    @torch.no_grad()
    def _sample_rgb(self, steps: int) -> torch.Tensor:
        ema_net = self.ema
        moved = False
        if self.offload_cpu:
            if self.opt is not None:
                self.opt.zero_grad(set_to_none=True)
            ema_net = ema_net.to(DEVICE)
            moved = True
        try:
            rgb, _pw = _chunked_sample_rgb(
                ema_net, self.fixed_noise, self.h, self.mask, self.vae,
                steps=steps, chunk=self.sample_chunk,
            )
            return rgb
        finally:
            if moved:
                ema_net.to("cpu")
                torch.cuda.empty_cache()

    @torch.no_grad()
    def score(self, steps: int | None = None, *, want_images: bool = False):
        st = int(steps or self.default_steps)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        rgb_full = self._sample_rgb(st)
        ms = (time.monotonic() - t0) * 1000.0 / self.train_count
        h, w = self.target.shape[-2:]
        if rgb_full.shape[-2] != h or rgb_full.shape[-1] != (w + (-w % 8)):
            raise ValueError(f"Unexpected VAE output dimensions: {tuple(rgb_full.shape)}")
        rgb = rgb_full[:, :, :, self.offset : self.offset + w]
        scores = [compute_cqi(img, ref, round_score=False) for img, ref in zip(rgb, self.target, strict=True)]
        sharp = [_sharpness_ratio(img, ref) for img, ref in zip(rgb, self.target, strict=True)]
        if not all(math.isfinite(s) for s in scores):
            raise FloatingPointError("Non-finite pixel CQI")
        rec = dict(
            steps=st,
            cqi=[round(float(s), 4) for s in scores],
            minimum=float(min(scores)),
            mean=float(sum(scores) / len(scores)),
            sharpness_pct=[round(float(x), 2) for x in sharp],
            ms_image=round(ms, 2),
        )
        images = None
        if want_images:
            arr = rgb_full.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            images = [Image.fromarray(a).crop((self.offset, 0, self.offset + w, h)) for a in arr]
        return rec, images


def eval_arena_stop(
    score: float,
    previous_best: float | None,
    stale: int,
    *,
    step: int,
    min_cycles: int,
    timed_out: bool,
    until_plateau: bool,
    patience: int = PATIENCE,
    max_cycles: int = DEFAULT_MAX_CYCLES,
    target_cqi: float = 90.0,
) -> tuple[int, str | None]:
    """Check whether an Arena stage should stop.

    In `until_plateau=True` mode (max-accuracy mode), crossing `target_cqi` (default 90%)
    records the milestone without stopping early — training keeps climbing until `patience`
    consecutive checks fail to improve minimum pixel CQI at two decimal places, or
    `max_cycles` (default 10,000), time cap, or manual stop triggers.
    """
    if not until_plateau and score >= float(target_cqi):
        return 0, "target"
    if previous_best is None or round(score, 2) > round(previous_best, 2):
        stale = 0
    else:
        stale += 1
    if max_cycles and step >= max_cycles:
        return stale, "max_cycles"
    if stale >= patience and step >= min_cycles:
        return stale, "plateau"
    if timed_out:
        return stale, "limit"
    return stale, None


def _run_stage(stage: ArenaStage, spec: dict, work: Path, status, *, trace_name: str = "arena_trace.jsonl"):
    cfg = stage.cfg
    interval = int(cfg["every"])
    cap = float(cfg["limit_s"])
    max_cycles = int(cfg.get("max_cycles", DEFAULT_MAX_CYCLES))
    until_plateau = bool(cfg.get("until_plateau", True))
    target_cqi = float(cfg.get("target_cqi", 90.0))
    tgt_key = f"{target_cqi:g}"
    patience = int(cfg.get("patience", PATIENCE))
    min_cycles = int(cfg.get("min_cycles", 0))
    advance = work / f"advance_{spec['id']}.json"
    start = time.monotonic()
    next_ping = start
    stale = 0
    best = best_state = best_images = None
    best_state_bf16 = False
    milestones: dict[str, dict] = {}
    scoring_s = 0.0
    torch.cuda.reset_peak_memory_stats()

    comparison = "backward_passes" in spec

    def emit(phase, **fields):
        if comparison:
            fields.update(stage.measured_work())
        status(phase, **fields)

    def _manual() -> bool:
        return stop == "manual" or read_json(advance, {}).get("reason") == "manual"

    def _call_score(steps=None, *, want_images: bool = False):
        try:
            return stage.score(want_images=want_images) if steps is None else stage.score(steps, want_images=want_images)
        except TypeError as exc:
            if "want_images" not in str(exc):
                raise
            return stage.score() if steps is None else stage.score(steps)

    stop = None
    with (work / trace_name).open("a", encoding="utf8") as trace:
        while True:
            if stage.step:
                emit("Scoring", **spec, cycles=stage.step, train_s=stage.elapsed, best=best, stale_checks=stale)
            t_sc = time.monotonic()
            sample, _ = _call_score(want_images=False)
            scoring_s += time.monotonic() - t_sc
            bw_p = int(getattr(stage, "backward_passes", 1))
            bw_m = str(getattr(stage, "backward_mode", "baseline"))
            tot_bwd = int(getattr(stage, "total_backward_passes", stage.step))
            opt_st = int(getattr(stage, "opt_steps", stage.step))
            img_p = int(getattr(stage, "img_passes", stage.step * stage.train_count))
            tp = dict(
                cycles=stage.step,
                backward_passes=bw_p,
                backward_mode=bw_m,
                total_backward_passes=tot_bwd,
                opt_steps=opt_st,
                img_passes=img_p,
                train_s=round(stage.elapsed, 4),
                wall_s=round(time.monotonic() - start, 4),
            )
            if comparison:
                tp.update(stage.measured_work())
            score = sample["minimum"]
            stale, stop = eval_arena_stop(
                score,
                best["minimum"] if best is not None else None,
                stale,
                step=stage.step,
                min_cycles=min_cycles,
                timed_out=bool(cap and (time.monotonic() - start) >= cap),
                until_plateau=until_plateau,
                patience=patience,
                max_cycles=max_cycles,
                target_cqi=target_cqi,
            )
            cmd = read_json(advance)
            if cmd and stop is None:
                stop = cmd.get("reason", "manual")
            entry = {**tp, **sample, "stale_checks": stale, "stop": stop}
            trace.write(json.dumps({**spec, **entry}, allow_nan=False) + "\n")
            trace.flush()
            for th in sorted({43.0, 60.0, 68.0, 70.0, 90.0, target_cqi}):
                tk = f"{th:g}"
                if score >= th:
                    milestones.setdefault(tk, entry)
                    milestones.setdefault(f"{tk}_min", entry)
            if sample["mean"] >= target_cqi:
                milestones.setdefault(f"{tgt_key}_mean", entry)
            if sample["mean"] >= 70.0:
                milestones.setdefault("70_mean", entry)
            if best is None or entry["minimum"] > best["minimum"]:
                best = entry
                if best_state is None:
                    use_bf16 = False
                    if stage.offload_cpu:
                        sd_ref = stage.ema.state_dict()
                        fp32_gib = sum(v.numel() * 4 for v in sd_ref.values() if v.is_floating_point()) / 2**30
                        avail_gib = _available_host_ram_gib()
                        if avail_gib is not None and avail_gib < fp32_gib + 4.0:
                            use_bf16 = True
                            emit(
                                "Low RAM fallback",
                                **spec,
                                cycles=stage.step,
                                train_s=stage.elapsed,
                                note=f"Available host RAM ({avail_gib:.1f} GiB) below FP32 snapshot need ({fp32_gib + 4.0:.1f} GiB); storing best_state in bfloat16 and re-scoring on save.",
                            )
                            print(
                                f"[{spec['id']}] Low host RAM ({avail_gib:.1f} GiB available < {fp32_gib + 4.0:.1f} GiB); falling back to bfloat16 best_state.",
                                flush=True,
                            )
                        best_state_bf16 = use_bf16
                        best_state = {
                            k: v.detach().to("cpu", dtype=(torch.bfloat16 if (use_bf16 and v.is_floating_point()) else v.dtype)).clone()
                            for k, v in sd_ref.items()
                        }
                        del sd_ref
                    else:
                        best_state = {k: v.detach().clone() for k, v in stage.ema.state_dict().items()}
                else:
                    for k, v in stage.ema.state_dict().items():
                        src = v.detach().to(dtype=best_state[k].dtype) if best_state[k].dtype != v.dtype else v.detach()
                        best_state[k].copy_(src, non_blocking=False)
            emit("Checked", **spec, cycles=stage.step, train_s=stage.elapsed, last=entry, best=best, stale_checks=stale, stop=stop)
            if stop is not None:
                break
            until = stage.step + interval
            if max_cycles:
                until = min(until, max_cycles)
            torch.cuda.synchronize()
            t0, e0 = time.monotonic(), stage.elapsed

            def pass_progress():
                nonlocal next_ping
                now = time.monotonic()
                if now >= next_ping:
                    emit("Training", **spec, cycles=stage.step, train_s=e0 + (now - t0),
                         last=entry, best=best, stale_checks=stale)
                    next_ping = now + 2.0

            while stage.step < until:
                if advance.is_file() or (max_cycles and stage.step >= max_cycles):
                    break
                if comparison:
                    stage.pass_progress = pass_progress
                try:
                    stage.update(stage.elapsed)
                finally:
                    if comparison:
                        stage.pass_progress = None
                now = time.monotonic()
                stage.elapsed = e0 + (now - t0)
                if now >= next_ping:
                    torch.cuda.synchronize()
                    now = time.monotonic()
                    stage.elapsed = e0 + (now - t0)
                    emit("Training", **spec, cycles=stage.step, train_s=stage.elapsed, last=entry, best=best, stale_checks=stale)
                    next_ping = now + 2.0
                if cap and (now - start) >= cap:
                    break
            torch.cuda.synchronize()
            stage.elapsed = e0 + (time.monotonic() - t0)
            loss_t = getattr(stage, "last_loss_t", getattr(stage, "last_loss", None))
            if loss_t is not None and not math.isfinite(float(loss_t.item())):
                raise FloatingPointError(f"Non-finite training loss in {stage.arch_id}")
            cmd = read_json(advance)
            if cmd:
                stop = cmd.get("reason", "manual")
                break

    # Restore best weights, render final images once, run step sweep (4, 8, 16), and alt-seed check.
    emit("Saving", **spec, cycles=stage.step, train_s=stage.elapsed, best=best, stop=stop, saving=True)
    manual = _manual()
    if best_state is not None:
        ema_dev = next(stage.ema.parameters()).device
        ema_sd = stage.ema.state_dict()
        stage.ema.load_state_dict({k: v.to(device=ema_dev, dtype=ema_sd[k].dtype) for k, v in best_state.items()})
        del ema_sd
    rescored, best_images = _call_score(want_images=True)
    if best_state_bf16 and best is not None:
        # Match best / sweep[0] strictly to the rounded bfloat16 weights actually saved & returned.
        best = {**best, **{k: rescored[k] for k in ("steps", "cqi", "minimum", "mean", "sharpness_pct", "ms_image")}}
        # Keep milestones consistent when BF16 rounding lowers a previously recorded milestone entry.
        for mk, mv in list(milestones.items()):
            if mv.get("cycles") == best.get("cycles"):
                milestones[mk] = best
    sweep = [{k: best[k] for k in ("steps", "cqi", "minimum", "mean", "sharpness_pct", "ms_image")}]
    if not manual and best_state is not None:
        for st in (4, 8, 16):
            if _manual():
                manual = True
                break
            if st == stage.default_steps:
                continue
            emit(f"Sweeping {st} steps", **spec, cycles=stage.step, train_s=stage.elapsed, best=best, stop=stop, saving=True)
            rec, _ = _call_score(st, want_images=False)
            sweep.append(rec)
    sweep.sort(key=lambda r: r["steps"])

    alt = None
    if not manual:
        emit("Alternate seed check", **spec, cycles=stage.step, train_s=stage.elapsed, best=best, stop=stop, saving=True)
        og = torch.Generator(device=DEVICE).manual_seed(stage.seed + 1702)
        alt_noise = torch.randn(stage.fixed_noise[:1].shape, device=DEVICE, generator=og)
        saved_noise = stage.fixed_noise
        stage.fixed_noise = alt_noise.expand_as(stage.fixed_noise).contiguous()
        alt, _ = _call_score(want_images=False)
        stage.fixed_noise = saved_noise
        alt["seed"] = stage.seed + 1702

    for i, im in enumerate(best_images or [], 1):
        im.save(work / f"arena_{spec['id']}_{i}.png")

    meta = ARCH_META[stage.arch_id]
    bw_p = int(getattr(stage, "backward_passes", 1))
    bw_m = str(getattr(stage, "backward_mode", "baseline"))
    tot_bwd = int(getattr(stage, "total_backward_passes", stage.step))
    opt_st = int(getattr(stage, "opt_steps", stage.step))
    img_p = int(getattr(stage, "img_passes", stage.step * stage.train_count))
    row = {
        **spec,
        "code": spec.get("code") or meta["code"],
        "label": spec.get("label") or meta["label"],
        "scale": stage.scale,
        **stage.size_info,
        "initial_hash": getattr(stage, "initial_hash", None),
        "grad_checkpointing": stage.use_grad_ckpt,
        "cpu_offload": stage.offload_cpu,
        "best_state_dtype": "bfloat16" if best_state_bf16 else "float32",
        "micro_bs": stage.micro_bs,
        "backward_passes": bw_p,
        "backward_mode": bw_m,
        "total_backward_passes": tot_bwd,
        "opt_steps": opt_st,
        "img_passes": img_p,
        "parent_loaded": stage.parent_loaded,
        "until_plateau": until_plateau,
        "target_cqi": target_cqi,
        "cycles": stage.step,
        "train_s": round(stage.elapsed, 3),
        "wall_s": round(time.monotonic() - start, 3),
        "stage_s": round(time.monotonic() - start, 3),
        "scoring_s": round(scoring_s, 3),
        "mean_cycle_ms": round(1000.0 * stage.elapsed / stage.step, 3) if stage.step else None,
        "mean_pass_ms": round(1000.0 * stage.elapsed / tot_bwd, 3) if tot_bwd else None,
        "mean_opt_step_ms": round(1000.0 * stage.elapsed / opt_st, 3) if opt_st else None,
        "cycles_per_s": round(stage.step / max(1e-6, stage.elapsed), 2) if stage.step else 0.0,
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "skipped": stage.skipped,
        "stop": stop,
        "stale_checks": stale,
        "manual_end": manual,
        "best": best,
        "milestones": milestones,
        "sweep": sweep,
        "alternate_seed": alt,
    }
    if comparison:
        row.update(stage.measured_work())
        error = stage.counter_error()
        if error:
            row["counter_error"] = error
    write_json(work / f"row_{spec['id']}.json", row)
    if cfg.get("continue", True) and best_state is not None:
        return {k: v.detach().cpu() for k, v in best_state.items()}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work")
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--prep-only", action="store_true")
    parser.add_argument("--cache-file", default="")
    parser.add_argument("--task-file", default="")
    args = parser.parse_args()

    work = Path(args.work)
    slot = int(args.slot)
    cfg = read_json(work / "arena.json")
    if cfg.get("protocol") != ARENA_PROTOCOL:
        raise RuntimeError("Arena server/worker protocol mismatch. Restart updated lab.")
    pin_worker_thread()
    torch.set_num_threads(max(1, min(4, int(os.getenv("OMP_NUM_THREADS", "2")))))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Arena worker expects exactly one visible CUDA GPU.")
    torch.cuda.set_device(0)
    _configure_cuda_backends()
    torch.manual_seed(int(cfg["seed"]))

    status_path = work / f"status_{slot}.json"
    trace_name = f"arena_trace_{slot}.jsonl"

    def status(phase, **fields):
        if os.name == "posix" and os.getppid() != cfg["supervisor_pid"]:
            raise SystemExit(0)
        if cfg.get("session_stop") is not None and time.monotonic() >= cfg["session_stop"]:
            publish_status(status_path, {**fields, "protocol": ARENA_PROTOCOL, "slot": slot, "phase": "SessionReserve"})
            raise SystemExit(0)
        publish_status(status_path, {**fields, "protocol": ARENA_PROTOCOL, "slot": slot, "phase": phase})

    cache_file = Path(args.cache_file) if args.cache_file else None
    if args.prep_only:
        cache = _prepare_shared(cfg, work, status)
        if cache_file is not None:
            _save_shared_cache(cache, cache_file)
        del cache
        gc.collect()
        torch.cuda.empty_cache()
        status("Prepared")
        return

    cache = shared_inputs(cfg, work, slot, cache_file, status,
                          _prepare_shared, _save_shared_cache, _load_shared_cache,
                          lambda: load_model(RealVAE, cfg, "vae", DEVICE), _fit_code)
    for assigned in take_groups(work, args.task_file, cfg["cases"], slot):
        # Track remaining cases per arch_id so we free CPU parent_state RAM immediately after final stage.
        remaining: dict[str, int] = {}
        for sp in assigned:
            remaining[sp["arch_id"]] = remaining.get(sp["arch_id"], 0) + 1

        parents: dict[str, dict] = {}
        for spec in assigned:
            spec = dict(spec, gpu_slot=slot)
            aid = spec["arch_id"]
            remaining[aid] = remaining.get(aid, 1) - 1
            parent = parents.pop(aid, None) if cfg.get("continue", True) else None
            stage = res = None
            status("Initializing model", **spec)
            try:
                stage = ArenaStage(cfg, cache, spec, parent)
                parent = None
                res = _run_stage(stage, spec, work, status, trace_name=trace_name)
                if res is not None and remaining.get(aid, 0) > 0:
                    parents[aid] = res
                else:
                    res = None
                stage = None
            except torch.cuda.OutOfMemoryError as exc:
                meta = ARCH_META[aid]
                row = {
                    **spec,
                    "code": spec.get("code") or meta["code"],
                    "label": spec.get("label") or meta["label"],
                    "scale": cfg["scale"],
                    "backward_passes": int(spec.get("backward_passes") or 1),
                    "backward_mode": str(spec.get("backward_mode") or "baseline"),
                    "status": "WARN",
                    "error": f"OOM on Tesla T4: {exc}",
                    "cycles": 0,
                    "total_backward_passes": 0,
                    "opt_steps": 0,
                    "img_passes": 0,
                    "train_s": 0.0,
                    "wall_s": 0.0,
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    "stop": "oom",
                    "best": {"minimum": 0.0, "mean": 0.0, "cqi": [0.0] * spec["count"], "cycles": 0},
                    "sweep": [],
                    "alternate_seed": None,
                    "milestones": {},
                }
                if stage is not None and "backward_passes" in spec:
                    row.update(stage.measured_work(), cycles=stage.step, train_s=round(stage.elapsed, 3))
                write_json(work / f"row_{spec['id']}.json", row)
                stage = parent = res = None
                gc.collect()
            stage = parent = res = None
            if cfg.get("scale") == "max_5gb":
                gc.collect()
            torch.cuda.empty_cache()
    status("Complete")


if __name__ == "__main__":
    main()
