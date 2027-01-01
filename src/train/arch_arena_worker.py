"""Isolated single-GPU worker for the 360p Neural Network Architecture Arena (NN1-NN4).

Shares identical prepared 640x360 photos, full T5 prompts, and SD-VAE latents across every
selected architecture. Evaluates memorization (1x360p) and multi-image recall (2x360p, optional
4x360p) using Fixed SC-HFR + AM2-PC (default 8 steps, plus 4/8/16 sweep + alternate seed).
"""
from __future__ import annotations

import copy
import gc
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import pin_worker_thread, read_json, write_json
from src.data.coordinator import read_raw_bytes
from src.data.labels import clean_external_caption, read_sidecar_caption
from src.data.worker import RealCaptioner, RealTextEncoder, RealVAE, normalize_caption, to_rgb_white
from src.metrics import compute_cqi
from src.model.architectures import (
    ARCH_META,
    TARGET_360P_SIZE,
    build_architecture,
    model_size_report,
)
from src.model.flow import SCHFRCalibration, flow_losses
from src.model.sample import decode_latents, sample_latents
from src.train.fidelity_worker import _fit_code
from src.train.optim import CPUAdamW, EMAUpdater
from src.train.schedule import lr_at_step

DEVICE = torch.device("cuda:0")
ARENA_PROTOCOL = 1
PATIENCE = 5
DEFAULT_MAX_CYCLES = 10_000


def _read_photo(row, source, data, *, size: tuple[int, int]):
    path, member, expected = row
    limit = data["max_file_mb"] * 2**20
    caption = None
    if source is not None:
        ds, column = source
        example = ds[member]
        val = example[data["hf_column"]] or {}
        raw = val.get("bytes")
        if raw is None and val.get("path"):
            raw, _ = read_raw_bytes(val["path"], -1, limit)
        if column:
            caption = clean_external_caption(example.get(column))
    else:
        raw, _ = read_raw_bytes(path, member, limit)
        if member < 0 and raw:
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
    chosen = {}
    for candidate in plan["rows"]:
        item = _read_photo(candidate, source, cfg["data"], size=size)
        if item and item[2] not in chosen:
            if len(chosen) < max_photos:
                chosen[item[2]] = item
            elif not item[3]:
                drop_k = next((k for k, old in chosen.items() if old[3]), None)
                if drop_k is not None:
                    del chosen[drop_k]
                    chosen[item[2]] = item
        if len(chosen) >= max_photos and sum(not r[3] for r in chosen.values()) >= max_photos:
            break
    if len(chosen) < max_photos:
        raise ValueError(f"Need at least {max_photos} distinct usable images in the selected dataset.")
    picked = sorted(chosen.values(), key=lambda r: r[3])[:max_photos]
    photos, captions, hashes, upscaled, sizes = map(list, zip(*picked))

    # Save exact 360p reference crops locally in work dir strictly for the side-by-side contact sheet.
    for i, im in enumerate(photos, 1):
        im.save(work / f"arena_target_{i}.png")

    missing = [i for i, txt in enumerate(captions) if not txt]
    if missing:
        status(f"Captioning {len(missing)} selected photo(s)")
        captioner = RealCaptioner(cfg, DEVICE)
        for i, txt in zip(missing, captioner.caption_batch([photos[i] for i in missing]), strict=True):
            captions[i] = txt
        del captioner
        torch.cuda.empty_cache()
    prompts = [normalize_caption(t) for t in captions]
    if any(not t.strip() for t in prompts):
        raise ValueError("Selected photos need usable captions.")

    status("Encoding prompts once for all architectures")
    encoder = RealTextEncoder(cfg, DEVICE)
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
    if not torch.isfinite(h).all():
        raise FloatingPointError("Non-finite text features")
    del encoder
    torch.cuda.empty_cache()

    status("Encoding 640x360 latents & measuring SD-VAE ceiling")
    vae = RealVAE(cfg, DEVICE)
    scale = float(vae.config.scaling_factor)
    rgb = np.stack([np.asarray(im) for im in photos])
    target = torch.from_numpy(rgb).to(DEVICE).permute(0, 3, 1, 2)
    width, height = size
    extra = -width % 8
    padded = np.pad(rgb, ((0, 0), (0, 0), (extra // 2, extra - extra // 2), (0, 0)), mode="edge")
    mean, logvar = vae.encode(torch.from_numpy(padded))
    if not torch.isfinite(mean).all() or not torch.isfinite(logvar).all():
        raise FloatingPointError("Non-finite SD-VAE encodings")
    latents = mean.to(DEVICE)
    recon_t = vae.decode(latents)
    recon = ((recon_t.clamp(-1, 1) + 1) * 127.5).round().byte()[:, :, :, extra // 2 : extra // 2 + width]
    vae_cqi = [compute_cqi(r, t, round_score=False) for r, t in zip(recon, target, strict=True)]
    del recon_t, recon
    fitted_cqi, oom_photos = vae_cqi.copy(), []
    for i, base_s in enumerate(vae_cqi):
        status(f"Refining 360p latent for photo {i+1}/{max_photos}")
        try:
            code, sc = _fit_code(vae, latents[i : i + 1], target[i : i + 1], extra // 2, base_s, int(cfg.get("fit_steps", 12)))
            if sc > base_s:
                latents[i : i + 1].copy_(code)
                fitted_cqi[i] = sc
        except torch.cuda.OutOfMemoryError:
            oom_photos.append(i + 1)
            torch.cuda.empty_cache()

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
    return dict(vae=vae, h=h, mask=mask, latents=latents * scale, target=target, offset=extra // 2, info=info)


def _chunked_sample(ema_net, fixed_noise, h, mask, vae, *, steps: int, chunk: int):
    n = fixed_noise.shape[0]
    imgs = []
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
        imgs.extend(decode_latents(vae, z))
    return imgs


class ArenaStage:
    """Runs one (architecture, photo_count) stage at 640x360 with fair matched settings."""

    def __init__(self, cfg: dict, cache: dict, spec: dict, parent_state: dict | None):
        self.cfg = cfg
        self.spec = spec
        self.arch_id = spec["arch_id"]
        self.scale = cfg["scale"]
        self.seed = int(cfg["seed"])
        self.train_count = int(spec["count"])
        self.default_steps = int(cfg["eval_steps"])
        self.end = float(cfg["schedule_seconds"])
        self.backward_passes = max(1, int(spec.get("backward_passes") or cfg.get("backward_passes") or 1))
        self.backward_mode = str(spec.get("backward_mode") or cfg.get("backward_mode") or "accum_fresh_noise")
        if self.backward_passes == 1:
            self.backward_mode = "baseline"
        self.use_grad_ckpt = bool(self.scale in ("large", "max_5gb"))
        self.offload_cpu = bool(self.scale == "max_5gb")
        # Limit per-microbatch size at larger image counts/tiers so n=10 never OOMs on a 14.56 GiB T4.
        default_mb = self.train_count if self.scale == "screen" else (4 if self.scale == "medium" else (2 if self.scale == "large" else 1))
        self.micro_bs = max(1, min(self.train_count, int(cfg.get("micro_bs") or default_mb)))
        self.sample_chunk = max(1, min(self.train_count, 2 if self.offload_cpu else (4 if self.scale in ("medium", "large") else 5)))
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
        self._init_model(parent_state)
        self._probe()
        self._init_model(parent_state)
        self.parent_loaded = parent_state is not None
        self.size_info = model_size_report(self.net)
        torch.cuda.synchronize()

    def _init_model(self, parent_state: dict | None):
        torch.manual_seed(self.seed)
        self.net = build_architecture(
            self.arch_id, self.scale, text_dim=self.text_dim, latent=self.lat_h
        ).to(DEVICE).train()
        self.net.grad_checkpointing = self.use_grad_ckpt
        if parent_state is not None:
            self.net.load_state_dict(parent_state)
        if self.offload_cpu:
            self.opt = CPUAdamW(self.net.parameters(), lr=1e-4, weight_decay=0.01)
        else:
            self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
        self.ema = copy.deepcopy(self.net).to("cpu" if self.offload_cpu else DEVICE).eval().requires_grad_(False)
        self.ema_updater = EMAUpdater(self.net, self.ema, optimizer=self.opt)
        self.grad_scale = 1024.0
        self.scaler = torch.amp.GradScaler("cuda", init_scale=self.grad_scale)
        self.cal = SCHFRCalibration(DEVICE)
        self.step = 0
        self.opt_steps = 0
        self.total_backward_passes = 0
        self.img_passes = 0
        self.skipped = 0
        self.elapsed = 0.0
        self.rng = torch.Generator(device=DEVICE)
        self.last_loss = None
        self.lr = 0.0

    def _batch(self, *, pass_idx: int = 0, rng_step: int | None = None, force_noise: bool = False):
        n = self.train_count
        z = self.latents
        st = self.step if rng_step is None else int(rng_step)
        if pass_idx == 0 and self.backward_passes == 1:
            self.rng.manual_seed(self.seed + 1_000_003 + st)
        else:
            self.rng.manual_seed(self.seed + 1_000_003 + st * 31 + int(pass_idx))
        if n > 1 and pass_idx == 0 and st % int(self.cfg["paired_every"]) == 0:
            noise = torch.randn(z[:1].shape, device=z.device, generator=self.rng).expand_as(z)
            draws = dict(t=z.new_full((n,), 0.999), noise=noise)
        else:
            t = self.cal.sample_timesteps(n, generator=self.rng) if st >= 19 else None
            draws = dict(t=t, use_iw=t is not None)
            if force_noise:
                if draws["t"] is None:
                    draws["t"] = torch.rand(n, device=z.device, generator=self.rng).clamp(1e-3, 0.999)
                draws["noise"] = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=self.rng)
        return z, self.h[:n], self.mask[:n], draws

    def _single_backward(self, z_all, h_all, m_all, draws_all, *, scale_div: float, progress: float, alpha: float, do_sc: bool) -> float:
        n = z_all.shape[0]
        mb = max(1, min(n, self.micro_bs))
        total_val = 0.0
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
                loss, _ = flow_losses(
                    self.net, z_all[i:j], h_all[i:j], m_all[i:j], rng=self.rng,
                    loss_type="sc_hfr_latent",
                    schfr_cal=self.cal, progress=progress, curriculum_alpha=alpha,
                    self_correct=(do_sc and i == 0),
                    defer_reduce=True, **c_draws,
                )
            scaled = loss * w
            self.scaler.scale(scaled).backward()
            total_val += float(scaled.detach())
        return total_val

    def _finish_opt_step(self, alpha: float) -> bool:
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        old_scale = self.grad_scale
        self.scaler.step(self.opt)
        self.scaler.update()
        self.grad_scale = self.scaler.get_scale()
        if self.grad_scale < old_scale:
            self.cal.discard_pending()
            self.skipped += 1
            if self.skipped > 25:
                raise FloatingPointError(f"Too many skipped FP16 updates ({self.arch_id})")
            return False
        self.opt_steps += 1
        self.cal.commit(curriculum_alpha=alpha)
        self.ema_updater(min(0.999, (1 + self.opt_steps) / (10 + self.opt_steps)))
        return True

    def update(self, elapsed: float):
        progress = min(1.0, elapsed / max(1.0, self.end))
        alpha = min(1.0, progress / 0.18)
        k_passes = self.backward_passes
        mode = self.backward_mode
        if k_passes > 1 and mode == "inner_steps":
            total_loss_val = 0.0
            accepted = 0
            for _k in range(k_passes):
                step_idx = self.opt_steps
                self.lr = lr_at_step(self.cfg["schedule"], step_idx + 1, progress=progress)
                self.opt.param_groups[0]["lr"] = self.lr
                z_all, h_all, m_all, draws_all = self._batch(pass_idx=0, rng_step=step_idx)
                do_sc = bool(step_idx >= 14 and (step_idx + 1) % 6 == 0)
                self.opt.zero_grad(set_to_none=True)
                total_loss_val += self._single_backward(
                    z_all, h_all, m_all, draws_all, scale_div=1.0, progress=progress, alpha=alpha, do_sc=do_sc
                )
                self.total_backward_passes += 1
                self.img_passes += int(z_all.shape[0])
                if self._finish_opt_step(alpha):
                    accepted += 1
            if accepted:
                self.step += 1
                self.last_loss = torch.tensor(total_loss_val / float(k_passes))
            return

        self.lr = lr_at_step(self.cfg["schedule"], self.step + 1, progress=progress)
        self.opt.param_groups[0]["lr"] = self.lr
        do_sc = bool(self.step >= 14 and (self.step + 1) % 6 == 0)
        self.opt.zero_grad(set_to_none=True)
        total_loss_val = 0.0
        if k_passes > 1 and mode == "repeat_same_noise":
            z_all, h_all, m_all, draws_all = self._batch(pass_idx=0, force_noise=True)
            for k in range(k_passes):
                total_loss_val += self._single_backward(
                    z_all, h_all, m_all, draws_all, scale_div=float(k_passes),
                    progress=progress, alpha=alpha, do_sc=(do_sc and k == 0),
                )
                self.total_backward_passes += 1
                self.img_passes += int(z_all.shape[0])
        else:
            for k in range(k_passes):
                z_all, h_all, m_all, draws_all = self._batch(pass_idx=k)
                total_loss_val += self._single_backward(
                    z_all, h_all, m_all, draws_all, scale_div=float(k_passes),
                    progress=progress, alpha=alpha, do_sc=(do_sc and k == 0),
                )
                self.total_backward_passes += 1
                self.img_passes += int(z_all.shape[0])
        if not self._finish_opt_step(alpha):
            return
        self.step += 1
        self.last_loss = torch.tensor(total_loss_val)

    def _probe(self):
        # Warm up normal pass, self-correction pass, and chunked inference/VAE; shrink micro-batch on OOM.
        for _attempt in range(6):
            try:
                self.update(0.0)
                self.step = 17
                self.update(self.end)
                self.opt.zero_grad(set_to_none=True)
                self._sample(2)
                torch.cuda.synchronize()
                return
            except torch.cuda.OutOfMemoryError:
                if self.micro_bs > 1:
                    self.micro_bs = max(1, self.micro_bs // 2)
                elif self.sample_chunk > 1:
                    self.sample_chunk = max(1, self.sample_chunk // 2)
                elif not self.use_grad_ckpt:
                    self.use_grad_ckpt = True
                elif not self.offload_cpu:
                    self.offload_cpu = True
                else:
                    raise
                # Free old model/grads/optimizer BEFORE re-instantiating so VRAM does not double during OOM fallback.
                self.net = self.ema = self.opt = self.scaler = self.ema_updater = None
                gc.collect()
                torch.cuda.empty_cache()
                self._init_model(self._parent_ref)
        raise RuntimeError(f"Unable to fit {self.arch_id} ({self.scale}) with n={self.train_count} on T4.")

    @torch.no_grad()
    def _sample(self, steps: int):
        ema_net = self.ema
        moved = False
        if self.offload_cpu:
            ema_net = ema_net.to(DEVICE)
            moved = True
        try:
            return _chunked_sample(
                ema_net, self.fixed_noise, self.h, self.mask, self.vae,
                steps=steps, chunk=self.sample_chunk,
            )
        finally:
            if moved:
                ema_net.to("cpu")
                torch.cuda.empty_cache()

    @torch.no_grad()
    def score(self, steps: int | None = None):
        st = int(steps or self.default_steps)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        images = self._sample(st)
        ms = (time.monotonic() - t0) * 1000.0 / self.train_count
        h, w = self.target.shape[-2:]
        images = [im.crop((self.offset, 0, self.offset + w, h)) for im in images]
        rgb = torch.from_numpy(np.stack([np.asarray(im) for im in images])).to(DEVICE).permute(0, 3, 1, 2)
        scores = [compute_cqi(img, ref, round_score=False) for img, ref in zip(rgb, self.target, strict=True)]
        sharp = [_sharpness_ratio(img, ref) for img, ref in zip(rgb, self.target, strict=True)]
        if not all(math.isfinite(s) for s in scores):
            raise FloatingPointError("Non-finite pixel CQI")
        rec = dict(
            steps=st,
            cqi=[round(float(s), 4) for s in scores],
            minimum=round(float(min(scores)), 4),
            mean=round(float(sum(scores) / len(scores)), 4),
            sharpness_pct=[round(float(x), 2) for x in sharp],
            ms_image=round(ms, 2),
        )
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


def _run_stage(stage: ArenaStage, spec: dict, work: Path, status):
    cfg = stage.cfg
    interval = int(cfg["every"])
    cap = float(cfg["limit_s"])
    max_cycles = int(cfg.get("max_cycles", DEFAULT_MAX_CYCLES))
    until_plateau = bool(cfg.get("until_plateau", True))
    target_cqi = float(cfg.get("target_cqi", 90.0))
    patience = int(cfg.get("patience", PATIENCE))
    min_cycles = int(cfg.get("min_cycles", 0))
    advance = work / f"advance_{spec['id']}.json"
    start = time.monotonic()
    next_ping = start
    stale = 0
    best = best_state = best_images = None
    milestones: dict[str, dict] = {}
    scoring_s = 0.0
    torch.cuda.reset_peak_memory_stats()

    with (work / "arena_trace.jsonl").open("a", encoding="utf8") as trace:
        while True:
            if stage.step:
                status("Scoring", **spec, cycles=stage.step, train_s=stage.elapsed, best=best, stale_checks=stale)
            t_sc = time.monotonic()
            sample, images = stage.score()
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
            for th in (43, 60, 68, 70, 90):
                if score >= th:
                    milestones.setdefault(str(th), entry)
                    if th in (60, 68, 70):
                        milestones.setdefault(f"{th}_min", entry)
            if sample["mean"] >= target_cqi:
                milestones.setdefault(f"{target_cqi:g}_mean", entry)
            if sample["mean"] >= 70.0:
                milestones.setdefault("70_mean", entry)
            if best is None or entry["minimum"] > best["minimum"]:
                best, best_images = entry, images
                if best_state is None:
                    best_state = {k: v.detach().cpu().clone() for k, v in stage.ema.state_dict().items()}
                else:
                    for k, v in stage.ema.state_dict().items():
                        best_state[k].copy_(v.detach().cpu())
            status("Checked", **spec, cycles=stage.step, train_s=stage.elapsed, last=entry, best=best, stale_checks=stale, stop=stop)
            if stop is not None:
                break
            prev_step = stage.step
            until = stage.step + interval
            if max_cycles:
                until = min(until, max_cycles)
            torch.cuda.synchronize()
            t0, e0 = time.monotonic(), stage.elapsed
            while stage.step < until:
                if advance.is_file() or (max_cycles and stage.step >= max_cycles):
                    break
                stage.update(stage.elapsed)
                torch.cuda.synchronize()
                now = time.monotonic()
                stage.elapsed = e0 + (now - t0)
                if now >= next_ping:
                    status("Training", **spec, cycles=stage.step, train_s=stage.elapsed, last=entry, best=best, stale_checks=stale)
                    next_ping = now + 2.0
                if cap and (now - start) >= cap:
                    break
            if stage.last_loss is not None and not math.isfinite(float(stage.last_loss)):
                raise FloatingPointError(f"Non-finite training loss in {stage.arch_id}")
            cmd = read_json(advance)
            if cmd:
                stop = cmd.get("reason", "manual")
                break

    # Step sweep (4, 8, 16) at best checkpoint + held-out alternate seed check
    manual = stop == "manual" or read_json(advance, {}).get("reason") == "manual"
    sweep = [{k: best[k] for k in ("steps", "cqi", "minimum", "mean", "sharpness_pct", "ms_image")}]
    if not manual and best_state is not None:
        stage.ema.load_state_dict({k: v.to(next(stage.ema.parameters()).device) for k, v in best_state.items()})
        for st in (4, 8, 16):
            if st == stage.default_steps:
                continue
            status(f"Sweeping {st} steps", **spec, cycles=stage.step, train_s=stage.elapsed, best=best, stop=stop)
            rec, _ = stage.score(st)
            sweep.append(rec)
    sweep.sort(key=lambda r: r["steps"])

    alt = None
    if not manual:
        status("Alternate seed check", **spec, cycles=stage.step, train_s=stage.elapsed, best=best, stop=stop)
        og = torch.Generator(device=DEVICE).manual_seed(stage.seed + 1702)
        alt_noise = torch.randn(stage.fixed_noise[:1].shape, device=DEVICE, generator=og)
        stage.fixed_noise = alt_noise.expand_as(stage.fixed_noise).contiguous()
        alt, _ = stage.score()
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
        "grad_checkpointing": stage.use_grad_ckpt,
        "cpu_offload": stage.offload_cpu,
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
    write_json(work / f"row_{spec['id']}.json", row)
    if cfg.get("continue", True) and best_state is not None:
        return best_state
    return None


def main():
    work = Path(sys.argv[1])
    cfg = read_json(work / "arena.json")
    if cfg.get("protocol") != ARENA_PROTOCOL:
        raise RuntimeError("Arena server/worker protocol mismatch. Restart updated lab.")
    pin_worker_thread()
    torch.set_num_threads(max(1, min(4, int(os.getenv("OMP_NUM_THREADS", "1")))))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Arena worker expects exactly one visible CUDA GPU.")
    torch.cuda.set_device(0)
    torch.manual_seed(int(cfg["seed"]))

    def status(phase, **fields):
        if os.name == "posix" and os.getppid() != cfg["supervisor_pid"]:
            raise SystemExit("Arena supervisor exited.")
        if cfg.get("session_stop") is not None and time.monotonic() >= cfg["session_stop"]:
            raise SystemExit("Session reserve reached.")
        write_json(work / "status_0.json", {**fields, "protocol": ARENA_PROTOCOL, "phase": phase})

    cache = _prepare_shared(cfg, work, status)
    parents: dict[str, dict] = {}
    for spec in cfg["cases"]:
        aid = spec["arch_id"]
        parent = parents.get(aid) if cfg.get("continue", True) else None
        status("Initializing model", **spec)
        try:
            stage = ArenaStage(cfg, cache, spec, parent)
            res = _run_stage(stage, spec, work, status)
            if res is not None:
                parents[aid] = res
            del stage
        except torch.cuda.OutOfMemoryError as exc:
            meta = ARCH_META[aid]
            row = {
                **spec,
                "code": meta["code"],
                "label": meta["label"],
                "scale": cfg["scale"],
                "status": "WARN",
                "error": f"OOM on Tesla T4: {exc}",
                "cycles": 0,
                "train_s": 0.0,
                "wall_s": 0.0,
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "stop": "oom",
                "best": {"minimum": 0.0, "mean": 0.0, "cqi": [0.0] * spec["count"], "cycles": 0},
                "sweep": [],
                "alternate_seed": None,
                "milestones": {},
            }
            write_json(work / f"row_{spec['id']}.json", row)
        gc.collect()
        torch.cuda.empty_cache()
    status("Complete")


if __name__ == "__main__":
    main()
