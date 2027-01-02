"""Run the single-GPU memorization experiment in an isolated process."""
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
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.train.diagnostic_pool import choose_photos, load_model, publish_status, refine_photos, shared_inputs, take_groups
from src.config import pin_worker_thread, read_json, write_json
from src.data.coordinator import read_raw_bytes
from src.data.labels import clean_external_caption, read_sidecar_caption
from src.data.worker import RealCaptioner, RealTextEncoder, RealVAE, medium_caption, normalize_caption, to_rgb_white
from src.metrics import compute_cqi
from src.model.dit import build_dit
from src.model.flow import SCHFRCalibration, flow_losses
from src.model.sample import sample_latents
from src.train.fidelity_trial import FIDELITY_TRAINING, MAX_CYCLES, check_progress
from src.train.optim import EMAUpdater
from src.train.schedule import lr_at_step
from src.train.system_test import FIDELITY_PROTOCOL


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


def _read_image(row, source, data, *, size):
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
        raise ValueError("Dataset changed after scanning. Refresh it before the fidelity test.")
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


def _fit_code(vae, mean, target, offset, baseline, steps):
    """Fit one training latent through the frozen decoder, keeping the raw mean as fallback."""
    reference = target.float().div(127.5).sub(1)
    code = mean.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([code], lr=.05)
    best, score = mean, baseline
    for step in range(1, steps+1):
        optimizer.zero_grad(set_to_none=True)
        # RealVAE.decode uses inference mode. Only the latent needs a gradient here.
        decoded = vae.vae.decode(code).sample[..., offset:offset+target.shape[-1]]
        delta = decoded - reference
        edges = delta.diff(dim=-1).abs().mean() + delta.diff(dim=-2).abs().mean()
        loss = delta.abs().mean() + .25 * edges + .001 * (code-mean).square().mean()
        if not torch.isfinite(loss):
            break
        loss.backward()
        optimizer.step()
        del decoded, delta, edges, loss
        if step % 4 == 0 or step == steps:
            out = vae.decode(code.detach())[0, :, :, offset:offset+target.shape[-1]]
            if not torch.isfinite(out).all():
                break
            rgb = ((out.clamp(-1,1)+1)*127.5).round().byte()
            candidate = compute_cqi(rgb, target[0], round_score=False)
            if candidate > score:
                best, score = code.detach().clone(), candidate
    return best, score


def _chunked_vae_encode(vae, padded_np, *, batch_size: int = 4):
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


def _chunked_vae_decode_cpu(vae, latents, *, batch_size: int = 2):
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


def _prepare(cfg, work, status):
    started = time.monotonic()
    plan = read_json(work / "candidates.json")
    source = None
    if plan.get("hf"):
        from src.data.catalog import hf_dataset
        ds, _, column = hf_dataset(plan["hf"], cfg["data"])
        source = ds, column
    master = tuple(cfg["sizes"]["480"])
    fresh_florence = str(cfg.get("caption", {}).get("mode", "florence")).lower() == "florence"
    caption_data = {**cfg["data"], "_skip_external_captions": fresh_florence}
    status("Picking two distinct source photos")
    picked = choose_photos(plan, source, caption_data, master, 2, _read_image)
    photos, captions, hashes, _, sizes = map(list, zip(*picked))
    missing = [i for i, text in enumerate(captions) if not text]
    if missing:
        status("Captioning the selected photos")
        captioner = load_model(RealCaptioner, cfg, "caption", DEVICE)
        num_beams = int(cfg.get("caption", {}).get("num_beams", 3))
        for i, text in zip(missing, captioner.caption_batch([photos[i] for i in missing], num_beams=num_beams), strict=True):
            captions[i] = text
        del captioner
        torch.cuda.empty_cache()
    prompts = [medium_caption(t) if fresh_florence else normalize_caption(t) for t in captions]
    if any(not t.strip() for t in prompts):
        raise ValueError("The source photos need usable captions.")
    # Shortened captions and empty prompts can assign two different photos to the same text.
    status("Encoding captions once for every stage")
    encoder = load_model(RealTextEncoder, cfg, "text", DEVICE)
    h, mask = encoder.encode_padded(prompts + [""])
    tagged = prompts[0].casefold() == prompts[1].casefold() or torch.equal(h[0], h[1])
    if tagged:
        prompts = [f"Photo {i+1}. {text}" for i, text in enumerate(prompts)]
        h, mask = encoder.encode_padded(prompts + [""])
        if torch.equal(h[0], h[1]):
            raise ValueError("Both photo prompts encode identically. Try distinct captions or a new seed.")
    if not torch.isfinite(h).all():
        raise FloatingPointError("Invalid text features")
    del encoder
    torch.cuda.empty_cache()
    vae = load_model(RealVAE, cfg, "vae", DEVICE)
    scale = float(vae.config.scaling_factor)
    data, info = {}, dict(source_sizes=sizes, train_hashes=hashes, tagged=tagged,
                          prompts=prompts, resolutions={})
    for key, (width, height) in cfg["sizes"].items():
        status(f"Measuring the VAE round trip at {height}p")
        images = [im if im.size == (width,height) else im.resize((width,height), Image.Resampling.LANCZOS)
                  for im in photos]
        rgb = np.stack([np.asarray(im) for im in images])
        if np.array_equal(rgb[0], rgb[1]):
            raise ValueError("The two selected photos become identical at this resolution. Choose a different seed.")
        target = torch.from_numpy(rgb).to(DEVICE).permute(0,3,1,2)
        # Preserve the exact requested width. The 8x VAE needs a multiple of eight.
        extra = -width % 8
        padded = np.pad(rgb, ((0,0),(0,0),(extra//2,extra-extra//2),(0,0)), mode="edge")
        mean, logvar = _chunked_vae_encode(vae, padded, batch_size=4)
        if not torch.isfinite(mean).all() or not torch.isfinite(logvar).all():
            raise FloatingPointError(f"Non-finite cached VAE features at {height}p")
        if mean.shape[1:] != (4, height//8, padded.shape[2]//8):
            raise ValueError("The fidelity test needs the project's four-channel 8x VAE.")
        latents = mean.to(DEVICE)
        reconstructed = _chunked_vae_decode_cpu(vae, latents, batch_size=2).to(DEVICE)
        if not torch.isfinite(reconstructed).all():
            raise FloatingPointError("Non-finite VAE round trip")
        recon = ((reconstructed.clamp(-1,1)+1)*127.5).round().byte()[:,:,:,extra//2:extra//2+width]
        raw = [compute_cqi(r,t,round_score=False) for r,t in zip(recon,target,strict=True)]
        del reconstructed, recon
        fitted, fallback = refine_photos(
            cfg, work, status, vae, _fit_code, latents, target, extra//2, raw, height)
        info["resolutions"][key] = dict(
            vae_cqi=[round(v,2) for v in raw], fitted_cqi=[round(v,2) for v in fitted],
            fit_oom_photos=fallback,
            upscaled=[w<width or h0<height for w,h0 in sizes],
            padded_width=padded.shape[2],
        )
        data[key] = dict(target=target, latents=latents*scale, offset=extra//2)
    info["elapsed_s"] = round(time.monotonic()-started,3)
    write_json(work/"inputs.json", info)
    return dict(vae=vae, h=h, mask=mask, data=data)


class FidelityStage:
    """Fixed-resolution SC-HFR with one or two photos and four-step scoring."""

    def __init__(self, cfg, cache, spec, parent):
        self.cfg = cfg
        self.seed = cfg["seed"]
        self.train_count = spec["count"]
        n = self.train_count
        indices = list(range(n)) + [-1]
        self.h, self.mask = cache["h"][indices], cache["mask"][indices]
        item = cache["data"][str(spec["height"])]
        self.latents, self.offset = item["latents"], item["offset"]
        self.target = item["target"][:n]
        self.vae = cache["vae"]
        self.end = cfg["schedule_seconds"]
        self.checkpointing = False
        self.net = self.ema = self.average = self.opt = self.scaler = None
        # Identical noise for both prompts makes the second image depend on the caption.
        rng = torch.Generator(device=DEVICE).manual_seed(self.seed+1701)
        noise = torch.randn(self.latents[:1].shape, device=DEVICE, generator=rng)
        self.fixed_noise = noise.expand(n,-1,-1,-1).contiguous()
        self._reset()
        self._probe()
        self._free()
        self._reset()
        if parent is not None:
            self.net.load_state_dict(parent)
            self.ema.load_state_dict(parent)
        self.initial_hash = _hash_weights(self.net)
        torch.cuda.synchronize()

    def _free(self):
        self.net = self.ema = self.average = self.opt = self.scaler = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _reset(self):
        torch.manual_seed(self.seed)
        self.net = build_dit(self.cfg["model"]).to(DEVICE).train()
        self.net.grad_checkpointing = self.checkpointing
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.average = EMAUpdater(self.net, self.ema)
        try:
            self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
        except (TypeError, RuntimeError):
            self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-4, weight_decay=0.01, foreach=True)
        self.grad_scale = 1024.
        self.scaler = torch.amp.GradScaler("cuda", init_scale=self.grad_scale)
        self.cal = SCHFRCalibration(DEVICE)
        self.step = self.skipped = 0
        self.rng = torch.Generator(device=DEVICE)
        self.elapsed = 0.
        self.last_loss = None
        self.lr = 0.

    def _training_batch(self):
        n = self.train_count
        z = self.latents[:n]
        # Keep training draws separate from both evaluation seeds; salt retries after FP16 overflow skips.
        self.rng.manual_seed(self.seed + 1_000_003 + self.step + self.skipped * 997)
        if n > 1 and self.step % self.cfg["paired_every"] == 0:
            noise = torch.randn(z[:1].shape, device=z.device, generator=self.rng).expand_as(z)
            draws = dict(t=z.new_full((n,), .999), noise=noise)
        else:
            t = self.cal.sample_timesteps(n, generator=self.rng)
            draws = dict(t=t, use_iw=True)
        return z, self.h[:n], self.mask[:n], draws

    def _update(self, elapsed):
        if float(self.cfg.get("limit_s") or 0) > 0:
            progress = min(1., elapsed / max(1., self.end))
        else:
            max_c = int(self.cfg.get("max_cycles") or MAX_CYCLES or 1000)
            progress = min(1., (self.step + 1) / max(1, max_c))
        self.lr = lr_at_step(self.cfg["schedule"], self.step+1, progress=progress)
        self.opt.param_groups[0]["lr"] = self.lr
        z, hidden, mask, draws = self._training_batch()
        # Decouple blur curriculum from wall-clock limit_s so sharp targets arrive by cycle 200.
        alpha = min(1., (self.step + 1) / 200.0)
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = flow_losses(
                self.net, z, hidden, mask, rng=self.rng,
                loss_type="sc_hfr_latent",
                schfr_cal=self.cal, progress=progress, curriculum_alpha=alpha,
                self_correct=bool(self.step >= 14 and (self.step+1) % 6 == 0),
                defer_reduce=True, **draws,
            )
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
        old_scale = self.grad_scale
        self.scaler.step(self.opt)
        self.scaler.update()
        self.grad_scale = self.scaler.get_scale()
        if self.grad_scale < old_scale:
            self.cal.discard_pending()
            self.skipped += 1
            if self.skipped > 20:
                raise FloatingPointError("Too many skipped FP16 updates")
            return
        self.step += 1
        self.cal.commit(curriculum_alpha=alpha)
        self.average(min(.999, (1+self.step)/(10+self.step)))
        self.last_loss = loss.detach()

    def _probe(self):
        for _ in range(3):
            try:
                self._update(0.)
                self.step = 17
                self._update(self.end)
                self.opt.zero_grad(set_to_none=True)
                self._sample_rgb(0, min(2, self.train_count), 2)
                torch.cuda.synchronize()
                return
            except torch.cuda.OutOfMemoryError:
                if not self.checkpointing:
                    self.checkpointing = True
                    self._free()
                    self._reset()
                else:
                    raise

    @torch.no_grad()
    def _sample_rgb(self, start, stop, steps):
        noise = self.fixed_noise[start:stop]
        scale = float(self.vae.config.scaling_factor)
        with torch.autocast("cuda", dtype=torch.float16):
            z = sample_latents(self.ema, noise, self.h[-1:].expand(stop-start,-1,-1),
                               self.mask[-1:].expand(stop-start,-1), self.h[start:stop], self.mask[start:stop],
                               sampler="am2_pc", guidance=self.cfg["guidance"],
                               rescale_cfg=self.cfg["rescale_cfg"], steps=steps)
        dec = self.vae.decode(z.float() / scale)
        if not torch.isfinite(dec).all():
            raise FloatingPointError("Non-finite VAE output")
        return ((dec.clamp(-1, 1) + 1) * 127.5).round().byte()

    @torch.no_grad()
    def score(self, steps=4, *, want_images=False):
        torch.cuda.synchronize()
        start = time.monotonic()
        rgb_full = self._sample_rgb(0, self.train_count, steps)
        ms = (time.monotonic()-start)*1000/self.train_count
        height, width = self.target.shape[-2:]
        if rgb_full.shape[-2] != height or rgb_full.shape[-1] != (width+(-width % 8)):
            raise ValueError("Unexpected VAE output dimensions")
        rgb = rgb_full[:,:,:,self.offset:self.offset+width]
        scores = [compute_cqi(img, ref, round_score=False) for img, ref in zip(rgb, self.target, strict=True)]
        if not all(math.isfinite(s) for s in scores):
            raise FloatingPointError("Invalid pixel CQI")
        images = None
        if want_images:
            arr = rgb_full.permute(0,2,3,1).contiguous().cpu().numpy()
            images = [Image.fromarray(a).crop((self.offset,0,self.offset+width,height)) for a in arr]
        return dict(steps=steps, cqi=scores, minimum=min(scores), ms_image=round(ms,2)), images


def _hash_weights(net):
    digest = hashlib.sha256()
    for p in net.parameters():
        t = p.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            t = t.view(torch.uint8)
        digest.update(t.numpy())
    return digest.hexdigest()


def _train(stage, spec, work, status, parent_best, *, trace_name="fidelity_trace.jsonl"):
    cfg = stage.cfg
    interval, cap = cfg["every"], cfg["limit_s"]
    max_cycles = int(cfg.get("max_cycles", MAX_CYCLES))
    advance = work / f"advance_{spec['id']}.json"
    start = time.monotonic()
    next_ping = start
    prev_step = None
    stale_checks = 0
    best = best_state = best_images = None
    milestones = {}
    scoring_s = 0.
    first_per_image = [None]*stage.train_count
    torch.cuda.reset_peak_memory_stats()
    def _call_score(steps=None, *, want_images: bool = False):
        try:
            return stage.score(want_images=want_images) if steps is None else stage.score(steps, want_images=want_images)
        except TypeError as exc:
            if "want_images" not in str(exc):
                raise
            return stage.score() if steps is None else stage.score(steps)

    # An initial measurement costs no training cycles. This also detects retained
    # performance on image one when the second photo is introduced.
    with (work/trace_name).open("a", encoding="utf8") as trace:
        while True:
            if stage.step:
                status("Generating and scoring", **spec, cycles=stage.step, train_s=stage.elapsed,
                       best=best, milestones=milestones, stale_checks=stale_checks)
            scoring_start = time.monotonic()
            sample, imgs = _call_score(want_images=False)
            scoring_s += time.monotonic()-scoring_start
            timepoint = dict(cycles=stage.step, train_s=round(stage.elapsed,4),
                             wall_s=round(time.monotonic()-start,4), scoring_s=round(scoring_s,4),
                             previous_check=prev_step)
            stale_checks, stop = check_progress(
                sample["minimum"], best["minimum"] if best is not None else None, stale_checks,
                timed_out=bool(cap and time.monotonic()-start >= cap),
                cycles=stage.step, max_cycles=max_cycles,
            )
            command = read_json(advance)
            if command and stop is None:
                stop = command["reason"]
                stale_checks = command.get("stale_checks", stale_checks)
            entry = dict(**timepoint, **sample,
                         stale_checks=stale_checks, stop=stop)
            trace.write(json.dumps(dict(**spec, **entry), allow_nan=False)+"\n")
            trace.flush()
            for threshold in (43,90):
                if sample["minimum"] >= threshold:
                    milestones.setdefault(str(threshold), entry)
            for i, value in enumerate(sample["cqi"]):
                if value >= 90 and first_per_image[i] is None:
                    first_per_image[i] = timepoint
            if best is None or entry["minimum"] > best["minimum"]:
                best = entry
                best_images = imgs
                if best_state is None:
                    best_state = {k:v.detach().clone() for k,v in stage.ema.state_dict().items()}
                else:
                    for k,v in stage.ema.state_dict().items():
                        best_state[k].copy_(v)
            status("Checked", **spec, cycles=stage.step, train_s=stage.elapsed, last=entry,
                   best=best, milestones=milestones, first_per_image=first_per_image,
                   stale_checks=stale_checks, stop=stop)
            if stop is not None:
                break
            prev_step = stage.step
            until = min(stage.step + interval, max_cycles) if max_cycles else (stage.step + interval)
            torch.cuda.synchronize()
            t0, elapsed0 = time.monotonic(), stage.elapsed
            while stage.step < until:
                if advance.is_file() or (max_cycles and stage.step >= max_cycles):
                    break
                stage._update(stage.elapsed)
                now = time.monotonic()
                stage.elapsed = elapsed0 + now-t0
                if now >= next_ping:
                    torch.cuda.synchronize()
                    now = time.monotonic()
                    stage.elapsed = elapsed0 + now-t0
                    status("Training", **spec, cycles=stage.step, train_s=stage.elapsed, last=entry,
                           best=best, milestones=milestones, first_per_image=first_per_image,
                           stale_checks=stale_checks)
                    next_ping = now+2
                if cap and now-start >= cap:
                    break
            torch.cuda.synchronize()
            stage.elapsed = elapsed0 + time.monotonic()-t0
            if stage.last_loss is not None and not math.isfinite(float(stage.last_loss)):
                raise FloatingPointError("The training loss is not finite")
            command = read_json(advance)
            if command:
                stop = command["reason"]
                stale_checks = command.get("stale_checks", stale_checks)
                timepoint = dict(cycles=stage.step, train_s=round(stage.elapsed,4),
                                 wall_s=round(time.monotonic()-start,4), scoring_s=round(scoring_s,4),
                                 previous_check=prev_step)
                break
    status("Saving stage", **spec, cycles=stage.step, train_s=stage.elapsed,
           best=best, milestones=milestones, stop=stop, saving=True)
    if best_state is not None:
        stage.ema.load_state_dict(best_state)
    if best_images is None:
        _, best_images = _call_score(want_images=True)
    row = dict(**spec, **timepoint, initial_hash=stage.initial_hash, milestones=milestones,
               first_per_image=first_per_image, best=best, skipped=stage.skipped,
               last=entry, parent_best=parent_best,
               stop=stop, stale_checks=stale_checks,
               mean_cycle_ms=round(1000*stage.elapsed/stage.step,3) if stage.step else None,
               peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
    # The extra sweep is outside time-to-target. Never backdate an achievement
    # at a different sampling cost to an earlier four-step checkpoint.
    def manual_end():
        return stop == "manual" or read_json(advance, {}).get("reason") == "manual"

    # Keep the actual measured checkpoint even if the user stops mid-sweep.
    row["sweep"] = [{k:best[k] for k in ("steps","cqi","minimum","ms_image")}]
    if not manual_end() and best_state is not None:
        stage.ema.load_state_dict(best_state)
    for steps in (1,2,8,16):
        if manual_end():
            break
        status(f"Checking best weights at {steps} sampling steps", **spec, cycles=stage.step,
               train_s=stage.elapsed, best=best, milestones=milestones, stop=stop, stale_checks=stale_checks)
        rec, _ = _call_score(steps, want_images=False)
        row["sweep"].append(rec)
    row["sweep"].sort(key=lambda sample:sample["steps"])
    row["min_steps"] = min((r["steps"] for r in row["sweep"] if r["minimum"] >= 90), default=None)
    # A held-back draw is never used to choose weights, milestones or generation cost.
    row["alternate_seed"] = None
    if not manual_end():
        status("Checking alternate seed", **spec, cycles=stage.step, train_s=stage.elapsed,
               best=best, milestones=milestones, stop=stop, stale_checks=stale_checks)
        other = torch.Generator(device=DEVICE).manual_seed(stage.seed+1702)
        noise = torch.randn(stage.fixed_noise[:1].shape, device=DEVICE, generator=other)
        stage.fixed_noise = noise.expand_as(stage.fixed_noise).contiguous()
        row["alternate_seed"], _ = stage.score()
        row["alternate_seed"]["seed"] = stage.seed+1702
    status("Saving stage", **spec, cycles=stage.step, train_s=stage.elapsed,
           best=best, milestones=milestones, stop=stop, saving=True)
    row["manual_end"] = manual_end()
    for i, image in enumerate(best_images, 1):
        image.save(work / f"fidelity_{spec['id']}_{i}.png")
    row["stage_s"] = round(time.monotonic()-start,3)
    write_json(work / f"row_{spec['id']}.json", row)
    if spec["count"] == 1 and cfg["continue"] and (not row["manual_end"] or best["cycles"] > 0):
        return {k:v.cpu() for k,v in best_state.items()}, best
    return None


def _save_fidelity_cache(cache, path: Path) -> None:
    payload = {
        "h": cache["h"].detach().cpu(),
        "mask": cache["mask"].detach().cpu(),
        "data": {k: {"target": v["target"].detach().cpu(), "latents": v["latents"].detach().cpu(), "offset": int(v["offset"])} for k, v in cache["data"].items()},
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_fidelity_cache(cfg, path: Path, *, vae=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if vae is None:
        vae = load_model(RealVAE, cfg, "vae", DEVICE)
    return {
        "vae": vae,
        "h": payload["h"].to(DEVICE),
        "mask": payload["mask"].to(DEVICE),
        "data": {k: {"target": v["target"].to(DEVICE), "latents": v["latents"].to(DEVICE), "offset": int(v["offset"])} for k, v in payload["data"].items()},
    }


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
    cfg = read_json(work/"trial.json")
    if cfg.get("protocol") != FIDELITY_PROTOCOL or any(k not in cfg for k in FIDELITY_TRAINING):
        raise RuntimeError("The server and fidelity worker versions differ. Restart the updated Kaggle lab.")
    if any(spec.get("arm") != 1 for spec in cfg["cases"]):
        raise ValueError("The fidelity plan must use Fixed SC-HFR.")
    pin_worker_thread()
    torch.set_num_threads(max(1, min(4, int(os.getenv("OMP_NUM_THREADS","2")))))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    torch.cuda.set_device(0)
    _configure_cuda_backends()
    torch.manual_seed(cfg["seed"])

    status_path = work / f"status_{slot}.json"
    trace_name = f"fidelity_trace_{slot}.jsonl"

    def status(phase, **fields):
        if os.name == "posix" and os.getppid() != cfg["supervisor_pid"]:
            raise SystemExit(0)
        if cfg["session_stop"] is not None and time.monotonic() >= cfg["session_stop"]:
            publish_status(status_path, dict(protocol=FIDELITY_PROTOCOL, slot=slot, phase="SessionReserve", **fields))
            raise SystemExit(0)
        publish_status(status_path, dict(protocol=FIDELITY_PROTOCOL, slot=slot, phase=phase, **fields))

    cache_file = Path(args.cache_file) if args.cache_file else None
    if args.prep_only:
        cache = _prepare(cfg, work, status)
        if cache_file is not None:
            _save_fidelity_cache(cache, cache_file)
        del cache
        gc.collect()
        torch.cuda.empty_cache()
        status("Prepared")
        return

    cache = shared_inputs(cfg, work, slot, cache_file, status,
                          _prepare, _save_fidelity_cache, _load_fidelity_cache,
                          lambda: load_model(RealVAE, cfg, "vae", DEVICE), _fit_code)
    for assigned in take_groups(work, args.task_file, cfg["cases"], slot):
        parents = {}
        initial = None
        for spec in assigned:
            spec = dict(spec, gpu_slot=slot)
            key = spec["height"]
            parent, parent_best = parents.pop(key, (None,None))
            status("Loading and warming up", **spec)
            try:
                stage = FidelityStage(cfg, cache, spec, parent)
            except torch.cuda.OutOfMemoryError as exc:
                row = dict(**spec, stop="oom", error=f"OOM on Tesla T4: {exc}", cycles=0, train_s=0.0, wall_s=0.0, stage_s=0.0,
                           peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3),
                           best={"minimum": 0.0, "cqi": [0.0]*spec["count"], "cycles": 0}, milestones={}, sweep=[], alternate_seed=None)
                write_json(work / f"row_{spec['id']}.json", row)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            if parent is None:
                if initial is not None and stage.initial_hash != initial:
                    raise RuntimeError("Fresh initializations did not match")
                initial = stage.initial_hash
            else:
                del parent
            result = _train(stage, spec, work, status, parent_best, trace_name=trace_name)
            if result is not None:
                parents[key] = result
            del stage, result
            torch.cuda.empty_cache()
    status("Complete")


if __name__ == "__main__":
    main()
