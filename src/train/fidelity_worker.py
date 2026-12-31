"""Run the single-GPU memorization experiment in an isolated process."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import pin_worker_thread, read_json, write_json
from src.data.worker import RealCaptioner, RealTextEncoder, RealVAE, build_caption_tiers
from src.metrics import compute_cqi
from src.train.fidelity_trial import check_progress
from src.train.prototype_worker import DEVICE, Trial, _read_image
from src.train.system_test import FIDELITY_PROTOCOL


def _prepare(cfg, work, status):
    plan = read_json(work / "candidates.json")
    source = None
    if plan.get("hf"):
        from src.data.catalog import hf_dataset
        ds, _, column = hf_dataset(plan["hf"], cfg["data"])
        source = ds, column
    master = tuple(cfg["sizes"]["480"])
    status("Picking two distinct source photos")
    chosen = {}
    for candidate in plan["rows"]:
        item = _read_image(candidate, source, cfg["data"], size=master)
        if item and item[2] not in chosen:
            if len(chosen) < 2:
                chosen[item[2]] = item
            elif not item[3]:
                # Retain at most two decoded photos when most candidates need enlargement.
                del chosen[next(k for k, old in chosen.items() if old[3])]
                chosen[item[2]] = item
        if sum(not r[3] for r in chosen.values()) >= 2:
            break
    if len(chosen) < 2:
        raise ValueError("The catalog sample contains fewer than two distinct usable images. Try a different dataset or seed.")
    photos, captions, hashes, _, sizes = map(list, zip(*sorted(chosen.values(), key=lambda r: r[3])[:2]))
    missing = [i for i, text in enumerate(captions) if not text]
    if missing:
        status("Captioning the selected photos")
        captioner = RealCaptioner(cfg, DEVICE)
        for i, text in zip(missing, captioner.caption_batch([photos[i] for i in missing]), strict=True):
            captions[i] = text
        del captioner
        torch.cuda.empty_cache()
    tiers = [build_caption_tiers(t) for t in captions]
    if any(not t[-1].strip() for t in tiers):
        raise ValueError("The source photos need usable captions.")
    # Keep prompts distinguishable even when a directory has only a single class label.
    tagged = tiers[0][-1].casefold() == tiers[1][-1].casefold()
    if tagged:
        tiers = [tuple(f"Photo {i+1}. {s}" for s in t) for i, t in enumerate(tiers)]
    status("Encoding captions once for both methods")
    encoder = RealTextEncoder(cfg, DEVICE)
    h, mask = encoder.encode_padded([t[k] for k in (2,0,1) for t in tiers] + [""])
    if torch.equal(h[0], h[1]):
        tagged = True
        tiers = [tuple(f"Photo {i+1}. {s}" for s in t) for i, t in enumerate(tiers)]
        h, mask = encoder.encode_padded([t[k] for k in (2,0,1) for t in tiers] + [""])
        if torch.equal(h[0], h[1]):
            raise ValueError("Both photo prompts encode identically. Try distinct captions or a new seed.")
    if not torch.isfinite(h).all():
        raise FloatingPointError("Invalid text features")
    del encoder
    torch.cuda.empty_cache()
    vae = RealVAE(cfg, DEVICE)
    scale = float(vae.config.scaling_factor)
    data, info = {}, dict(source_sizes=sizes, train_hashes=hashes, tagged=tagged,
                          prompts=[t[-1] for t in tiers], resolutions={})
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
        latents = {}
        coarse_size = tuple(cfg["coarse"][key])
        for stage, arr in (("full", padded), ("coarse", np.stack([
                np.asarray(im.resize(coarse_size, Image.Resampling.LANCZOS)) for im in images]))):
            mean, logvar = vae.encode(torch.from_numpy(arr))
            if not torch.isfinite(mean).all() or not torch.isfinite(logvar).all():
                raise FloatingPointError(f"Non-finite cached VAE features at {height}p")
            if mean.shape[1:] != (4, arr.shape[1]//8, arr.shape[2]//8):
                raise ValueError("The fidelity test needs the project's four-channel 8x VAE.")
            latents[stage] = mean.to(DEVICE), (0.5*logvar.to(DEVICE).clamp(-30,20)).exp()
        reconstructed = vae.decode(latents["full"][0])
        if not torch.isfinite(reconstructed).all():
            raise FloatingPointError("Non-finite VAE round trip")
        recon = ((reconstructed.clamp(-1,1)+1)*127.5).round().byte()[:,:,:,extra//2:extra//2+width]
        info["resolutions"][key] = dict(
            vae_cqi=[compute_cqi(r,t) for r,t in zip(recon,target)],
            upscaled=[w<width or h0<height for w,h0 in sizes],
            padded_width=padded.shape[2],
        )
        data[key] = dict(target=target, latents=latents, offset=extra//2)
    write_json(work/"inputs.json", info)
    return dict(vae=vae, scale=scale, h=h, mask=mask, data=data)


class FidelityStage(Trial):
    """Use the same loss, EMA, optimizer and four-step sampling as the timed pilot."""

    def __init__(self, cfg, cache, spec, parent):
        self.cfg = cfg
        self.seed = cfg["seed"]
        self.arm, self.train_count = spec["arm"], spec["count"]
        n = self.train_count
        self.count = n
        # Retain the exact long / short / medium / unconditional layout of Trial._update.
        indices = [i*2+j for i in range(3) for j in range(n)] + [6]
        self.h, self.mask = cache["h"][indices], cache["mask"][indices]
        item = cache["data"][str(spec["height"])]
        self.latents, self.offset = item["latents"], item["offset"]
        self.target = item["target"][:n]
        self.vae, self.scale = cache["vae"], cache["scale"]
        self.end = cfg["schedule_seconds"]
        self.checkpointing = False
        # Identical noise for both prompts makes the second image depend on the caption.
        rng = torch.Generator(device=DEVICE).manual_seed(self.seed+1701)
        noise = torch.randn(self.latents["full"][0][:1].shape, device=DEVICE, generator=rng)
        self.fixed_noise = noise.expand(n,-1,-1,-1).contiguous()
        self._reset()
        self._probe()
        self._reset()
        if parent is not None:
            self.net.load_state_dict(parent)
            self.ema.load_state_dict(parent)
        self.initial_hash = _hash_weights(self.net)
        torch.cuda.synchronize()

    @torch.no_grad()
    def score(self, steps=4):
        torch.cuda.synchronize()
        start = time.monotonic()
        images = self._sample(0, self.train_count, steps)
        ms = (time.monotonic()-start)*1000/self.train_count
        height, width = self.target.shape[-2:]
        if any(im.size != (width+(-width % 8), height) for im in images):
            raise ValueError("Unexpected VAE output dimensions")
        images = [im.crop((self.offset,0,self.offset+width,height)) for im in images]
        rgb = torch.from_numpy(np.stack([np.asarray(im) for im in images])).to(DEVICE).permute(0,3,1,2)
        scores = [compute_cqi(img, ref, round_score=False) for img, ref in zip(rgb, self.target, strict=True)]
        if not all(math.isfinite(s) for s in scores):
            raise FloatingPointError("Invalid pixel CQI")
        return dict(steps=steps, cqi=scores, minimum=min(scores), ms_image=round(ms,2)), images


def _hash_weights(net):
    digest = hashlib.sha256()
    for p in net.parameters():
        digest.update(p.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def _train(stage, spec, work, status, parent_best):
    cfg = stage.cfg
    interval, cap = cfg["every"], cfg["limit_s"]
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
    # An initial measurement costs no training cycles. This also detects retained
    # performance on image one when the second photo is introduced.
    with (work/"fidelity_trace.jsonl").open("a", encoding="utf8") as trace:
        while True:
            if stage.step:
                status("Generating and scoring", **spec, cycles=stage.step, train_s=stage.elapsed,
                       best=best, milestones=milestones, stale_checks=stale_checks)
            scoring_start = time.monotonic()
            sample, images = stage.score()
            scoring_s += time.monotonic()-scoring_start
            timepoint = dict(cycles=stage.step, train_s=round(stage.elapsed,4),
                             wall_s=round(time.monotonic()-start,4), scoring_s=round(scoring_s,4),
                             previous_check=prev_step)
            stale_checks, stop = check_progress(
                sample["minimum"], best["minimum"] if best is not None else None, stale_checks,
                timed_out=bool(cap and time.monotonic()-start >= cap),
            )
            command = read_json(advance)
            if command and stop is None:
                stop = command["reason"]
                stale_checks = command.get("stale_checks", stale_checks)
            entry = dict(**timepoint, **sample, coarse_cycles=stage.coarse_steps,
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
                best, best_images = entry, images
                # Only retain one EMA on device. Avoid a CPU transfer at every improvement.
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
            until = stage.step + interval
            torch.cuda.synchronize()
            t0, elapsed0 = time.monotonic(), stage.elapsed
            while stage.step < until:
                if advance.is_file():
                    break
                stage._update(stage.elapsed)
                torch.cuda.synchronize()
                now = time.monotonic()
                stage.elapsed = elapsed0 + now-t0
                if now >= next_ping:
                    status("Training", **spec, cycles=stage.step, train_s=stage.elapsed, last=entry,
                           best=best, milestones=milestones, first_per_image=first_per_image,
                           stale_checks=stale_checks)
                    next_ping = now+2
                if cap and now-start >= cap:
                    break
            if stage.last_loss is not None and not math.isfinite(float(stage.last_loss)):
                raise FloatingPointError("The training loss is not finite")
            command = read_json(advance)
            if command:
                # Preserve the last measured score at its real cycle, even mid-interval.
                stop = command["reason"]
                stale_checks = command.get("stale_checks", stale_checks)
                timepoint = dict(cycles=stage.step, train_s=round(stage.elapsed,4),
                                 wall_s=round(time.monotonic()-start,4), scoring_s=round(scoring_s,4),
                                 previous_check=prev_step)
                break
    row = dict(**spec, **timepoint, initial_hash=stage.initial_hash, milestones=milestones,
               first_per_image=first_per_image, best=best, skipped=stage.skipped,
               coarse_cycles=stage.coarse_steps, last=entry, parent_best=parent_best,
               stop=stop, stale_checks=stale_checks,
               mean_cycle_ms=round(1000*stage.elapsed/stage.step,3) if stage.step else None,
               peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
    # The extra sweep is outside time-to-target. Never backdate an achievement
    # at a different sampling cost to an earlier four-step checkpoint.
    def manual_end():
        return stop == "manual" or read_json(advance, {}).get("reason") == "manual"

    # Keep the actual measured checkpoint even if the user stops mid-sweep.
    row["sweep"] = [{k:best[k] for k in ("steps","cqi","minimum","ms_image")}]
    if not manual_end():
        stage.ema.load_state_dict(best_state)
    for steps in (1,2,8,16):
        if manual_end():
            break
        status(f"Checking best weights at {steps} sampling steps", **spec, cycles=stage.step,
               train_s=stage.elapsed, best=best, milestones=milestones, stop=stop, stale_checks=stale_checks)
        rec, _ = stage.score(steps)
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


def main():
    work = Path(sys.argv[1])
    cfg = read_json(work/"trial.json")
    if cfg.get("protocol") != FIDELITY_PROTOCOL:
        raise RuntimeError("The server and fidelity worker versions differ. Restart the updated Kaggle lab.")
    pin_worker_thread()
    torch.set_num_threads(max(1, min(4, int(os.getenv("OMP_NUM_THREADS","1")))))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    torch.cuda.set_device(0)
    torch.manual_seed(cfg["seed"])

    def status(phase, **fields):
        # The worker owns a separate process group. Never train unattended after
        # losing its supervisor, even when the per-stage time limit is disabled.
        if os.name == "posix" and os.getppid() != cfg["supervisor_pid"]:
            raise SystemExit("Fidelity supervisor exited.")
        if cfg["session_stop"] is not None and time.monotonic() >= cfg["session_stop"]:
            raise SystemExit("Session reserve reached.")
        write_json(work/"status_0.json", dict(protocol=FIDELITY_PROTOCOL, phase=phase, **fields))

    cache = _prepare(cfg, work, status)
    parents = {}
    initial = None
    for spec in cfg["cases"]:
        key = spec["arm"], spec["height"]
        parent, parent_best = parents.pop(key, (None,None))
        status("Loading and warming up", **spec)
        stage = FidelityStage(cfg, cache, spec, parent)
        if parent is None:
            if initial is not None and stage.initial_hash != initial:
                raise RuntimeError("Fresh initializations did not match")
            initial = stage.initial_hash
        else:
            del parent
        result = _train(stage, spec, work, status, parent_best)
        if result is not None:
            parents[key] = result
        del stage, result
        torch.cuda.empty_cache()
    status("Complete")


if __name__ == "__main__":
    main()
