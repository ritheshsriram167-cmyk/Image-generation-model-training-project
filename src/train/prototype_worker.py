"""One isolated process per T4 for the optional 360p training comparison."""
from __future__ import annotations

import copy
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
from safetensors.torch import load_file, save_file

from src.config import pin_worker_thread, read_json, write_json
from src.data.coordinator import read_raw_bytes
from src.data.labels import clean_external_caption, read_sidecar_caption
from src.data.worker import RealCaptioner, RealTextEncoder, RealVAE, build_caption_tiers, to_rgb_white
from src.model.dit import build_dit
from src.model.flow import SCHFRCalibration, flow_losses
from src.model.sample import decode_latents, sample_latents
from src.train.evaluate import Evaluator
from src.train.optim import EMAUpdater
from src.train.schedule import lr_at_step

FULL = (640, 360)
COARSE = (384, 216)
N = 10
SWITCH_S = 48
DEVICE = torch.device("cuda:0")  # the supervisor exposes only the assigned device


def _read_image(row, source, data, *, size=FULL):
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
        raise ValueError("Dataset changed after scanning. Refresh it before the comparison.")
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


def _prepare(work, cfg, status):
    plan = read_json(work / "candidates.json")
    source = None
    if plan.get("hf"):
        from src.data.catalog import hf_dataset
        ds, _, column = hf_dataset(plan["hf"], cfg["data"])
        source = ds, column
    chosen, seen = [], set()
    status("Selecting distinct training and validation crops")
    # Read only a bounded random sample of the indexed source, including ZIP members.
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = plan["rows"]
        for i in range(0, len(rows), 8):
            for item in pool.map(lambda r: _read_image(r, source, cfg["data"]), rows[i:i+8]):
                if item and item[2] not in seen:
                    seen.add(item[2])
                    chosen.append(item)
                if sum(not r[3] for r in chosen) >= N + 4:
                    break
            if sum(not r[3] for r in chosen) >= N + 4 or len(chosen) >= 48:
                break
    if len(chosen) < N:
        raise ValueError(f"Found only {len(chosen)} distinct readable crops. Choose a dataset with at least 10.")
    # Prefer real 360p detail when available. Tell the report about any upscaling.
    chosen.sort(key=lambda r: r[3])
    images, captions, hashes, resized, _ = map(list, zip(*chosen[:N+4]))
    missing = [i for i, t in enumerate(captions) if not t]
    if missing:
        status(f"Captioning {len(missing)} images with Florence")
        cap = RealCaptioner(cfg, DEVICE)
        for start in range(0, len(missing), 4):
            ids = missing[start:start+4]
            values = cap.caption_batch([images[i] for i in ids])
            for i, val in zip(ids, values, strict=True):
                captions[i] = val
        del cap
        torch.cuda.empty_cache()
    tiers = [build_caption_tiers(t) for t in captions]
    if any(not t[-1].strip() for t in tiers):
        raise ValueError("An image produced no usable caption. Choose another seed or dataset.")
    # Test composition on new prompts even if the source has exactly ten images.
    known = {s.casefold() for tier in tiers for s in tier}
    fresh = []
    for prompt in (*cfg["score"]["prompts"], "A bicycle beside a yellow wall",
                   "Two birds above a blue lake", "A glass vase of red tulips", "A dog on a striped rug",
                   "A small wooden boat near a lighthouse", "A train crossing a stone bridge"):
        prompt = prompt.strip()
        if prompt and prompt.casefold() not in known:
            fresh.append(prompt)
            known.add(prompt.casefold())
        if len(fresh) == 4:
            break
    if len(fresh) < 2:
        raise ValueError("Add distinct prompts to score.prompts for unseen-prompt scoring.")
    prompts = [t[-1] for t in tiers[:N]] + fresh
    status("Caching shared text embeddings")
    # Layout: long captions, novel prompts, short and medium captions, validation, empty.
    texts = prompts + [t[0] for t in tiers[:N]] + [t[1] for t in tiers[:N]]
    texts += [t[-1] for t in tiers[N:]] + [""]
    encoder = RealTextEncoder(cfg, DEVICE)
    hidden, mask = encoder.encode_padded(texts)
    # Keep reduced references only in the private temporary cache for a copy check.
    thumbnails = np.stack([np.asarray(im.resize((64, 36))) for im in images[:N]])
    tensors = {"hidden": hidden.cpu().contiguous(), "mask": mask.cpu().contiguous(),
               "thumbnails": torch.from_numpy(thumbnails)}
    del encoder, hidden, mask
    torch.cuda.empty_cache()
    status("Encoding the same crops at 640 × 360 and 384 × 216")
    vae = RealVAE(cfg, DEVICE)
    for key, size in (("full", FULL), ("coarse", COARSE)):
        batch = images if size == FULL else [im.resize(size, Image.Resampling.LANCZOS) for im in images[:N]]
        pixels = torch.from_numpy(np.stack([np.asarray(im) for im in batch]))
        parts = [vae.encode(x) for x in pixels.split(2)]
        for name, values in zip(("mean", "logvar"), zip(*parts)):
            tensors[key + "_" + name] = torch.cat(values)
    if not all(torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("The shared latent or text cache contains non-finite values.")
    save_file(tensors, work / "inputs.safetensors")
    write_json(work / "inputs.json", dict(prompts=prompts, train_count=N, validation_count=len(images)-N,
               train_hashes=hashes[:N], validation_hashes=hashes[N:], upscaled_train=sum(resized[:N]),
               auto_captioned=len(missing), scale=float(vae.config.scaling_factor)))


class Trial:
    train_count = N

    def __init__(self, cfg, work, arm, status):
        self.cfg, self.work, self.arm, self.status = cfg, work, arm, status
        self.inputs = read_json(work / "inputs.json")
        self.seed = cfg["seed"]
        self.end = cfg["marks"][-1]
        self.count = len(self.inputs["prompts"])
        cache = load_file(work / "inputs.safetensors", device="cpu")
        self.references = cache["thumbnails"].float().numpy()/255.
        self.h = cache["hidden"].to(DEVICE)
        self.mask = cache["mask"].to(DEVICE)
        self.latents = {}
        for stage in ("full", "coarse"):
            mean = cache[stage+"_mean"].to(DEVICE)
            std = (0.5 * cache[stage+"_logvar"].to(DEVICE).clamp(-30, 20)).exp()
            self.latents[stage] = mean, std
        self.scale = self.inputs["scale"]
        if self.latents["full"][0].shape[1:] != (4, 45, 80) or self.latents["coarse"][0].shape[1:] != (4, 27, 48):
            raise ValueError("The comparison requires the project's four-channel, 8× VAE.")
        self.fixed_noise = torch.randn(self.count, 4, 45, 80, device=DEVICE,
                                       generator=torch.Generator(device=DEVICE).manual_seed(self.seed+1701))
        # Change only the prompt on the novel rows to detect conditioning collapse.
        self.fixed_noise[N:] = self.fixed_noise[N:N+1].clone()
        self.vae = RealVAE(cfg, DEVICE)
        self.scorer = Evaluator(cfg, None, self.vae, DEVICE)
        self.score_error = None
        self.trace = []
        self.checkpointing = False
        self._reset()

    def _reset(self):
        torch.manual_seed(self.seed)
        self.net = build_dit(self.cfg["model"]).to(DEVICE).train()
        self.net.grad_checkpointing = self.checkpointing
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.average = EMAUpdater(self.net, self.ema)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
        self.grad_scale = 1024.
        self.scaler = torch.amp.GradScaler("cuda", init_scale=self.grad_scale)
        self.cal = SCHFRCalibration(DEVICE) if self.arm == 1 else None
        self.step = self.coarse_steps = self.skipped = 0
        self.rng = torch.Generator(device=DEVICE)
        self.cpu_s = 0.
        self.elapsed = 0.
        self.last_loss = None
        self.lr = 0.

    def _update(self, elapsed):
        batch = self.train_count
        coarse = self.arm == 2 and elapsed < SWITCH_S
        means, std = self.latents["coarse" if coarse else "full"]
        progress = min(1., elapsed / self.end)
        self.lr = lr_at_step(self.cfg["schedule"], self.step+1, progress=progress)
        self.opt.param_groups[0]["lr"] = self.lr
        # One complete pass per update. Independent caption RNG keeps tier/dropout
        # choices paired by update despite different latent sizes and calibration.
        self.rng.manual_seed(self.seed + 2*self.step + 1)
        u = torch.rand(batch, device=DEVICE, generator=self.rng)
        idx = torch.arange(batch, device=DEVICE)
        idx = torch.where(u < .25, idx+self.count, torch.where(u < .50, idx+self.count+batch, idx))
        idx = torch.where(u >= .9, len(self.h)-1, idx)
        self.rng.manual_seed(self.seed + 2*self.step + 2)
        z = (means[:batch] + std[:batch] * torch.randn(means[:batch].shape, device=DEVICE, generator=self.rng)) * self.scale
        alpha = min(1., progress/.18)
        draw = self.cal.sample_timesteps(batch, generator=self.rng) if self.cal and self.step >= 19 else None
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = flow_losses(
                self.net, z, self.h[idx], self.mask[idx], rng=self.rng, t=draw,
                loss_type="sc_hfr_latent" if self.cal else "l3_dual_space",
                schfr_cal=self.cal, progress=progress, curriculum_alpha=alpha,
                self_correct=bool(self.cal and self.step >= 14 and (self.step+1) % 6 == 0),
                use_iw=draw is not None, defer_reduce=True,
            )
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
        old_scale = self.grad_scale
        self.scaler.step(self.opt)
        self.scaler.update()
        self.grad_scale = self.scaler.get_scale()
        if self.grad_scale < old_scale:
            if self.cal:
                self.cal.discard_pending()
            self.skipped += 1
            if self.skipped > 20:
                raise FloatingPointError("Too many skipped FP16 updates")
            return
        self.step += 1
        self.coarse_steps += int(coarse)
        if self.cal:
            self.cal.commit(curriculum_alpha=alpha)
        self.average(min(.999, (1+self.step)/(10+self.step)))
        self.last_loss = loss.detach()

    def _probe(self):
        self._update(0.)
        # Exercise the additional correction pass as well as the full resolution.
        self.step = 17
        self._update(SWITCH_S + 1)
        self.opt.zero_grad(set_to_none=True)
        # Warm inference and the VAE outside the measured segments.
        self._sample(0, min(2, self.train_count), 2)
        torch.cuda.synchronize()

    def warmup(self):
        self.status("Warming up kernels on disposable weights")
        try:
            self._probe()
        except torch.cuda.OutOfMemoryError:
            self.checkpointing = True
        if self.checkpointing:
            self.status("Retrying warm-up with activation checkpointing")
            self._reset()
            torch.cuda.empty_cache()
            self._probe()
        self._reset()
        torch.cuda.empty_cache()
        self.initial_hash = hashlib.sha256(b"".join(
            p.detach().cpu().numpy().tobytes() for p in self.net.parameters()
        )).hexdigest()

    def train_to(self, mark):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        wall, cpu = time.monotonic(), time.process_time()
        last, next_report = self.elapsed, self.elapsed
        while last < mark:
            self._update(last)
            # Never count queued kernels as completed training at a deadline.
            torch.cuda.synchronize()
            last = self.elapsed + time.monotonic() - wall
            if last >= next_report:
                current = dict(seconds=round(last, 3), steps=self.step, lr=self.lr,
                               loss=float(self.last_loss) if self.last_loss is not None else None,
                               stage="384 × 216" if self.arm == 2 and last < SWITCH_S else "640 × 360")
                if current["loss"] is not None and not math.isfinite(current["loss"]):
                    raise FloatingPointError("Non-finite training loss")
                self.trace.append(current)
                self.status("Training", **current)
                next_report = last + 2.
        self.cpu_s += time.process_time()-cpu
        self.elapsed = last
        if not self.step:
            raise RuntimeError("No optimizer updates completed")
        return dict(arm=self.arm, target_s=mark, train_s=round(last, 3), steps=self.step,
                    avg_cpu_cores=round(self.cpu_s/last, 3),
                    coarse_steps=self.coarse_steps, skipped=self.skipped, loss=float(self.last_loss),
                    images_s=round(N*self.step/last, 2), cpu_s=round(self.cpu_s, 3),
                    train_peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3))

    @torch.no_grad()
    def _sample(self, start, stop, steps):
        noise = self.fixed_noise[start:stop]
        with torch.autocast("cuda", dtype=torch.float16):
            z = sample_latents(self.ema, noise, self.h[-1:].expand(stop-start,-1,-1),
                               self.mask[-1:].expand(stop-start,-1), self.h[start:stop], self.mask[start:stop],
                               sampler="am2_pc", guidance=4., rescale_cfg=0.5, steps=steps)
        return decode_latents(self.vae, z)

    @torch.no_grad()
    def validate(self):
        z = self.latents["full"][0][N:] * self.scale
        if not len(z):
            return None
        start = self.count + 2*N
        hidden, mask = self.h[start:-1], self.mask[start:-1]
        rng = torch.Generator(device=DEVICE).manual_seed(self.seed+1700)
        losses = []
        for t in (.2, .5, .8):
            eps = torch.randn(z.shape, device=DEVICE, generator=rng)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = self.ema((1-t)*z+t*eps, torch.full((len(z),), t, device=DEVICE), hidden, mask)
            losses.append((pred.float()-(eps-z)).square().mean())
        return float(torch.stack(losses).mean())

    def measure(self, row):
        mark = row["target_s"]
        started = time.monotonic()
        row["validation_mse"] = self.validate()
        row["samples"] = []
        prompts = self.inputs["prompts"]
        for steps in (4, 8, 16):
            self.status(f"Generating {self.count} images at {steps} steps", seconds=mark, steps=self.step)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            images = []
            for start in range(0, self.count, 2):
                images.extend(self._sample(start, min(start+2, self.count), steps))
            torch.cuda.synchronize()
            ms = (time.monotonic()-t0)*1000/self.count
            rec = dict(sample_steps=steps, cfg_branches=2*steps, ms_image=round(ms, 2),
                       peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3))
            pixels = []
            for i, image in enumerate(images):
                if image.size != FULL:
                    raise RuntimeError(f"Invalid generated image size {image.size}")
                image.save(self.work / f"p{self.arm}_{mark}_{steps}_{i:02}.jpg", quality=92, subsampling=0)
                pixels.append(np.asarray(image.resize((64, 36)), dtype=np.float32) / 255.)
            novel = np.stack(pixels[N:])
            rec["novel_rgb_spread"] = round(float(novel.std(axis=0).mean()), 5)
            distances = np.abs(novel[:, None] - self.references[None]).mean(axis=(2,3,4))
            rec["nearest_train_mae"] = [round(float(x),5) for x in distances.min(axis=1)]
            rec["nearest_train_row"] = (distances.argmin(axis=1)+1).tolist()
            if not self.score_error:
                self.status("Scoring seen and new prompts", seconds=mark, steps=self.step)
                try:
                    logits = self.scorer.siglip_logits(prompts, images)
                    if logits.shape != (self.count, self.count) or not torch.isfinite(logits).all():
                        raise ValueError("Invalid SigLIP scores")
                    for group, scores in (("seen", logits[:N,:N]), ("novel", logits[N:,N:])):
                        correct = scores.diag()
                        margin = correct - (scores.sum(1)-correct)/(len(correct)-1)
                        rec[group] = dict(logit=round(float(correct.mean()), 4),
                                          margin=round(float(margin.mean()), 4),
                                          top1=round(float((scores.argmax(1)==torch.arange(len(scores))).float().mean()),4),
                                          per_prompt=[round(float(x),4) for x in correct])
                except Exception as exc:
                    self.score_error = type(exc).__name__
            row["samples"].append(rec)
        row["score_error"] = self.score_error
        row["evaluation_s"] = round(time.monotonic()-started, 3)
        write_json(self.work / f"result_{self.arm}_{mark}.json", row)
        write_json(self.work / f"trace_{self.arm}.json", self.trace)

    def run(self):
        self.warmup()
        for mark in self.cfg["marks"]:
            self.status("Ready", mark=mark, initial_hash=self.initial_hash, seconds=self.elapsed,
                        steps=self.step, checkpointing=self.checkpointing)
            gate = self.work / f"go_{mark}.json"
            deadline = time.monotonic()+900
            while not (launch := read_json(gate)):
                if time.monotonic() > deadline:
                    raise TimeoutError("The other GPU did not reach the checkpoint barrier.")
                time.sleep(.04)
            self.checkpointing = self.net.grad_checkpointing = launch["checkpointing"]
            time.sleep(max(0., launch["start"]-time.monotonic()))
            row = self.train_to(mark)
            self.opt.zero_grad(set_to_none=True)
            self.measure(row)
        self.status("Saving final prototype", seconds=self.elapsed, steps=self.step)
        path = self.work / f"prototype_{self.arm}.safetensors"
        metadata = {"model": self.cfg["model"], "resolution": FULL, "vae": self.cfg["vae"],
                    "text": self.cfg["text"], "scale": self.scale, "arm": self.arm,
                    "updates": self.step, "seed": self.seed, "sampler": "am2_pc", "guidance": 4., "rescale_cfg": .5}
        save_file({k: v.detach().cpu().contiguous() for k,v in self.ema.state_dict().items()},
                  path, metadata={"prototype": json.dumps(metadata)})
        path.replace(self.work.parent / path.name)
        self.status("Complete", seconds=self.elapsed, steps=self.step)


def main():
    work, arm = Path(sys.argv[1]), int(sys.argv[2])
    cfg = read_json(work / "trial.json")
    def status(phase, **stats):
        write_json(work / f"status_{arm}.json", dict(phase=phase, **stats))
    pin_worker_thread()
    torch.set_num_threads(max(1, min(4, int(os.getenv("OMP_NUM_THREADS", "1")))))
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each prototype worker needs exactly one visible GPU")
    torch.cuda.set_device(0)
    if arm == 0:
        _prepare(work, cfg, status)
    else:
        status("Loading shared inputs and decoder")
        Trial(cfg, work, arm, status).run()


if __name__ == "__main__":
    main()
