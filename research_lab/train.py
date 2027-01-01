"""One arm, one GPU. No production app, project state, network listener or uploads."""
import copy
import hashlib
import gc
import shutil
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from common import DIT, TOKENS, arrays, digest, progress, read, write
from core.dit import build_dit
from core.flow import SCHFRCalibration, flow_losses
from core.schedule import lr_at_step
from judge import Judge
from method import EarlyAlignment, weight


class Batches:
    def __init__(self, c, cache, count, seed):
        self.c, self.cache, self.count, self.seed = c, cache, count, seed
        self.epoch = -1

    def indices(self, step):
        pos, left = step*self.c["batch"], self.c["batch"]
        pieces = []
        while left:
            epoch, start = divmod(pos, self.count)
            if self.epoch != epoch:
                rng = np.random.default_rng([self.seed, epoch, 73])
                self.order = rng.permutation(self.count)
                self.epoch = epoch
            take = min(left, self.count-start)
            pieces.append(self.order[start:start+take])
            pos, left = pos+take, left-take
        return np.concatenate(pieces)

    def load(self, step, needs_teacher):
        train_ids = self.indices(step)
        idx = train_ids + 2*self.c["holdout"]
        keep = np.random.default_rng([self.seed, step, 11]).random(len(idx)) >= .1
        selected = np.where(keep, idx, -1)
        batch = [self.cache["latent"][idx], self.cache["text"][selected],
                 self.cache["length"][selected], keep]
        if needs_teacher:
            batch.append(self.cache["teacher"][train_ids])
        return [torch.from_numpy(x).pin_memory() for x in batch]


def atomic_save(path, state):
    partial = path.with_suffix(".partial")
    torch.save(state, partial)
    os.replace(partial, path)


def train(root, arm, count, seed, shared):
    c, ready = read(root/"config.json"), read(root/"ready.json")
    out = root/f"n{count}-s{seed}-{arm}"
    out.mkdir(exist_ok=True)
    label = out.name
    signature = digest([c, ready["fingerprint"], label])
    if (out/"complete.json").exists():
        if read(out/"complete.json")["signature"] != signature:
            raise ValueError("Completed run has a different identity")
        return
    total = c["updates"]
    checkpoints = {max(1, total//4), total//2, total}
    if shutil.disk_usage(root).free < 3*2**30:
        raise OSError("Need at least 3 GiB scratch free for atomic research checkpoints")
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    net = build_dit(DIT).cuda().train()
    net.grad_checkpointing = c["gradient_checkpointing"]
    initial = hashlib.sha256()
    for p in net.parameters():
        initial.update(p.detach().cpu().numpy().tobytes())
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    candidate = arm == "candidate"
    guide = EarlyAlignment().cuda() if candidate else None
    params = list(net.parameters()) + (list(guide.parameters()) if guide is not None else [])
    optimizer = torch.optim.AdamW(params, lr=1.e-4, weight_decay=.01, fused=True)
    schedule = dict(total_steps=total, warmup_steps=min(1000, max(1, total//20)),
                    lr=1.e-4, final_lr=1.e-6, lr_schedule="wsd")
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
    cal = SCHFRCalibration(torch.device("cuda"))
    step, skipped, train_s, history = 0, 0, 0., []
    resume = out/"resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Checkpoint belongs to a different experiment")
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        if guide is not None:
            guide.load_state_dict(state["guide"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        cal.restore(state["cal"])
        step, skipped, train_s, history = (state[k] for k in ("step", "skipped", "train_s", "history"))
        del state
    device = torch.cuda.get_device_name()
    progress(label, f"GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} · {device} · {step}/{total} updates")
    cache = shared["cache"]
    batches = Batches(c, cache, count, seed)
    rng = torch.Generator(device="cuda")
    source = list(net.parameters())
    target = list(ema.parameters())
    info = dict(signature=signature, arm=arm, count=count, seed=seed, device=device,
                initial_hash=initial.hexdigest(), schedule=schedule, history=history,
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
    consecutive_skips = 0
    scale = scaler.get_scale()

    def save():
        atomic_save(resume, dict(signature=signature, step=step, train_s=train_s, skipped=skipped,
                    net=net.state_dict(), ema=ema.state_dict(), guide=guide.state_dict() if candidate else None,
                    optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), cal=cal.snapshot_tensor(),
                    history=history))
        write(out/"progress.json", dict(info, step=step, skipped=skipped, train_s=train_s))

    def strength_at(index):
        return weight((index+1)/total) if candidate else 0.

    with ThreadPoolExecutor(max_workers=1) as pool:
        def fetch(index):
            return pool.submit(batches.load, index, strength_at(index) > 0)

        clock = time.monotonic()
        pending = fetch(step) if step < total else None
        last_save = clock
        while step < total:
            if (root/"PAUSE").exists():
                train_s += time.monotonic()-clock
                save()
                progress(label, f"Paused at update {step}")
                return
            host = pending.result()
            upcoming = fetch(step+1) if step+1 < total else None
            posterior, h, lengths, keep, *extra = (t.to("cuda", non_blocking=True) for t in host)
            mask = torch.arange(TOKENS, device="cuda")[None] < lengths[:, None]
            # Counter-based draws reproduce the next update after a checkpoint, including
            # when the two arms reach that update at different wall times.
            rng.manual_seed(seed*1_000_000_007+step)
            mean, logvar = posterior.float().chunk(2, dim=1)
            eps = torch.randn(mean.shape, device="cuda", generator=rng)
            z = (mean + (.5*logvar.clamp(-30., 20.)).exp()*eps)*ready["scale"]
            next_step = step+1
            frac = next_step/total
            strength = strength_at(step)
            alpha = min(1., step/max(1., total*.18))
            t = cal.sample_timesteps(len(z), generator=rng) if next_step >= 20 else None
            args = dict(rng=rng, t=t, schfr_cal=cal, curriculum_alpha=alpha, progress=frac,
                        use_iw=t is not None, self_correct=next_step >= 15 and next_step % 6 == 0,
                        defer_reduce=True)
            lr = lr_at_step(schedule, next_step)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                if strength > 0:
                    loss, parts = guide(net, z, h, mask, teacher=extra[0], conditional=keep,
                                        strength=strength, **args)
                else:
                    loss, parts = flow_losses(net, z, h, mask, **args)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            old_scale = scale
            scaler.step(optimizer)
            scaler.update()
            scale = scaler.get_scale()
            if scale < old_scale:
                cal.discard_pending()
                consecutive_skips += 1
                skipped += 1
                if consecutive_skips > 10:
                    raise FloatingPointError(f"{label}: repeated overflow at update {step+1}")
                # Retry the identical minibatch with the lower scale.
                pending = fetch(step)
                continue
            if not math.isfinite(norm.item()) or not math.isfinite(loss.item()):
                raise FloatingPointError(f"{label}: invalid gradient or loss at update {step+1}")
            pending = upcoming
            consecutive_skips = 0
            step = next_step
            cal.commit(curriculum_alpha=alpha)
            with torch.no_grad():
                torch._foreach_lerp_(target, source, 1.-min(.9999, (1.+step)/(10.+step)))
            if step == 1 or step % 100 == 0 or step in checkpoints:
                torch.cuda.synchronize()
                elapsed = train_s + time.monotonic()-clock
                progress(label, f"{step}/{total} · {step*c['batch']/elapsed:.2f} images/s · "
                         f"base {parts['base'].item():.5f} · teacher weight {strength:.4f} · {elapsed:.1f}s")
            if step in checkpoints or time.monotonic()-last_save >= 300:
                torch.cuda.synchronize()
                train_s += time.monotonic()-clock
                if step in checkpoints:
                    if "judge" not in shared:
                        progress(label, "Loading the decoder and evaluator for the first check")
                        shared["judge"] = Judge(root, c, cache)
                    judge = shared["judge"]
                    for part in (["validation", "test"] if step == total else ["validation"]):
                        result = judge.evaluate(ema, out, step, part, seed)
                        history.append(dict(step=step, split=part, train_s=train_s, lr=lr, strength=strength,
                                            base=parts["base"].item(), accuracy=result["accuracy"],
                                            mse=result["velocity_mse"], cosine=result["mean_cosine"]))
                        progress(label, f"{part} · top-1 {result['accuracy']:.1%} · "
                                 f"cosine {result['mean_cosine']:.4f} · MSE {result['velocity_mse']:.5f}")
                save()
                clock = last_save = time.monotonic()
    write(out/"complete.json", dict(info, train_s=train_s, skipped=skipped, step=step,
          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, images_s=total*c["batch"]/train_s))
    progress(label, "Complete")


def jobs(queue, slot):
    yield read(queue/f"first_{slot}.json")
    for job in sorted(queue.glob("job_*.json")):
        claimed = queue/f"taken_{slot}_{job.name}"
        try:
            job.rename(claimed)
        except FileNotFoundError:
            continue
        yield read(claimed)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    torch.set_num_threads(1)
    shared = {"cache": arrays(root, read(root/"config.json"))}
    assignments = (jobs(Path(sys.argv[3]), int(sys.argv[4])) if sys.argv[2] == "--queue" else
                   [(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))])
    for arm, count, seed in assignments:
        if (root/"PAUSE").exists():
            break
        train(root, arm, count, seed, shared)
        # The judge is frozen. No trainable model, optimizer, or calibration survives a job.
        gc.collect()
        torch.cuda.empty_cache()
