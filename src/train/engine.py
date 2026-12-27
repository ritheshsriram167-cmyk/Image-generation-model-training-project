import copy
import math
import os
import signal
import time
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
from src.train.evaluate import Evaluation
from src.train.storage import checkpoints, export, load_export, remote, restore, save


def schedule(t: dict, step: int) -> float:
    if step <= t["warmup"]:
        return t["lr"] * step / max(t["warmup"], 1)
    fraction = (step-t["warmup"]) / max(1, t["steps"]-t["warmup"])
    return t["lr"] * (0.55 + 0.45 * math.cos(math.pi * fraction))


@torch.no_grad()
def update_ema(net, ema, decay: float) -> None:
    target = list(ema.parameters())
    source = [p.detach().to(target[0].device) for p in net.parameters()]
    torch._foreach_lerp_(target, source, 1 - decay)


def train(c: dict, ids: list[str], device: torch.device, rank: int) -> None:
    t, run = c["train"], run_dir(c, ids)
    run.mkdir(parents=True, exist_ok=True)
    multi, main = t["gpus"] > 1, rank == 0
    amp = device.type == "cuda"
    if status(c, ids)["stage"] != "ready":
        raise ValueError("Complete preparation for this selection first.")
    data = Batches(c, workspace(c, ids))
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
              f"effective batch {t['batch']*t['gpus']*t['accumulate']}", flush=True)
        if not checkpoints(run):
            remote(c, run)
    if multi:
        dist.barrier()
    wrapped = DDP(net, device_ids=[rank] if amp else None, gradient_as_bucket_view=True) if multi else net
    optimizer = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"],
                                  betas=(0.9, 0.99), foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=4096)
    step, attempt = restore(run, net, ema, optimizer, scaler, data.fingerprint)
    if main:
        history = [m for m in read(run / "history.json", []) if m["step"] <= step]
        metrics = history[-1].copy() if history else {}
        write(run / "history.json", history)
        write(run / "stats.json", dict(metrics, step=step))
        if step:
            export(c, ema, step)
    if step >= t["steps"]:
        return
    text = Text(c, device)
    evaluation = Evaluation(c, text) if main else None
    started, initial, skips = time.monotonic(), step, 0
    while step < t["steps"]:
        lr = schedule(t, step + 1)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for j in range(t["accumulate"]):
            micro = attempt * t["accumulate"] + j
            seed = t["seed"] + micro * t["gpus"] + rank
            batch = data.get(data.indices(micro, rank), text, seed)
            sync = not multi or j + 1 == t["accumulate"]
            with nullcontext() if sync else wrapped.no_sync():
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = objective(wrapped, *batch, torch.Generator(device=device).manual_seed(seed))
                    loss = loss / t["accumulate"]
                total += loss.detach()
                scaler.scale(loss).backward()
        attempt += 1
        if multi:
            dist.all_reduce(total)
            total /= t["gpus"]
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite loss. Check latents and lower the learning rate.")
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"], error_if_nonfinite=not amp)
        old = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old:
            skips += 1
            if skips > 12:
                raise FloatingPointError("Repeated FP16 overflow. Lower train.lr and restart.")
            continue
        skips = 0
        step += 1
        flag = torch.zeros((), dtype=torch.int32, device=device)
        if main:
            update_ema(net, ema, min(t["ema"], (1 + step) / (10 + step)))
            elapsed = time.monotonic() - started
            stop = (run / "stop").exists() or (t["max_minutes"] > 0 and elapsed >= 60*t["max_minutes"])
            final = stop or step == t["steps"]
            saving = final or step % t["save_every"] == 0
            if saving:
                save(c, run, net, ema, optimizer, scaler, step, attempt, data.fingerprint)
            if saving or any(run.glob("request-*.json")):
                ema.to(device)
                try:
                    if saving and not stop:
                        scores = evaluation.report(ema, data, run, step)
                        if "clip" in scores:
                            metrics["score_step"] = step
                        metrics.update(scores)
                    evaluation.serve(ema, run)
                finally:
                    ema.to(ema_device)
                    if amp:
                        torch.cuda.empty_cache()
            if saving or step == 1 or step % t["log_every"] == 0:
                eta = round(elapsed * (t["steps"] - step) / (step - initial))
                metrics.update(step=step, loss=total.item(), lr=lr, grad_norm=norm.item())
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


def launch(c: dict, ids: list[str]) -> None:
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != c["train"]["gpus"] or torch.cuda.device_count() < world:
        raise RuntimeError(f"Select GPU T4 x{c['train']['gpus']} in Kaggle, then restart.")
    torch.cuda.set_device(rank)
    torch.backends.cuda.enable_flash_sdp(False)
    run = run_dir(c, ids)
    run.mkdir(exist_ok=True, parents=True)
    def stop(*_):
        (run / "stop").touch()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=45), device_id=torch.device("cuda", rank))
    try:
        train(c, ids, torch.device("cuda", rank), rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
