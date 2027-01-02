"""Run-local scheduling for isolated, single-device diagnostic workers."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from src.config import read_json, write_json

ARENA_PROTOCOL = 3
BW_MODES = ("repeat_graph", "accum_fresh_noise", "inner_steps", "repeat_same_noise")
PATIENCE = 5
DEFAULT_MAX_CYCLES = 10_000


def _discover_gpus() -> list[str]:
    """Return list of CUDA device identifiers usable in CUDA_VISIBLE_DEVICES."""
    import torch

    env_vis = [tok.strip() for tok in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if tok.strip()]
    count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if env_vis and len(env_vis) >= count and count > 0:
        return env_vis[:count]
    return [str(i) for i in range(count)]


def _norm_gpu_uuid(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    return s if s.startswith("GPU-") else (f"GPU-{s}" if "-" in s and len(s) >= 20 else s)


def _monitor_all(devices: list[str]) -> dict[str, float]:
    """One batched nvidia-smi query returning {device_token: gpu_util_pct}."""
    out: dict[str, float] = {}
    if not devices:
        return out
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=2, text=True, stderr=subprocess.DEVNULL,
        )
        by_id: dict[str, float] = {}
        for line in raw.splitlines():
            parts = [s.strip() for s in line.split(",")]
            if len(parts) < 3:
                continue
            idx, uuid, util = parts[0], _norm_gpu_uuid(parts[1]), parts[2]
            try:
                val = float(util)
            except ValueError:
                continue
            by_id[idx] = val
            if uuid:
                by_id[uuid] = val
        for d in devices:
            nd = _norm_gpu_uuid(d)
            if d in by_id:
                out[d] = by_id[d]
            elif nd in by_id:
                out[d] = by_id[nd]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return out


def publish_status(path, payload):
    """A disposable progress snapshot needs atomic visibility, not a disk flush per tick."""
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    try:
        os.replace(tmp, path)
    except PermissionError:
        # Shared file handles on Windows may require the normal retry path.
        write_json(path, payload)


def load_model(factory, cfg, section, device):
    """Try the locally cached snapshot for this exact model/ref before a network lookup."""
    params = cfg[section]
    name = params["model"]
    if not Path(name).is_dir():
        try:
            from huggingface_hub import snapshot_download
            path = snapshot_download(name, revision=params.get("revision"), local_files_only=True)
            local = {**cfg, section: {**params, "model": path, "revision": None}}
            if (Path(path)/"config.json").is_file():
                return factory(local, device)
        except (ImportError, OSError, ValueError, KeyError):
            pass  # Empty or partial cache. Use the configured model and revision.
    return factory(cfg, device)


def choose_photos(plan, source, data, size, count, reader):
    """Read bounded groups in seed order, preferring native resolution over upscaling."""
    from concurrent.futures import ThreadPoolExecutor

    rows = plan["rows"]
    chosen = {}
    workers = min(8, max(2, os.cpu_count() or 2)) if source is None else 1
    width = min(workers, max(count, 4)) if source is None else 1

    def decode(row):
        return reader(row, source, data, size=size)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(rows), width):
            batch = rows[i:i+width]
            items = pool.map(decode, batch) if source is None else map(decode, batch)
            for row, item in zip(batch, items):
                if not item or item[2] in chosen:
                    continue
                if len(chosen) == count:
                    replace = next((k for k, (_, old) in chosen.items() if old[3]), None)
                    if replace is None or item[3]:
                        continue
                    del chosen[replace]
                chosen[item[2]] = (row, item)
                if len(chosen) == count and all(not v[1][3] for v in chosen.values()):
                    break
            if len(chosen) == count and all(not v[1][3] for v in chosen.values()):
                break
    if len(chosen) < count:
        raise ValueError(f"Need {count} distinct usable photos. Try another dataset or seed.")
    picked = []
    root = Path(plan["root"]) if plan.get("root") else None
    metadata = None
    for (path, member, _), item in sorted(chosen.values(), key=lambda v: v[1][3]):
        if not item[1] and member < 0 and root is not None and root.is_dir() and not data.get("_skip_external_captions"):
            from src.data.labels import index_folder_captions, lookup_caption
            if metadata is None:
                metadata = index_folder_captions(root)
            if metadata:
                caption = lookup_caption(root=root, image_path=path, member=member, meta_map=metadata,
                                         use_folder_labels=False)
                item = (item[0], caption, *item[2:])
        picked.append(item)
    return picked


def order_chains_lpt(chains: list[list[dict]], cost_fn) -> list[list[dict]]:
    """Order multi-GPU work chains Longest-Processing-Time-First (LPT) to prevent tail stragglers."""
    return sorted(chains, key=lambda ch: -float(cost_fn(ch)))


def plan_groups(work, chains, workers):
    """Reserve one initial chain per GPU. All later chains are first-come, first-served."""
    if not 1 <= workers <= len(chains):
        raise ValueError("Invalid diagnostic worker count")
    for index, chain in enumerate(chains):
        name = f"task_{index}" if index < workers else f"queued_{index:04d}"
        write_json(work / (name + ".json"), chain)


def take_groups(work, task_file, cases, slot):
    if not task_file:
        yield cases
        return
    first = read_json(Path(task_file))
    if not first:
        raise ValueError("Missing initial diagnostic assignment")
    yield first
    for path in sorted(work.glob("queued_*.json")):
        claimed = work / f"claimed_{slot}_{path.name}"
        try:
            path.rename(claimed)
        except FileNotFoundError:
            continue  # Another ready GPU won this assignment.
        yield read_json(claimed)


def _publish(torch, data, path):
    tmp = path.with_suffix(".part")
    torch.save(data, tmp)
    os.replace(tmp, path)


def _fit_one(vae, fit, z, target, offset, baseline, steps):
    import torch
    try:
        code, score = fit(vae, z, target, offset, baseline, steps)
        if score > baseline:
            return code.detach(), float(score), False
        return z, float(baseline), False
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    return z, float(baseline), True


def _write_helper_pid(work: Path, pid: int) -> None:
    tmp = work / "helper.pid.tmp"
    tmp.write_text(str(int(pid)), encoding="utf-8")
    os.replace(tmp, work / "helper.pid")


def _helper_alive(work: Path) -> bool:
    if (work / "helper_failed").exists():
        return False
    pid_file = work / "helper.pid"
    if not pid_file.is_file():
        return True
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return True
    if pid <= 0:
        return True
    alive = True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        alive = False
    except PermissionError:
        alive = True
    except OSError:
        alive = False
    if alive and os.name == "posix":
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.is_file():
            try:
                raw = stat_path.read_text(encoding="utf-8", errors="ignore")
                rparen = raw.rfind(")")
                if rparen >= 0 and raw[rparen + 2 : rparen + 3] == "Z":
                    alive = False
            except OSError:
                pass
    if not alive:
        try:
            (work / "helper_failed").touch()
        except OSError:
            pass
    return alive


def refine_photos(cfg, work, status, vae, fit, z, target, offset, scores, height):
    """GPU 0 works from the front. GPU 1 can claim the tail while warming its VAE."""
    import torch
    steps = int(cfg.get("fit_steps", 12))
    fitted, fallback = list(scores), []
    waiting = {}
    if cfg.get("pool_size", 1) > 1 and steps and _helper_alive(work):
        # Keep the first photo local. The second worker never consumes a partial file.
        for i in reversed(range(1, len(scores))):
            job = work / f"refine_{height}_{i:03d}.pt"
            _publish(torch, (z[i:i+1].cpu().clone(), target[i:i+1].cpu().clone(),
                             offset, float(scores[i]), steps), job)
            waiting[i] = job

    def apply(i, result):
        code, score, oom = result
        if oom:
            fallback.append(i+1)
        elif score > scores[i]:
            z[i:i+1].copy_(code)
            fitted[i] = score

    for i, base in enumerate(scores):
        if i in waiting:
            try:
                waiting[i].unlink()
            except FileNotFoundError:
                continue
            del waiting[i]
        status(f"Refining {height}p latent for photo {i+1}/{len(scores)}")
        apply(i, _fit_one(vae, fit, z[i:i+1], target[i:i+1], offset, base, steps))
    for i, job in waiting.items():
        result = job.with_name("result_" + job.name)
        limit = time.monotonic()+180
        if not result.exists() and _helper_alive(work):
            status(f"Collecting {height}p photo {i+1} from GPU 1")
            while not result.exists() and time.monotonic() < limit and _helper_alive(work):
                time.sleep(.05)
        if result.exists():
            apply(i, torch.load(result, weights_only=True, map_location="cpu"))
        else:
            try:
                job.unlink(missing_ok=True)
            except OSError:
                pass
            status(f"Retrying {height}p photo {i+1} locally")
            apply(i, _fit_one(vae, fit, z[i:i+1], target[i:i+1], offset, scores[i], steps))
    return fitted, sorted(fallback)


def shared_inputs(cfg, work, slot, cache_file, status, prepare, save, load, make_vae, fit):
    """Keep the preparing worker and its decoder alive for the first training stage."""
    import torch

    if cache_file is None:
        return prepare(cfg, work, status)
    if slot == 0:
        try:
            cache = prepare(cfg, work, status)
            save(cache, cache_file)
            return cache
        except BaseException:
            (work/"prep_failed").touch()
            raise

    try:
        _write_helper_pid(work, os.getpid())
        status("Loading the second VAE during shared input preparation")
        vae = make_vae()
        status("Ready to help refine training photos")
        last_heartbeat = time.monotonic()
        while not cache_file.is_file():
            if (work/"prep_failed").exists():
                raise RuntimeError("Shared preparation failed on GPU 0")
            if time.monotonic() - last_heartbeat > 10:
                status("Waiting for shared inputs", heartbeat=int(time.monotonic()))
                last_heartbeat = time.monotonic()
            jobs = sorted(work.glob("refine_*.pt"), reverse=True)
            if not jobs:
                time.sleep(.08)
                continue
            for job in jobs:
                claimed = job.with_name("helper_" + job.name)
                try:
                    job.rename(claimed)
                except FileNotFoundError:
                    continue
                _, height, index = job.stem.split("_")
                status(f"Refining {height}p latent for photo {int(index)+1}")
                z, target, offset, baseline, steps = torch.load(claimed, map_location="cuda:0", weights_only=True)
                code, score, oom = _fit_one(vae, fit, z, target, offset, baseline, steps)
                _publish(torch, (code.detach().cpu(), score, oom), job.with_name("result_"+job.name))
                del z, target, code
        status("Loading shared inputs")
        return load(cfg, cache_file, vae=vae)
    except BaseException:
        (work/"helper_failed").touch()
        raise
