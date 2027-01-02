"""Complete Kaggle 2x T4 GPU, Pipeline, Research Methods & Generation Benchmark Suite.

Presets (selectable from the UI "Test" tab or CLI `--preset`):
  - fidelity     : Parallel resolution groups, 1 then 2 images, training cycles and time to 90% pixel CQI
  - all          : Full Kaggle T4 x2 Suite (resources + 2-GPU NCCL/DDP + pipeline + research + generation + charts)
  - gpu_pipeline : 2x T4 GPU, NCCL/DDP (no_sync vs sync), /dev/shm, DataLoader sweep, paths & connection
  - research     : Head-to-head showdown of SC-HFR architectures, optimizers, offload, EMA-K, schedules
  - generation   : Image generation speed & quality (Euler/Heun/AB2/AM2-PC vs RK4, CFG/Rescale/Interval, SD-VAE vs TAESD, K4)
  - quick        : Fast health check (~15-30s)

Outputs packaged inside `out_dir/bundle.zip`:
  report.json, summary.md, test_runner.log, server_logs_tail.log, gpu_nvidia_smi.txt,
  env_versions.json, config_snapshot.json, plus chart_*.png and gen_comparison_grid.png.
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.metadata
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.train.diagnostic_pool import BW_MODES
from src.config import (
    image_wh,
    latent_hw,
    ROOT,
    core_plan,
    is_kaggle,
    load_config,
    read_json,
    resolve_output_dir,
    resolve_scratch,
    worker_cpu_count,
    worker_env,
    write_json,
)

PRESETS: dict[str, dict[str, Any]] = {
    "backward_test": {
        "label": "1× vs X× Backward Pass Test",
        "desc": "Compare 1× and X× backward passes at 640×360. By default both use one loss per microbatch and one averaged update per cycle.",
        "mode": "full", "include_ddp": False, "include_gpu_bench": False,
        "include_pipeline": False, "include_compile": False,
        "include_research": False, "include_generation": False,
    },
    "arch_arena": {
        "label": "360p Neural Network Arena (≤ 5 GB)",
        "desc": "Compares 4 from-scratch architectures (NN1 T4-DiT, NN2 DDT-Asym, NN3 Sana-LinearConv, NN4 U-MemDiT) at 640×360 with Fixed SC-HFR, AM2-PC & 5 GB scaling blueprint.",
        "mode": "full", "include_ddp": False, "include_gpu_bench": False,
        "include_pipeline": False, "include_compile": False,
        "include_research": False, "include_generation": False,
    },
    "fidelity": {
        "label": "Time to 90% fidelity",
        "desc": "Fixed SC-HFR at each target resolution with one photo and then two photos, using up to two GPUs.",
        "mode": "full", "include_ddp": False, "include_gpu_bench": False,
        "include_pipeline": False, "include_compile": False,
        "include_research": False, "include_generation": False,
    },
    "all": {
        "label": "All-in-One Kaggle T4×2 Suite",
        "desc": "Runs everything: hardware, 2-GPU NCCL/DDP, data pipeline, SC-HFR architecture and optimizer benchmarks, image generation samplers/decoders, comparison charts & downloadable ZIP.",
        "mode": "full",
        "include_ddp": True,
        "include_gpu_bench": True,
        "include_pipeline": True,
        "include_compile": False,
        "include_research": True,
        "include_generation": True,
    },
    "gpu_pipeline": {
        "label": "2× T4 GPU & Pipeline Connection",
        "desc": "Hardware, P2P, FP16/FP32 TFLOPS, /dev/shm, disk I/O, 2-GPU NCCL/DDP (no_sync overlap + bandwidth), DataLoader num_workers sweep, dataset/ShardStore read & connection check.",
        "mode": "full",
        "include_ddp": True,
        "include_gpu_bench": True,
        "include_pipeline": True,
        "include_compile": False,
        "include_research": False,
        "include_generation": False,
    },
    "research": {
        "label": "Architecture and optimizer benchmarks",
        "desc": "Compare architecture, optimizer and memory settings using Fixed SC-HFR.",
        "mode": "full",
        "include_ddp": False,
        "include_gpu_bench": True,
        "include_pipeline": False,
        "include_compile": False,
        "include_research": True,
        "include_generation": False,
    },
    "generation": {
        "label": "Image Generation Speed & Quality",
        "desc": "Benchmarks Euler, Heun, AB2 & AM2-PC across step counts vs RK4 reference (PSNR + L-CQI + ms/img), CFG/Rescale-CFG/Interval/K1 bypass, SD-VAE vs TAESD decode, and K4 flip delta.",
        "mode": "full",
        "include_ddp": False,
        "include_gpu_bench": False,
        "include_pipeline": False,
        "include_compile": False,
        "include_research": False,
        "include_generation": True,
    },
    "quick": {
        "label": "Quick Health Check",
        "desc": "Fast sanity check: versions, RAM, /dev/shm, disk, nvidia-smi, Muon split, SC-HFR oracle, calibration snapshot, paths, DataLoader IPC, HF Hub/secrets status & log scan.",
        "mode": "quick",
        "include_ddp": False,
        "include_gpu_bench": False,
        "include_pipeline": True,
        "include_compile": False,
        "include_research": False,
        "include_generation": False,
    },
}

_SAFE_ENV_KEYS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "PYTORCH_CUDA_ALLOC_CONF", "CUDA_VISIBLE_DEVICES", "NCCL_DEBUG", "NCCL_P2P_DISABLE",
    "NCCL_IB_DISABLE", "TORCH_NCCL_ASYNC_ERROR_HANDLING", "TORCH_NCCL_BLOCKING_WAIT",
    "TORCH_DISTRIBUTED_DEBUG", "TOKENIZERS_PARALLELISM", "HF_HUB_OFFLINE",
    "TMPDIR", "LAB_ISOLATE_CTRL_CORE", "LAB_V2_GPU_COUNT",
    "KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_CONTAINER_NAME",
)
_SECRET_ENV_RE = re.compile(r"(TOKEN|KEY|SECRET|PASSWORD|PASSWD|PWD|CRED|EMAIL|WEBHOOK|AUTH|COOKIE|JWT|PRIVATE)", re.I)
_NON_SECRET_ENV_KEYS = {"TOKENIZERS_PARALLELISM", "TORCH_NCCL_ASYNC_ERROR_HANDLING", "PWD", "OLDPWD"}
_NON_SECRET_SHORT_VALS = {"true", "false", "none", "null", "0", "1", "yes", "no", "auto", "off", "on"}
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"(?:https?|wss?)://\S+", re.I)
_ERROR_LINE_RE = re.compile(
    r"(traceback|runtimeerror|outofmemoryerror|cuda out of memory|\bnccl error|\btimeout\b|\bkilled\b|"
    r"bus error|sigsegv|sigterm|sigkill|\berror:|exception:|\bassertionerror|\bfailed\b(?!\s*=\s*0)|\bnan\b|\binf\b)",
    re.I,
)


def _collect_secret_values() -> tuple[str, ...]:
    vals: list[str] = []
    try:
        from src.control.secrets_scanner import manual_secret_values
        vals.extend(manual_secret_values())
    except Exception:
        pass
    for k, v in os.environ.items():
        if k in _NON_SECRET_ENV_KEYS:
            continue
        if v and len(v) >= 3 and _SECRET_ENV_RE.search(k) and v.strip().lower() not in _NON_SECRET_SHORT_VALS:
            vals.append(v)
    return tuple(dict.fromkeys(vals))


def scrub_diag(text: str, extra: tuple[str, ...] = (), *, max_len: int = 4096) -> str:
    """Scrub secrets, emails, tokens, passwords & URLs while preserving traceback tails."""
    s = str(text or "")
    vals = list(extra) if extra else list(_collect_secret_values())
    if extra:
        vals.extend(_collect_secret_values())
    # Deduplicate & replace longest first so substrings cannot leave partial suffixes.
    for val in sorted(dict.fromkeys(v for v in vals if v and len(v) >= 3 and v.strip().lower() not in _NON_SECRET_SHORT_VALS), key=len, reverse=True):
        s = s.replace(val, "[REDACTED]")
    s = re.sub(r"hf_[A-Za-z0-9_-]{8,}", "[REDACTED]", s)
    s = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED]", s)
    s = re.sub(r"/k/[^/\s]+/[^/\s]+/", "/k/[ID]/[TOKEN]/", s)
    s = re.sub(r"([?&](?:token|sig|signature|api[_-]?key)=)[^&\s]+", r"\1[REDACTED]", s, flags=re.I)
    s = re.sub(r"(?i)\b(bearer|basic)\s+[^\s,;\"'}]+", r"\1 [REDACTED]", s)
    s = re.sub(
        r"(?i)(authorization|set-cookie|cookie)(\\?[\"']?\s*[:=]\s*\\?[\"']?(?:(?:bearer|basic)\s+)?)[^,\n;\"'}]+",
        r"\1\2[REDACTED]",
        s,
    )
    s = re.sub(
        r"(?i)(?<!eos_)(?<!bos_)(?<!pad_)(?<!unk_)(token|api[_-]?key|access[_-]?key|kaggle[_-]?key|hf[_-]?token|password|passwd|pwd|secret|\bsid)(\\?[\"']?\s*[:=]\s*)(\\[\"'](?:(?!\\?[\"']).)+\\[\"']|\"[^\"]+\"|'[^']+'|[^\s,;\"'}]+)",
        r"\1\2[REDACTED]",
        s,
    )
    s = _EMAIL_RE.sub("[EMAIL]", s)
    s = _URL_RE.sub("[URL]", s)
    if len(s) > max_len:
        # Keep the tail on tracebacks so the actual exception type/message is never sliced off!
        if "Traceback" in s or "Error:" in s or "Exception:" in s:
            head = max(120, max_len // 4)
            tail = max_len - head - 22
            s = s[:head] + "\n...[truncated]...\n" + s[-tail:]
        else:
            s = s[: max_len - 20] + " ...[truncated]"
    return s


def _scrub_obj(val: Any) -> Any:
    if isinstance(val, str):
        return scrub_diag(val)
    if isinstance(val, dict):
        return {k: _scrub_obj(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_scrub_obj(v) for v in val]
    return val


def _sanitize_config(cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for section in ("data", "model", "caption", "text", "vae", "dino", "train", "sample", "score", "server", "session"):
        if isinstance(cfg.get(section), dict):
            out[section] = _scrub_obj(copy.deepcopy(cfg[section]))
    st = cfg.get("storage") or {}
    if isinstance(st, dict):
        out["storage"] = _scrub_obj({
            k: st.get(k)
            for k in ("backup", "hf_keep_versions", "hf_archive_logs", "hf_archive_graphs")
            if k in st
        })
    out["tiny"] = bool(cfg.get("tiny"))
    out["project_id"] = _scrub_obj(cfg.get("project_id"))
    return out


def _pkg_version(mod_name: str) -> str:
    try:
        # A version inventory must not initialize ML runtimes or import their plugins.
        package = {"PIL": "Pillow", "yaml": "PyYAML"}.get(mod_name, mod_name)
        return importlib.metadata.version(package)
    except Exception as exc:
        return f"unavailable ({type(exc).__name__})"


def _read_ram_info() -> dict[str, Any]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        return {
            "total_gib": round(vm.total / 2**30, 2),
            "available_gib": round(vm.available / 2**30, 2),
            "used_pct": round(float(vm.percent), 1),
            "swap_total_gib": round(sw.total / 2**30, 2),
            "swap_used_gib": round(sw.used / 2**30, 2),
        }
    except Exception:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        parsed: dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    parsed[parts[0].rstrip(":")] = int(parts[1]) * 1024
            if "MemTotal" in parsed:
                total = parsed["MemTotal"]
                avail = parsed.get("MemAvailable", parsed.get("MemFree", 0))
                return {
                    "total_gib": round(total / 2**30, 2),
                    "available_gib": round(avail / 2**30, 2),
                    "used_pct": round(100.0 * (total - avail) / max(1, total), 1),
                }
        except OSError:
            pass
    return {}


def _disk_info(path: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    probe = path if path.exists() else path.parent
    try:
        u = shutil.disk_usage(probe)
        res.update(
            total_gib=round(u.total / 2**30, 2),
            used_gib=round(u.used / 2**30, 2),
            free_gib=round(u.free / 2**30, 2),
            free_pct=round(100.0 * u.free / max(1, u.total), 1),
        )
    except OSError as exc:
        res["error"] = type(exc).__name__
    return res


def _disk_rw_bench(directory: Path, size_mib: int) -> dict[str, Any]:
    res: dict[str, Any] = {"path": str(directory), "size_mib": size_mib, "writable": False}
    if not directory.is_dir():
        res["error"] = "directory does not exist"
        return res
    tmp_path = directory / f".diag_io_{os.getpid()}_{time.time_ns()}.bin"
    payload = os.urandom(1024 * 1024)
    try:
        t0 = time.perf_counter()
        with tmp_path.open("wb") as fh:
            for _ in range(size_mib):
                fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        t_write = max(1e-6, time.perf_counter() - t0)
        t1 = time.perf_counter()
        total = 0
        with tmp_path.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
        t_read = max(1e-6, time.perf_counter() - t1)
        res.update(
            writable=True,
            write_mb_s=round(size_mib / t_write, 1),
            read_mb_s=round((total / (1024 * 1024)) / t_read, 1),
            write_s=round(t_write, 3),
            read_s=round(t_read, 3),
        )
    except OSError as exc:
        res["error"] = scrub_diag(f"{type(exc).__name__}: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)
    return res


def _run_nvidia_smi(secrets: tuple[str, ...]) -> tuple[str, list[dict[str, Any]]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "nvidia-smi not found on PATH (CPU-only host or driver missing).\n", []
    full_txt = ""
    rows: list[dict[str, Any]] = []
    try:
        q = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free,"
                "utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,"
                "pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3,
        )
        if q.returncode == 0:
            header = "index,name,driver,total MiB,used MiB,free MiB,GPU %,memory %,temperature C,power W,limit W,PCIe generation,width"
            full_txt = header + "\n" + scrub_diag(q.stdout or "", secrets, max_len=24000)
            for line in (q.stdout or "").splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 13:
                    rows.append({
                        "index": parts[0], "name": parts[1], "driver": parts[2],
                        "mem_total_mib": parts[3], "mem_used_mib": parts[4], "mem_free_mib": parts[5],
                        "gpu_util_pct": parts[6], "mem_util_pct": parts[7], "temp_c": parts[8],
                        "power_draw_w": parts[9], "power_limit_w": parts[10],
                        "pcie_gen": parts[11], "pcie_width": parts[12],
                    })
        else:
            full_txt = scrub_diag(q.stderr or "GPU inventory unavailable", secrets)
    except (OSError, subprocess.TimeoutExpired) as exc:
        full_txt = f"GPU inventory unavailable: {type(exc).__name__}"
    return full_txt, rows


def _kill_proc_quiet(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


FIDELITY_MINUTES = (0, 5, 10, 20, 60)
FIDELITY_INTERVALS = (1, 10, 20, 25, 50, 100, 200)
FIDELITY_PROTOCOL = 3
ARENA_SCALES = ("screen", "medium", "large", "max_5gb")
ARENA_MINUTES = (0, 1, 2, 4, 6, 10, 20, 60)
ARENA_INTERVALS = (1, 10, 25, 50, 100, 200)
ARENA_STEPS = (4, 8, 16)
ARENA_PHOTOS = (2, 4, 10)
ARENA_DEFAULT_ARCHS = ("nn1_dit", "nn2_ddt", "nn3_sana", "nn4_umem")
BW_INTERVALS = (1, 10, 25, 50, 100, 200)
BW_MINUTES = (0, 5, 10, 20, 60)


@dataclass
class DiagOptions:
    preset: str = "all"
    mode: str = "full"                # "quick" | "full"
    include_ddp: bool = True
    include_gpu_bench: bool = True
    include_pipeline: bool = True
    include_compile: bool = True
    include_research: bool = True
    include_generation: bool = True
    auto_resume: bool = False
    trial_seed: int = 42
    fidelity_minutes: int = 60
    fidelity_every: int = 100
    fidelity_160: bool = True
    fidelity_continue: bool = True
    arena_scale: str = "screen"
    arena_minutes: int = 0
    arena_every: int = 100
    arena_steps: int = 8
    arena_photos: int = 10
    arena_continue: bool = True
    arena_until_plateau: bool = True
    arena_archs: tuple[str, ...] = ARENA_DEFAULT_ARCHS
    bw_arch: str = "nn1_dit"
    bw_scale: str = "screen"
    bw_passes: int = 10
    bw_mode: str = "repeat_graph"
    bw_photos: int = 10
    bw_target_cqi: float = 70.0
    bw_every: int = 50
    bw_max_cycles: int = 5000
    bw_minutes: int = 0


def options_from_preset(preset: str, overrides: dict[str, Any] | None = None) -> DiagOptions:
    p = str(preset or "all").lower()
    if p not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose one of: {list(PRESETS)}.")
    base = {k: v for k, v in PRESETS[p].items() if k not in ("label", "desc")}
    raw = dict(overrides or {})
    if p == "backward_test":
        arch = str(raw.get("bw_arch", DiagOptions.bw_arch))
        scale = str(raw.get("bw_scale", DiagOptions.bw_scale))
        passes = raw.get("bw_passes", DiagOptions.bw_passes)
        bw_mode = str(raw.get("bw_mode", DiagOptions.bw_mode))
        photos = raw.get("bw_photos", DiagOptions.bw_photos)
        target_cqi = raw.get("bw_target_cqi", DiagOptions.bw_target_cqi)
        every = raw.get("bw_every", DiagOptions.bw_every)
        max_cycles = raw.get("bw_max_cycles", DiagOptions.bw_max_cycles)
        minutes = raw.get("bw_minutes", DiagOptions.bw_minutes)
        steps = raw.get("arena_steps", DiagOptions.arena_steps)
        seed = raw.get("trial_seed", 42)
        if (arch not in ARENA_DEFAULT_ARCHS or scale not in ARENA_SCALES
                or type(passes) is not int or not 2 <= passes <= 32
                or bw_mode not in BW_MODES
                or type(photos) is not int or not 1 <= photos <= 20
                or not isinstance(target_cqi, (int, float)) or isinstance(target_cqi, bool) or not 40.0 <= float(target_cqi) <= 95.0
                or type(every) is not int or every not in BW_INTERVALS
                or type(max_cycles) is not int or not 100 <= max_cycles <= 20000
                or type(minutes) is not int or minutes not in BW_MINUTES
                or type(steps) is not int or steps not in ARENA_STEPS
                or type(seed) is not int or not 0 <= seed <= 2147483647):
            raise ValueError("Invalid backward-pass test options.")
        return DiagOptions(
            preset=p, **base, trial_seed=seed, arena_steps=steps,
            bw_arch=arch, bw_scale=scale, bw_passes=passes, bw_mode=bw_mode,
            bw_photos=photos, bw_target_cqi=float(target_cqi), bw_every=every,
            bw_max_cycles=max_cycles, bw_minutes=minutes,
            auto_resume=bool(raw.get("auto_resume")),
        )
    if p == "arch_arena":
        scale = str(raw.get("arena_scale", DiagOptions.arena_scale))
        minutes = raw.get("arena_minutes", DiagOptions.arena_minutes)
        every = raw.get("arena_every", DiagOptions.arena_every)
        steps = raw.get("arena_steps", DiagOptions.arena_steps)
        photos = raw.get("arena_photos", DiagOptions.arena_photos)
        seed = raw.get("trial_seed", 42)
        raw_archs = raw.get("arena_archs")
        if raw_archs is None:
            archs = ARENA_DEFAULT_ARCHS
        else:
            archs = tuple(dict.fromkeys(str(a) for a in raw_archs if str(a) in ARENA_DEFAULT_ARCHS))
        if (scale not in ARENA_SCALES or type(minutes) is not int or minutes not in ARENA_MINUTES
                or type(every) is not int or every not in ARENA_INTERVALS
                or type(steps) is not int or steps not in ARENA_STEPS
                or type(photos) is not int or photos not in ARENA_PHOTOS
                or type(seed) is not int or not 0 <= seed <= 2147483647 or not archs):
            raise ValueError("Invalid Neural Network Arena options.")
        return DiagOptions(
            preset=p, **base, trial_seed=seed,
            arena_scale=scale, arena_minutes=minutes, arena_every=every,
            arena_steps=steps, arena_photos=photos,
            arena_continue=bool(raw.get("arena_continue", True)),
            arena_until_plateau=bool(raw.get("arena_until_plateau", True)),
            arena_archs=archs,
            auto_resume=bool(raw.get("auto_resume")),
        )
    if p == "fidelity":
        minutes = raw.get("fidelity_minutes", DiagOptions.fidelity_minutes)
        every, seed = raw.get("fidelity_every", DiagOptions.fidelity_every), raw.get("trial_seed", 42)
        if (type(minutes) is not int or minutes not in FIDELITY_MINUTES or type(every) is not int
                or every not in FIDELITY_INTERVALS or type(seed) is not int or not 0 <= seed <= 2147483647):
            raise ValueError("Invalid fidelity budget, evaluation interval or seed.")
        return DiagOptions(preset=p, **base, trial_seed=seed, fidelity_minutes=minutes, fidelity_every=every,
                           fidelity_160=bool(raw.get("fidelity_160", True)),
                           fidelity_continue=bool(raw.get("fidelity_continue", True)),
                           auto_resume=bool(raw.get("auto_resume")))
    for k in ("mode", "include_ddp", "include_gpu_bench", "include_pipeline", "include_compile", "include_research", "include_generation", "auto_resume"):
        if k in raw and raw[k] is not None:
            base[k] = raw[k]
    if base["mode"] not in ("quick", "full"):
        raise ValueError("mode must be 'quick' or 'full'.")
    return DiagOptions(
        preset=p,
        mode=str(base["mode"]),
        include_ddp=bool(base["include_ddp"]),
        include_gpu_bench=bool(base["include_gpu_bench"]),
        include_pipeline=bool(base["include_pipeline"]),
        include_compile=bool(base["include_compile"]),
        include_research=bool(base["include_research"]),
        include_generation=bool(base["include_generation"]),
        auto_resume=bool(base.get("auto_resume", False)),
    )


class _DiagRunner:
    def __init__(
        self,
        cfg: dict[str, Any],
        out_dir: Path,
        *,
        run_id: str,
        options: DiagOptions,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        context: dict[str, Any] | None = None,
    ):
        self.cfg = copy.deepcopy(cfg)
        self.out_dir = out_dir
        self.run_id = run_id
        self.options = options
        self.cancel = cancel_event or threading.Event()
        self.fidelity_advance: Callable[[str], None] | None = None
        self.progress_cb = progress_cb
        self.context = context or {}
        self.secrets = _collect_secret_values()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "test_runner.log"
        self.logs: list[str] = []
        self._log_lock = threading.Lock()
        self.checks: list[dict[str, Any]] = []
        self.telemetry: dict[str, Any] = {}
        self.rankings: dict[str, Any] = {}
        self.charts_saved: list[str] = []
        self.extra_files: list[str] = []
        self.active_proc: subprocess.Popen | None = None
        self.active_procs: list[subprocess.Popen] = []
        self.total_steps = 15
        self.done_steps = 0
        self.current_check = "initializing"
        self.phase = "initializing"
        self.started_at = time.time()
        self._resolved_data_dir: Path | None = None
        self._resolved_train_dir: Path | None = None
        self._resolved_local_datasets: list[str] = []

    def _emit_progress(self) -> None:
        if not self.progress_cb:
            return
        with self._log_lock:
            tail = list(self.logs[-160:])
        self.progress_cb({
            "phase": self.phase,
            "current_check": self.current_check,
            "done": self.done_steps,
            "total": self.total_steps,
            "checks": list(self.checks),
            "logs": tail,
            "rankings": copy.deepcopy(self.rankings),
            "fidelity": copy.deepcopy(self.telemetry.get("fidelity")),
            "arch_arena": copy.deepcopy(self.telemetry.get("arch_arena")),
            "charts": list(self.charts_saved),
        })

    def log(self, msg: str) -> None:
        safe = scrub_diag(msg, self.secrets)
        line = f"{time.strftime('%H:%M:%S')}  {safe}"
        with self._log_lock:
            self.logs.append(line)
            if len(self.logs) > 6000:
                self.logs = self.logs[-6000:]
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def add_check(
        self, category: str, name: str, status: str, detail: str,
        *, elapsed_s: float | None = None, data: dict[str, Any] | None = None,
    ) -> None:
        entry = {
            "category": category,
            "name": name,
            "status": status,
            "detail": scrub_diag(detail, self.secrets, max_len=1200),
            "elapsed_s": round(elapsed_s, 3) if elapsed_s is not None else None,
        }
        if data:
            entry["data"] = data
        self.checks.append(entry)
        self.log(
            f"[{status}] {category} / {name}: {entry['detail']}"
            + (f" ({entry['elapsed_s']:.2f}s)" if entry["elapsed_s"] is not None else "")
        )

    def _step(self, phase: str, name: str, fn: Callable[[], None]) -> None:
        if self.cancel.is_set():
            self.add_check(phase, name, "SKIP", "Cancelled by user.")
            self.done_steps += 1
            self._emit_progress()
            return
        self.phase = phase
        self.current_check = name
        self._emit_progress()
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as exc:
            dt = time.perf_counter() - t0
            self.log(f"[EXCEPTION] {phase} / {name}:\n{traceback.format_exc()}")
            self.add_check(phase, name, "FAIL", f"{type(exc).__name__}: {exc}", elapsed_s=dt)
        finally:
            self.done_steps += 1
            self._emit_progress()

    # ------------------------------------------------------------------
    # Resources & GPU
    # ------------------------------------------------------------------
    def _check_env_and_resources(self) -> None:
        import torch
        t0 = time.perf_counter()
        env_safe = {k: os.environ.get(k) for k in _SAFE_ENV_KEYS if k in os.environ}
        versions: dict[str, Any] = {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "is_kaggle": is_kaggle(),
            "torch": torch.__version__,
            "cuda_compiled": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "nccl_available": bool(torch.distributed.is_nccl_available()),
            "gloo_available": bool(torch.distributed.is_gloo_available()),
            "muon_available": bool(hasattr(torch.optim, "Muon")),
            "packages": {
                p: _pkg_version(p)
                for p in (
                    "numpy", "PIL", "safetensors", "transformers", "diffusers",
                    "accelerate", "timm", "einops", "scipy", "matplotlib", "httpx", "fastapi", "uvicorn", "yaml", "psutil",
                )
            },
            "env_allowlist": env_safe,
            "core_plan": core_plan(),
            "worker_cpu_count": worker_cpu_count(),
            "ram": _read_ram_info(),
        }
        try:
            if hasattr(torch.cuda, "nccl"):
                versions["nccl_version"] = str(torch.cuda.nccl.version())
        except Exception:
            pass
        if hasattr(os, "sched_getaffinity"):
            try:
                versions["cpu_affinity"] = sorted(os.sched_getaffinity(0))
            except OSError:
                pass
        if os.name == "posix":
            try:
                import resource
                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
                versions["rlimit_nofile"] = {"soft": soft, "hard": hard}
            except Exception:
                pass
        write_json(self.out_dir / "env_versions.json", versions)
        write_json(self.out_dir / "config_snapshot.json", _sanitize_config(self.cfg))
        self.telemetry["env"] = versions
        ram = versions["ram"]
        ram_txt = f"{ram.get('available_gib', '?')}/{ram.get('total_gib', '?')} GiB RAM free" if ram else "RAM n/a"
        self.add_check(
            "resources", "Runtime & Versions", "PASS",
            f"Python {versions['python']}, PyTorch {versions['torch']}, CUDA {versions['cuda_compiled'] or 'none'}, "
            f"GPUs={versions['cuda_device_count']}, NCCL={versions['nccl_available']}, Muon={versions['muon_available']}, "
            f"CPUs={os.cpu_count()} ({versions['core_plan'].get('label', 'shared')}), {ram_txt}",
            elapsed_s=time.perf_counter() - t0, data={"env": versions},
        )

    def _check_shm_and_disk_io(self) -> None:
        t0 = time.perf_counter()
        shm_path = Path("/dev/shm")
        if os.name == "posix" and shm_path.is_dir():
            shm_info = _disk_info(shm_path)
            shm_free_mib = round(float(shm_info.get("free_gib", 0.0)) * 1024.0, 1)
            io_probe = _disk_rw_bench(shm_path, 4) if shm_free_mib >= 32 else {"writable": False, "error": "too small"}
            shm_info["io_probe"] = io_probe
            self.telemetry["shm"] = shm_info
            self.add_check(
                "resources", "/dev/shm Shared Memory",
                "PASS" if (shm_free_mib >= 256 and io_probe.get("writable")) else ("WARN" if io_probe.get("writable") else "FAIL"),
                f"{shm_free_mib} MiB free / {shm_info.get('total_gib', '?')} GiB total"
                + (f", 4 MiB w={io_probe.get('write_mb_s')} r={io_probe.get('read_mb_s')} MB/s" if io_probe.get("writable") else f", err={io_probe.get('error')}"),
                data=shm_info,
            )
        else:
            self.add_check("resources", "/dev/shm Shared Memory", "SKIP", "Non-POSIX host (Windows); Linux /dev/shm IPC is not yet verified.")

        scratch = resolve_scratch(self.cfg)
        out_dir = resolve_output_dir(self.cfg)
        size_mib = 8 if (self.options.mode == "quick" or self.cfg.get("tiny")) else 32
        disks, seen = [], set()
        for label, p in (("scratch", scratch), ("output", out_dir), ("kaggle_temp", Path("/kaggle/temp")), ("kaggle_working", Path("/kaggle/working"))):
            if label.startswith("kaggle_") and not p.exists():
                continue
            rp = str(p.resolve()) if p.exists() else str(p)
            if rp in seen:
                continue
            seen.add(rp)
            d = _disk_info(p)
            d["label"] = label
            if p.is_dir():
                d["io_bench"] = _disk_rw_bench(p, size_mib if float(d.get("free_gib", 0.0)) > 0.5 else 2)
            disks.append(d)
        self.telemetry["disks"] = disks
        parts, status = [], "PASS"
        for d in disks:
            io = d.get("io_bench") or {}
            io_txt = f" w={io.get('write_mb_s')} r={io.get('read_mb_s')} MB/s" if io.get("writable") else ""
            parts.append(f"{d['label']}: {d.get('free_gib', '?')} GiB free{io_txt}")
            if isinstance(d.get("free_gib"), (int, float)) and d["free_gib"] < 2.0:
                status = "WARN"
            if d.get("io_bench") and not io.get("writable"):
                status = "FAIL"
        self.add_check("resources", "Disk Space & I/O Speed", status, " | ".join(parts), elapsed_s=time.perf_counter() - t0, data={"disks": disks})

    def _check_gpus_and_bench(self) -> None:
        import torch
        t0 = time.perf_counter()
        smi_txt, smi_rows = _run_nvidia_smi(self.secrets)
        (self.out_dir / "gpu_nvidia_smi.txt").write_text(smi_txt, encoding="utf-8")
        self.telemetry["nvidia_smi_rows"] = smi_rows
        if not torch.cuda.is_available():
            self.telemetry["gpus"] = []
            self.add_check("gpus", "CUDA GPUs & nvidia-smi", "SKIP", "CUDA not available (CPU-only). Kaggle T4 x2 metrics are not yet verified.", elapsed_s=time.perf_counter() - t0)
            return

        count = int(torch.cuda.device_count())
        gpu_infos, p2p = [], []
        def device_info(i):
            props = torch.cuda.get_device_properties(i)
            free_b, total_b = torch.cuda.mem_get_info(i)
            g = {
                "index": i, "name": props.name, "compute_capability": f"{props.major}.{props.minor}",
                "sm_count": int(props.multi_processor_count),
                "total_gib": round(total_b / 2**30, 2), "free_gib": round(free_b / 2**30, 2),
                "used_gib": round((total_b - free_b) / 2**30, 2),
                "bf16_supported": bool(props.major >= 8 or (i == 0 and torch.cuda.is_bf16_supported())),
            }
            if self.options.include_gpu_bench and not self.cancel.is_set():
                try:
                    dev = torch.device("cuda", i)
                    torch.cuda.set_device(i)
                    n = 2048 if self.options.mode == "quick" else 4096
                    reps = 5 if self.options.mode == "quick" else 12
                    a16 = torch.randn((n, n), device=dev, dtype=torch.float16)
                    b16 = torch.randn((n, n), device=dev, dtype=torch.float16)
                    for _ in range(3):
                        _ = a16 @ b16
                    torch.cuda.synchronize(i)
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(reps):
                        _ = a16 @ b16
                    e1.record()
                    torch.cuda.synchronize(i)
                    g["fp16_tflops"] = round((2.0 * n**3 / (max(1e-6, e0.elapsed_time(e1) / reps) / 1e3)) / 1e12, 2)
                    del a16, b16
                    n32 = 2048
                    a32 = torch.randn((n32, n32), device=dev, dtype=torch.float32)
                    b32 = torch.randn((n32, n32), device=dev, dtype=torch.float32)
                    for _ in range(2):
                        _ = a32 @ b32
                    torch.cuda.synchronize(i)
                    e0.record()
                    for _ in range(reps):
                        _ = a32 @ b32
                    e1.record()
                    torch.cuda.synchronize(i)
                    g["fp32_tflops"] = round((2.0 * n32**3 / (max(1e-6, e0.elapsed_time(e1) / reps) / 1e3)) / 1e12, 2)
                    del a32, b32
                    sz = 16 * 1024 * 1024
                    src_t = torch.empty(sz, device=dev, dtype=torch.float32)
                    dst_t = torch.empty(sz, device=dev, dtype=torch.float32)
                    dst_t.copy_(src_t)
                    torch.cuda.synchronize(i)
                    e0.record()
                    for _ in range(10):
                        dst_t.copy_(src_t)
                    e1.record()
                    torch.cuda.synchronize(i)
                    g["vram_copy_gb_s"] = round(((2 * sz * 4) / (max(1e-6, e0.elapsed_time(e1) / 10.0) / 1e3)) / 1e9, 1)
                    del src_t, dst_t
                except Exception as exc:
                    g["bench_error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    torch.cuda.empty_cache()
            return g

        if count > 1 and self.options.include_gpu_bench:
            # CUDA device selection and timing events are local to each benchmark thread.
            with ThreadPoolExecutor(max_workers=min(count, 2)) as pool:
                gpu_infos = list(pool.map(device_info, range(count)))
        else:
            gpu_infos = [device_info(i) for i in range(count)]
        if count >= 1:
            torch.cuda.set_device(0)
        # Simultaneous dual-T4 FP16 GEMM stress + GPU0->GPU1 copy check when >= 2 GPUs exist.
        dual_stress = None
        if count >= 2 and self.options.include_gpu_bench and not self.cancel.is_set():
            try:
                ns, s_reps = (2048, 8) if self.options.mode == "quick" else (4096, 16)
                as_ = [torch.randn((ns, ns), device=torch.device("cuda", k), dtype=torch.float16) for k in (0, 1)]
                bs_ = [torch.randn((ns, ns), device=torch.device("cuda", k), dtype=torch.float16) for k in (0, 1)]
                for k in (0, 1):
                    _ = as_[k] @ bs_[k]
                torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                ts = time.perf_counter()
                for _ in range(s_reps):
                    for k in (0, 1):
                        _ = as_[k] @ bs_[k]
                torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                dt_s = max(1e-6, time.perf_counter() - ts)
                dual_tf = round((2.0 * 2.0 * ns**3 * s_reps / dt_s) / 1e12, 2)
                del as_, bs_
                p_src = torch.empty(16 * 1024 * 1024, device="cuda:0", dtype=torch.float32)
                p_dst = torch.empty_like(p_src, device="cuda:1")
                p_dst.copy_(p_src)
                torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                tp = time.perf_counter()
                for _ in range(5):
                    p_dst.copy_(p_src)
                torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                peer_gb = round(((5 * p_src.numel() * 4) / max(1e-6, time.perf_counter() - tp)) / 1e9, 2)
                del p_src, p_dst
                has_p2p = bool(torch.cuda.can_device_access_peer(0, 1)) if hasattr(torch.cuda, "can_device_access_peer") else False
                dual_stress = {
                    "combined_fp16_tflops": dual_tf,
                    "p2p_0to1_gb_s": peer_gb,
                    "copy_0to1_mode": "p2p" if has_p2p else "host-staged",
                }
            except Exception as exc:
                dual_stress = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                for k in (0, 1):
                    with torch.cuda.device(k):
                        torch.cuda.empty_cache()
        for i in range(count):
            for j in range(count):
                if i != j:
                    try:
                        can = bool(torch.cuda.can_device_access_peer(i, j))
                    except Exception:
                        can = False
                    p2p.append({"src": i, "dst": j, "p2p": can})
        self.telemetry["gpus"] = gpu_infos
        self.telemetry["gpu_p2p"] = p2p
        if dual_stress:
            self.telemetry["dual_gpu_stress"] = dual_stress
        bench_errs = [g["bench_error"] for g in gpu_infos if g.get("bench_error")]
        desc = [
            f"GPU{g['index']}: {g['name']} cc={g['compute_capability']} {g['free_gib']}/{g['total_gib']} GiB free"
            + (f", FP16={g['fp16_tflops']} TF, FP32={g['fp32_tflops']} TF, BW={g.get('vram_copy_gb_s')} GB/s" if "fp16_tflops" in g else "")
            + (f" [ERR: {g['bench_error']}]" if g.get("bench_error") else "")
            for g in gpu_infos
        ]
        if dual_stress and "combined_fp16_tflops" in dual_stress:
            desc.append(f"Dual-T4={dual_stress['combined_fp16_tflops']} TF, P2P_BW={dual_stress['p2p_0to1_gb_s']} GB/s")
        if p2p:
            desc.append("P2P=" + ",".join(f"{r['src']}->{r['dst']}:{int(r['p2p'])}" for r in p2p))
        required = 1 if self.options.preset in ("fidelity", "arch_arena", "backward_test") else 2
        title = f"CUDA GPUs ({count})" + (" & Compute Bench" if self.options.include_gpu_bench else "")
        gpu_status = "WARN" if (bench_errs or count < required) else "PASS"
        self.add_check("gpus", title, gpu_status, " | ".join(desc),
                       elapsed_s=time.perf_counter() - t0, data={"gpus": gpu_infos, "p2p": p2p, "dual_stress": dual_stress, "nvidia_smi": smi_rows})

    # ------------------------------------------------------------------
    # Correctness checks
    # ------------------------------------------------------------------
    def _check_model_correctness(self) -> None:
        import torch
        from src.model.dit import build_dit, count_parameters
        from src.model.flow import SCHFRCalibration, _gaussian_blur_2d, flow_losses
        from src.train.optim import _split_muon_params

        t0 = time.perf_counter()
        use_cuda = torch.cuda.is_available() and not self.cfg.get("tiny")
        dev = torch.device("cuda", 0) if use_cuda else torch.device("cpu")
        m = copy.deepcopy(self.cfg["model"] if use_cuda else load_config(tiny=True)["model"])
        net = build_dit(m, repa=bool(m.get("repa") or float(self.cfg["train"].get("repa_weight", 0.0)) > 0.0)).to(dev)
        n_params = count_parameters(net)
        muon_p, adam_p = _split_muon_params(net)
        muon_ids = {id(p) for p in muon_p}
        bad_muon = [n for n, p in net.named_parameters() if id(p) in muon_ids and any(tok in n.lower() for tok in ("adaln", "modulate", "final_mod", "norm", "embed", "reg_tokens", "table"))]
        self.add_check("model", "Muon / AdamW Parameter Split", "PASS" if not bad_muon else "FAIL", f"{type(net).__name__} params={n_params:,} | muon={len(muon_p)}, adamw={len(adam_p)}" + ("" if not bad_muon else f" | BAD: {bad_muon[:5]}"))

        if use_cuda:
            dtypes_seen: list[str] = []
            norm_mod = getattr(net.blocks[0], "norm", None) or getattr(net.blocks[0], "norm1", None)
            def _norm_hook(_m, inp, _o):
                if inp and not dtypes_seen:
                    dtypes_seen.append(str(inp[0].dtype))
                return None
            hk = norm_mod.register_forward_hook(_norm_hook) if norm_mod is not None else None
            z = torch.randn((2, 4, *latent_hw(m)), device=dev)
            tv = torch.tensor([0.2, 0.5], device=dev)
            ht = torch.randn((2, 16, m["text_dim"]), device=dev)
            mk = torch.ones((2, 16), device=dev, dtype=torch.bool)
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    out = net(z, tv, ht, mk)
                    if isinstance(out, tuple):
                        out = out[0]
                dt = dtypes_seen[0] if dtypes_seen else str(out.dtype)
                self.add_check("model", "DiT Autocast FP16 Precision Check", "PASS" if "float16" in dt else "WARN", f"blk0.norm input={dt}, output={out.dtype}")
            finally:
                if hk is not None:
                    hk.remove()
            del z, tv, ht, mk, out
        else:
            self.add_check("model", "DiT Autocast FP16 Precision Check", "SKIP", "CUDA unavailable; skipped on CPU.")

        # Test fused RMSNorm FP16 overflow safety with large values (u=1000 -> u^2 > 65504).
        if use_cuda:
            from src.model.dit import RMSNorm
            rn = RMSNorm(64, elementwise_affine=True).to(dev)
            big_x = torch.full((2, 16, 64), 1000.0, device=dev, dtype=torch.float16)
            with torch.autocast("cuda", dtype=torch.float16):
                rn_out = rn(big_x)
            rn_ok = bool(torch.isfinite(rn_out).all().item())
            self.add_check("model", "Fused RMSNorm FP16 Overflow Check", "PASS" if rn_ok else "FAIL", f"x=1000.0 fp16 -> finite={rn_ok}, out_dtype={rn_out.dtype}")
            del rn, big_x, rn_out

        _cur_tgt = [None]
        class _Oracle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(1))
            def forward(self, x, t, h, mask=None, **_kw):
                return (x - _cur_tgt[0]) / t.view(-1, 1, 1, 1).clamp_min(1e-4) + self.bias

        oracle = _Oracle().to(dev)
        max_loss = max_grad = 0.0
        for alpha in (0.0, 0.5, 1.0):
            z0 = torch.randn((2, 4, 8, 8), device=dev)
            noise = torch.randn_like(z0)
            tv = torch.tensor([0.2, 0.5], device=dev)
            _cur_tgt[0] = z0 if alpha >= 0.995 else torch.lerp(_gaussian_blur_2d(z0, 1.0 * (1.0 - alpha)), z0, alpha)
            oracle.zero_grad(set_to_none=True)
            lo, _ = flow_losses(oracle, z0, torch.zeros((2, 4, 8), device=dev), torch.ones((2, 4), device=dev, dtype=torch.bool), loss_type="sc_hfr_latent", t=tv, noise=noise, curriculum_alpha=alpha, self_correct=False)
            lo.backward()
            max_loss = max(max_loss, float(lo.detach().item()))
            if oracle.bias.grad is not None:
                max_grad = max(max_grad, float(oracle.bias.grad.abs().max().item()))
        self.add_check("model", "SC-HFR Oracle Zero-Loss Sanity", "PASS" if (max_loss < 1e-4 and max_grad < 1e-3) else "FAIL", f"alpha in {{0,0.5,1}}: max_loss={max_loss:.2e}, max_grad={max_grad:.2e}")

        cal = SCHFRCalibration(device=dev)
        cal.bin_errors.fill_(2.5)
        cal.global_error.fill_(1.75)
        cal.curriculum_alpha = 0.42
        cal.updates = 17
        snap = cal.snapshot_tensor()
        cal2 = SCHFRCalibration(device=dev)
        cal2.restore(snap)
        cal_ok = (snap.numel() == 20 and torch.allclose(cal2.bin_errors, cal.bin_errors) and abs(float(cal2.global_error) - 1.75) < 1e-4 and cal2.updates == 17)
        cal3 = SCHFRCalibration(device=dev)
        cal3.restore(cal.to_dict())
        cal_ok = cal_ok and torch.allclose(cal3.bin_errors, cal.bin_errors, atol=1e-4) and cal3.updates == 17
        self.add_check("model", "Calibration Snapshot/Restore", "PASS" if cal_ok else "FAIL",
                       f"SCHFRCalibration snapshot elems={snap.numel()}, roundtrip_ok={cal_ok}", elapsed_s=time.perf_counter() - t0)
        del net, oracle
        if use_cuda:
            torch.cuda.empty_cache()

    def _check_torch_compile(self) -> None:
        import torch
        if not self.options.include_compile or self.options.mode == "quick":
            self.add_check("model", "torch.compile(dynamic=True) Smoke", "SKIP", "Disabled in preset/options.")
            return
        if not torch.cuda.is_available() or self.cfg.get("tiny"):
            self.add_check("model", "torch.compile(dynamic=True) Smoke", "SKIP", "CUDA unavailable.")
            return
        t0 = time.perf_counter()
        m = self.cfg["model"]
        seq_len = int(self.cfg["text"]["max_tokens"])
        compile_gc = bool(self.cfg["train"].get("grad_checkpointing", True))
        compile_bs = 2 if m.get("architecture") == "nn4_umem" else 8
        script = (
            "import json, time, torch\n"
            "from src.model.dit import build_dit\nfrom src.model.flow import flow_losses\n"
            f"m = {m!r}\ndev = torch.device('cuda', 0)\nnet = build_dit(m, repa=False).to(dev)\n"
            f"net.grad_checkpointing = {compile_gc!r}\n"
            "cnet = torch.compile(net, dynamic=True)\n"
            f"z = torch.randn(({compile_bs}, 4, *{latent_hw(m)!r}), device=dev)\n"
            f"h = torch.randn(({compile_bs}, {seq_len}, m['text_dim']), device=dev, dtype=torch.float16)\n"
            f"mask = torch.ones(({compile_bs}, {seq_len}), device=dev, dtype=torch.bool)\n"
            f"tv = torch.empty(({compile_bs},), device=dev).uniform_(0.15, 0.60)\n"
            "t0 = time.perf_counter()\n"
            "with torch.autocast('cuda', dtype=torch.float16):\n"
            "  l1, _ = flow_losses(cnet, z, h, mask, loss_type='sc_hfr_latent', t=tv, curriculum_alpha=0.5, self_correct=False)\n"
            "l1.backward(); torch.cuda.synchronize(); s1 = time.perf_counter() - t0\n"
            "net.zero_grad(set_to_none=True); t1 = time.perf_counter()\n"
            "with torch.autocast('cuda', dtype=torch.float16):\n"
            "  l2, _ = flow_losses(cnet, z, h, mask, loss_type='sc_hfr_latent', t=tv, curriculum_alpha=0.5, self_correct=False)\n"
            "l2.backward(); torch.cuda.synchronize(); s2 = (time.perf_counter() - t1) * 1000.0\n"
            "print('COMPILE_JSON:' + json.dumps({'ok': bool(torch.isfinite(l2).item()), 'compile_s': round(s1, 2), 'step_ms': round(s2, 2)}), flush=True)\n"
        )
        ok, lines = self._run_subprocess([sys.executable, "-u", "-c", script], timeout_s=150, label="compile-smoke")
        parsed = next((json.loads(l.split("COMPILE_JSON:", 1)[1]) for l in reversed(lines) if "COMPILE_JSON:" in l), None)
        if ok and parsed and parsed.get("ok"):
            self.add_check("model", "torch.compile(dynamic=True) Smoke", "PASS", f"compile+1st={parsed['compile_s']}s, 2nd={parsed['step_ms']}ms", elapsed_s=time.perf_counter() - t0, data=parsed)
        else:
            self.add_check("model", "torch.compile(dynamic=True) Smoke", "WARN", "Compile probe failed; eager mode remains safe. See test_runner.log.", elapsed_s=time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # Subprocess helper & 2-GPU NCCL / DDP (bandwidth + no_sync overlap!)
    # ------------------------------------------------------------------
    def _run_subprocess(self, cmd: list[str], *, timeout_s: float, label: str) -> tuple[bool, list[str]]:
        env = worker_env()
        env["NCCL_DEBUG"] = "WARN"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        kw: dict[str, Any] = {"cwd": str(ROOT), "env": env, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True, "errors": "replace"}
        if os.name == "posix":
            kw["start_new_session"] = True
        self.log(f"--- Launching subprocess [{label}] (timeout {int(timeout_s)}s) ---")
        proc = subprocess.Popen(cmd, **kw)
        self.active_proc = proc
        lines: list[str] = []
        deadline = time.monotonic() + timeout_s
        timed_out = False
        finished = threading.Event()
        def _watch():
            nonlocal timed_out
            while proc.poll() is None:
                if self.cancel.is_set() or time.monotonic() >= deadline:
                    timed_out = time.monotonic() >= deadline and not self.cancel.is_set()
                    _kill_proc_quiet(proc)
                    break
                if finished.wait(.2):
                    return
        wt = threading.Thread(target=_watch, daemon=True)
        wt.start()
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                txt = raw.rstrip("\r\n")
                if txt:
                    lines.append(txt)
                    self.log(f"[{label}] {txt}")
            rc = proc.wait(timeout=10)
        finally:
            self.active_proc = None
            finished.set()
            wt.join(timeout=5)
        if timed_out:
            self.log(f"[{label}] TIMED OUT after {timeout_s}s")
            return False, lines
        if self.cancel.is_set():
            self.log(f"[{label}] CANCELLED by user")
            return False, lines
        self.log(f"--- Subprocess [{label}] exited rc={rc} ---")
        return rc == 0, lines

    def _check_ddp_nccl(self) -> None:
        import torch
        if not self.options.include_ddp:
            self.add_check("ddp", "2-GPU NCCL / DDP Training Test", "SKIP", "Disabled in preset/options.")
            return
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2 or self.cfg.get("tiny"):
            n_g = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
            self.add_check("ddp", "2-GPU NCCL / DDP Training Test", "SKIP", f"Detected {n_g} CUDA GPU(s); 2-GPU NCCL/DDP test requires 2 GPUs (not yet verified on Kaggle T4 x2).")
            return

        t0 = time.perf_counter()
        m = self.cfg["model"]
        seq_len = int(self.cfg["text"]["max_tokens"])
        loss_type = str(self.cfg["train"].get("loss_type", "sc_hfr_latent"))
        bs = 16 if self.options.mode == "quick" else 32
        if m.get("architecture") == "nn4_umem":
            bs = 2 if self.options.mode == "quick" else 4
        script = f"""
import json, os, time, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from src.model.dit import build_dit
from src.model.flow import SCHFRCalibration, TrainingObjective

r = int(os.environ['LOCAL_RANK'])
world = int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(r)
dev = torch.device('cuda', r)
dist.init_process_group('nccl')
try:
    bw = {{}}
    for mb in (1, 16, 64):
        n_el = (mb * 1024 * 1024) // 4
        buf = torch.ones(n_el, device=dev, dtype=torch.float32) * (r + 1.0)
        dist.all_reduce(buf); torch.cuda.synchronize(r)
        ta = time.perf_counter()
        for _ in range(5):
            dist.all_reduce(buf)
        torch.cuda.synchronize(r)
        ms = (time.perf_counter() - ta) * 1000.0 / 5.0
        bw[f'ar_{{mb}}m_ms'] = round(ms, 2)
        bw[f'ar_{{mb}}m_gibs'] = round((mb / 1024.0) / max(1e-6, ms / 1e3), 2)
        bw[f'ar_{{mb}}m_gbs'] = round((mb * 1024.0 * 1024.0 / 1e9) / max(1e-6, ms / 1e3), 2)
        del buf

    bcast = torch.ones((32 * 1024 * 1024) // 4, device=dev, dtype=torch.float32)
    dist.broadcast(bcast, src=0); torch.cuda.synchronize(r)
    tb = time.perf_counter()
    for _ in range(3):
        dist.broadcast(bcast, src=0)
    torch.cuda.synchronize(r)
    bw['bcast_32m_ms'] = round((time.perf_counter() - tb) * 1000.0 / 3.0, 2)
    del bcast

    chk = torch.tensor([r + 1.0], device=dev)
    dist.all_reduce(chk)
    assert abs(chk.item() - sum(range(1, world + 1))) < 1e-4

    m = {m!r}
    net = build_dit(m, repa=False).to(dev)
    net.grad_checkpointing = {bool(self.cfg["train"].get("grad_checkpointing"))!r}
    wrapped = DDP(TrainingObjective(net, distributed=True), device_ids=[r], output_device=r, broadcast_buffers=False)
    opt = torch.optim.AdamW(wrapped.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.0, enabled=True)
    cal = SCHFRCalibration(device=dev, distributed=True)
    bs, seq, lt = {bs}, {seq_len}, {loss_type!r}

    def _run_accum(use_no_sync):
        ms_out = []
        skips = 0
        torch.cuda.reset_peak_memory_stats(r)
        for _s in range(3):
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(r)
            ts = time.perf_counter()
            loss_finite = torch.ones((), device=dev, dtype=torch.bool)
            for micro in range(2):
                ctx = wrapped.no_sync() if (use_no_sync and micro == 0) else torch.enable_grad()
                with ctx:
                    z = torch.randn((bs, 4, *{latent_hw(m)!r}), device=dev)
                    h = torch.randn((bs, seq, m['text_dim']), device=dev, dtype=torch.float16)
                    mask = torch.ones((bs, seq), device=dev, dtype=torch.bool)
                    tv = torch.empty((bs,), device=dev).uniform_(0.15, 0.60)
                    do_sc = (lt == 'sc_hfr_latent' and micro == 1)
                    with torch.autocast('cuda', dtype=torch.float16):
                        loss, parts = wrapped(z, h, mask, loss_type=lt, t=tv,
                            schfr_cal=cal if lt == 'sc_hfr_latent' else None, curriculum_alpha=0.5,
                            self_correct=do_sc, defer_reduce=True,
                            caption_delta_weight={float(self.cfg["train"].get("caption_delta_weight", 0.0))!r})
                    loss_finite = loss_finite & torch.isfinite(loss.detach())
                    scaler.scale(loss / 2.0).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0)
            skip_t = (~(torch.isfinite(gn) & loss_finite)).int()
            dist.all_reduce(skip_t, op=dist.ReduceOp.MAX)
            if skip_t.item():
                skips += 1
                cal.discard_pending()
                scaler.update(new_scale=max(1., scaler.get_scale() * scaler.get_backoff_factor()))
            else:
                scaler.step(opt)
                scaler.update()
                cal.commit(sync=True)
            torch.cuda.synchronize(r)
            ms_out.append(round((time.perf_counter() - ts) * 1000.0, 2))
            assert bool(loss_finite.item())
        return ms_out[-1], round(torch.cuda.max_memory_allocated(r) / 2**30, 2), skips

    _run_accum(False)  # warmup allocator/cuDNN
    ms_always, _, sk0 = _run_accum(False)
    ms_nosync, peak_gib, sk1 = _run_accum(True)
    p_sum = sum(p.detach().float().sum() for p in net.parameters())
    p_all = [torch.zeros_like(p_sum) for _ in range(world)]
    dist.all_gather(p_all, p_sum)
    diff = max(abs((x - p_all[0]).item()) for x in p_all)
    eff = bs * 2 * world
    print('DDP_JSON:' + json.dumps({{
        'rank': r, 'world': world, 'effective_batch': eff,
        'step_ms_sync': ms_always, 'step_ms_nosync': ms_nosync,
        'nosync_speedup_x': round(ms_always / max(ms_nosync, 1e-6), 3),
        'eff_img_per_s': round(eff / max(1e-6, ms_nosync / 1e3), 1),
        'peak_gib': peak_gib, 'param_sync_diff': diff, 'skips': sk0 + sk1, **bw,
    }}), flush=True)
finally:
    dist.destroy_process_group()
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            sp = Path(tf.name)
        try:
            ok, lines = self._run_subprocess(
                [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", str(sp)],
                timeout_s=210, label="ddp-nccl-2gpu",
            )
        finally:
            sp.unlink(missing_ok=True)
        rank_docs = []
        for l in lines:
            if "DDP_JSON:" in l:
                try:
                    rank_docs.append(json.loads(l.split("DDP_JSON:", 1)[1]))
                except Exception:
                    pass
        self.telemetry["ddp_nccl"] = rank_docs
        if ok and len(rank_docs) == 2:
            r0 = next((d for d in rank_docs if d.get("rank") == 0), rank_docs[0])
            diff = max(d.get("param_sync_diff", 1.0) for d in rank_docs)
            self.add_check(
                "ddp", "2-GPU NCCL / DDP Training & Overlap Test", "PASS" if diff < 1e-4 else "FAIL",
                f"eff_bs={r0['effective_batch']}, nosync={r0['step_ms_nosync']}ms vs sync={r0['step_ms_sync']}ms "
                f"({r0['nosync_speedup_x']}x), {r0['eff_img_per_s']} img/s, peak={r0['peak_gib']} GiB, "
                f"AR 64M={r0['ar_64m_ms']}ms ({r0['ar_64m_gibs']} GiB/s, {r0['ar_64m_gbs']} GB/s), bcast32M={r0['bcast_32m_ms']}ms, diff={diff:.2e}",
                elapsed_s=time.perf_counter() - t0, data={"ranks": rank_docs},
            )
        else:
            self.add_check("ddp", "2-GPU NCCL / DDP Training & Overlap Test", "FAIL", "2-rank NCCL/DDP failed or timed out. See test_runner.log.", elapsed_s=time.perf_counter() - t0, data={"ranks": rank_docs})

    # ------------------------------------------------------------------
    # Paths, Pipeline, Research, Generation, Integrations, Logs
    # ------------------------------------------------------------------
    def _check_paths(self) -> None:
        t0 = time.perf_counter()
        scratch = resolve_scratch(self.cfg)
        state = read_json(scratch / "state.json", {}) or {}
        plan = read_json(scratch / "confirmed.json", {}) or {}
        data_run_id = state.get("data_run_id")
        train_run_id = state.get("train_run_id")
        data_dir = (scratch / "runs" / data_run_id) if data_run_id else None
        if data_dir and not data_dir.is_dir():
            alt = scratch / "data" / data_run_id
            if alt.is_dir():
                data_dir = alt
        train_dir = None
        if state.get("project_id"):
            pd = scratch / "projects" / state["project_id"] / "model"
            if pd.is_dir():
                train_dir = pd
        if train_dir is None and train_run_id:
            for cand in (scratch / "runs" / train_run_id, scratch / "train" / train_run_id):
                if cand.is_dir():
                    train_dir = cand
                    break

        paths_info: dict[str, Any] = {
            "root_exists": ROOT.is_dir(),
            "config_exists": (ROOT / "configs/default.yaml").is_file(),
            "web_exists": (ROOT / "web/index.html").is_file(),
            "kaggle_input_exists": Path("/kaggle/input").is_dir(),
            "kaggle_working_exists": Path("/kaggle/working").is_dir(),
            "kaggle_temp_exists": Path("/kaggle/temp").is_dir(),
            "project_id": state.get("project_id"),
            "data_run_id": data_run_id,
            "train_run_id": train_run_id,
            "datasets": [],
        }
        if data_dir and data_dir.is_dir():
            shards = list((data_dir / "shards").glob("*.safetensors")) if (data_dir / "shards").is_dir() else []
            paths_info["data_dir"] = {
                "has_manifest": (data_dir / "manifest.json").is_file(),
                "shard_count": len(shards),
                "shard_gib": round(sum(p.stat().st_size for p in shards) / 2**30, 3) if shards else 0.0,
                "val_images": len(list((data_dir / "val_images").glob("*.png"))) if (data_dir / "val_images").is_dir() else 0,
            }
        if train_dir and train_dir.is_dir():
            cdir = train_dir / "checkpoints"
            paths_info["train_dir"] = {
                "checkpoints": [{"name": p.name, "size_mib": round(p.stat().st_size / 2**20, 1)} for p in sorted(cdir.glob("*.pt"))] if cdir.is_dir() else [],
                "has_calibration_state": (train_dir / "calibration_state.json").is_file(),
                "has_hf_pending": (train_dir / "hf_pending.json").is_file(),
            }
        ds_ids = [d for d in dict.fromkeys([
            *(src.get("id", "") for src in (plan.get("sources") or []) if isinstance(src, dict)),
            *(state.get("datasets") or []),
            *(self.context.get("dataset_ids") or []),
        ]) if d]
        for ds_id in ds_ids[:20]:
            p = Path(ds_id)
            if p.is_absolute():
                ex = p.exists()
                rd = os.access(p, os.R_OK) if ex else False
                paths_info["datasets"].append({"id": ds_id, "type": "zip" if p.is_file() else "dir", "exists": ex, "readable": rd})
            else:
                paths_info["datasets"].append({"id": ds_id, "type": "hf_or_relative", "exists": None})

        self.telemetry["paths"] = paths_info
        self._resolved_data_dir = data_dir if (data_dir and data_dir.is_dir()) else None
        self._resolved_train_dir = train_dir if (train_dir and train_dir.is_dir()) else None
        self._resolved_local_datasets = [d["id"] for d in paths_info["datasets"] if d.get("exists") and d.get("readable")]
        missing_core = [k for k in ("root_exists", "config_exists", "web_exists") if not paths_info[k]]
        missing_ds = [d for d in paths_info["datasets"] if d.get("exists") is False]
        st = "FAIL" if missing_core else ("WARN" if missing_ds else "PASS")
        self.add_check("paths", "Project, Scratch & Dataset Paths", st, f"core={'OK' if not missing_core else missing_core}, datasets={len(ds_ids)} ({len(missing_ds)} missing), data={'OK' if self._resolved_data_dir else 'none'}, train={'OK' if self._resolved_train_dir else 'none'}", elapsed_s=time.perf_counter() - t0, data=paths_info)

    def _check_data_pipeline(self) -> None:
        if not self.options.include_pipeline:
            self.add_check("pipeline", "Data Pipeline, Shards & Worker Sweep", "SKIP", "Disabled in preset/options.")
            return
        t0 = time.perf_counter()
        results: dict[str, Any] = {}
        status, notes = "PASS", []
        if self._resolved_local_datasets:
            from PIL import Image
            from src.data.labels import index_folder_captions, lookup_caption
            sp = Path(self._resolved_local_datasets[0])
            if sp.is_dir():
                try:
                    ts = time.perf_counter()
                    meta = index_folder_captions(sp)
                    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
                    found: list[Path] = []
                    for rdir, _ds, fs in os.walk(sp):
                        for fn in fs:
                            if Path(fn).suffix.lower() in exts:
                                found.append(Path(rdir) / fn)
                                if len(found) >= 16:
                                    break
                        if len(found) >= 16:
                            break
                    wh = image_wh(self.cfg)
                    use_folder = bool(self.cfg.get("data", {}).get("use_folder_labels", self.cfg.get("caption", {}).get("use_folder_labels", False)))
                    dec = lab = cor = 0
                    td = time.perf_counter()
                    for fp in found:
                        try:
                            with Image.open(fp) as im:
                                _ = np.asarray(im.convert("RGB").resize(wh), dtype=np.uint8)
                            dec += 1
                        except Exception:
                            cor += 1
                            continue
                        try:
                            if lookup_caption(root=sp, image_path=str(fp), member=-1, meta_map=meta, member_name=None, use_folder_labels=use_folder):
                                lab += 1
                        except Exception as exc:
                            results.setdefault("caption_lookup_error", f"{type(exc).__name__}: {exc}")
                            status = "WARN"
                    ips = round(dec / max(1e-6, time.perf_counter() - td), 1)
                    results["dataset_sample"] = {"sampled": len(found), "decoded": dec, "corrupt": cor, "pre_labeled": lab, "meta_entries": len(meta), "decode_img_per_s": ips, "index_s": round(time.perf_counter() - ts, 3)}
                    notes.append(f"sample={dec}/{len(found)} ({ips} img/s, {lab} pre-labeled, {cor} corrupt)")
                    if cor > 0:
                        status = "WARN"
                except Exception as exc:
                    results["dataset_sample"] = {"error": f"{type(exc).__name__}: {exc}"}
                    status = "WARN"
        if self._resolved_data_dir and (self._resolved_data_dir / "manifest.json").is_file():
            from src.data.shards import ShardStore
            store = None
            try:
                man = read_json(self._resolved_data_dir / "manifest.json", {}) or {}
                items = list(man.get("train_items") or [])[:32]
                if items:
                    store = ShardStore(self._resolved_data_dir, man)
                    tr = time.perf_counter()
                    fin = True
                    for it in items:
                        row = store.get_item(it["shard"], it["row"], flipped=False)
                        if not bool(row["mean"].isfinite().all()):
                            fin = False
                    rps = round(len(items) / max(1e-6, time.perf_counter() - tr), 1)
                    results["shard_read"] = {"items_tested": len(items), "finite": fin, "rows_per_s": rps}
                    notes.append(f"shards={len(items)} ({rps} rows/s, finite={fin})")
                    if not fin:
                        status = "FAIL"
            except Exception as exc:
                results["shard_read"] = {"error": f"{type(exc).__name__}: {exc}"}
                status = "WARN"
            finally:
                if store is not None:
                    store.close()
        # DataLoader num_workers IPC sweep (0, 2, 4 on POSIX; 0 on Windows).
        try:
            import torch
            from torch.utils.data import DataLoader, TensorDataset
            workers = [0] if os.name == "nt" else sorted({0, 2, min(4, max(1, (os.cpu_count() or 2)))})
            shape = (4, 45, 80) if torch.cuda.is_available() else (4, 32, 32)
            ds = TensorDataset(torch.randn(128, *shape))
            sweep = []
            for nw in workers:
                if self.cancel.is_set():
                    break
                self.current_check = f"DataLoader IPC · {nw} workers"
                self._emit_progress()
                kw = {"persistent_workers": nw > 0, "pin_memory": torch.cuda.is_available()}
                if nw > 0:
                    kw["prefetch_factor"] = 2
                dl = DataLoader(ds, batch_size=16, num_workers=nw, timeout=30 if nw else 0, **kw)
                td = time.perf_counter()
                got = sum(int(b[0].size(0)) for b in dl)
                dt = max(1e-6, time.perf_counter() - td)
                sweep.append({"num_workers": nw, "samples": got, "elapsed_s": round(dt, 3), "samples_per_s": round(got / dt, 1)})
            results["dataloader_sweep"] = sweep
            notes.append("DL=" + ",".join(f"w{r['num_workers']}:{r['samples_per_s']}/s" for r in sweep))
        except Exception as exc:
            results["dataloader_sweep"] = {"error": f"{type(exc).__name__}: {exc}"}
            status = "FAIL"
        self.telemetry["pipeline"] = results
        self.add_check("pipeline", "Data Pipeline, Shards & Worker Sweep", status, " | ".join(notes) or "OK", elapsed_s=time.perf_counter() - t0, data=results)

    def _check_research_showdowns(self) -> None:
        if not self.options.include_research:
            self.add_check("research", "Architecture Showdown (T4-DiT-v2)", "SKIP", "Disabled in preset/options.")
            self.add_check("research", "Optimizer, Offload & EMA-K Showdown", "SKIP", "Disabled in preset/options.")
            return
        import torch
        from src.train.research_bench import run_arch_showdown, run_opt_and_memory_showdown
        has_2gpu = torch.cuda.is_available() and torch.cuda.device_count() >= 2 and not self.cfg.get("tiny")
        dev0 = torch.device("cuda", 0) if (torch.cuda.is_available() and not self.cfg.get("tiny")) else torch.device("cpu")
        dev1 = torch.device("cuda", 1) if has_2gpu else dev0

        if has_2gpu:
            self.current_check = "Dual-T4 Parallel: Arch Showdown (GPU 0) + Opt/Offload Showdown (GPU 1)"
            self._emit_progress()

            def _run_on_dev(fn, dev_obj):
                with torch.cuda.device(dev_obj):
                    start = time.perf_counter()
                    value = fn(self.cfg, self._resolved_data_dir, dev_obj, mode=self.options.mode, log_fn=self.log, cancel=self.cancel)
                    return value, time.perf_counter()-start

            with ThreadPoolExecutor(max_workers=2) as pool:
                f_ar = pool.submit(_run_on_dev, run_arch_showdown, dev0)
                f_op = pool.submit(_run_on_dev, run_opt_and_memory_showdown, dev1)
                ar, t1 = f_ar.result()
                opr, t2 = f_op.result()
        else:
            t1_s = time.perf_counter()
            self.current_check = "Architecture Showdown (T4-DiT-v2 vs Classic vs E5)"
            self._emit_progress()
            ar = run_arch_showdown(self.cfg, self._resolved_data_dir, dev0, mode=self.options.mode, log_fn=self.log, cancel=self.cancel)
            t1 = time.perf_counter() - t1_s
            if self.cancel.is_set():
                return
            t2_s = time.perf_counter()
            self.current_check = "Optimizer, Offload, GradCkpt & EMA-K Showdown"
            self._emit_progress()
            opr = run_opt_and_memory_showdown(self.cfg, self._resolved_data_dir, dev1, mode=self.options.mode, log_fn=self.log, cancel=self.cancel)
            t2 = time.perf_counter() - t2_s

        self.telemetry["arch_showdown"] = ar
        self.rankings["architecture"] = {"best_speed": ar["best_speed"], "smallest_params": ar["smallest_params"]}
        a_ok = sum(1 for r in ar["rows"] if r.get("status") == "PASS")
        a_status = "PASS" if (ar["rows"] and a_ok == len(ar["rows"])) else ("WARN" if a_ok else "FAIL")
        self.add_check("research", "Architecture Showdown (T4-DiT-v2)", a_status, f"{a_ok}/{len(ar['rows'])} ran | Fastest: {ar['best_speed']} | Smallest: {ar['smallest_params']}", elapsed_s=t1, data=ar)

        self.telemetry["opt_showdown"] = opr
        self.rankings["optimizer"] = {"best_speed": opr["best_speed"], "cpu_offload_vs_gpu_pct": opr["cpu_offload_vs_gpu_pct"]}
        o_ok = sum(1 for r in opr["rows"] if r.get("status") == "PASS")
        o_status = "PASS" if (opr["rows"] and o_ok == len(opr["rows"])) else ("WARN" if o_ok else "FAIL")
        off_txt = f" | CPU offload delta: {opr['cpu_offload_vs_gpu_pct']}%" if opr["cpu_offload_vs_gpu_pct"] is not None else ""
        self.add_check("research", "Optimizer, Offload & EMA-K Showdown", o_status, f"{o_ok}/{len(opr['rows'])} ran | Fastest: {opr['best_speed']}{off_txt}", elapsed_s=t2, data=opr)

    def _check_generation_showdown(self) -> None:
        if not self.options.include_generation:
            self.add_check("generation", "Image Generation Speed & Quality Showdown", "SKIP", "Disabled in preset/options.")
            return
        import torch
        from src.train.research_bench import run_generation_showdown
        dev = torch.device("cuda", 0) if (torch.cuda.is_available() and not self.cfg.get("tiny")) else torch.device("cpu")
        t0 = time.perf_counter()
        gr = run_generation_showdown(self.cfg, self._resolved_data_dir, self._resolved_train_dir, self.out_dir, dev, mode=self.options.mode, log_fn=self.log, cancel=self.cancel)
        self.telemetry["generation_showdown"] = gr
        self.rankings["generation"] = {
            "best_quality": gr["best_quality_sampler"],
            "best_fastest": gr["best_fastest_sampler"],
            "best_balanced": gr["best_balanced_sampler"],
            "checkpoint_used": gr["checkpoint_used"],
            "decoder_audit": gr["decoder_audit"].get("status"),
        }
        da = gr["decoder_audit"]
        s_list = gr.get("samplers") or []
        s_ok = sum(1 for r in s_list if r.get("status") == "PASS")
        g_fail = any(r.get("status") == "FAIL" for r in (gr.get("guidance_tricks") or []))
        g_status = "FAIL" if (not s_list or s_ok == 0 or g_fail) else ("WARN" if (s_ok < len(s_list) or da.get("status") in ("WARN", "FAIL")) else "PASS")
        da_txt = f" | TAESD {da['taesd_speedup_x']}x ({da['taesd_vs_sd_psnr_db']} dB)" if "taesd_speedup_x" in da else ""
        k4_txt = f" | K4 flip={da['k4_latent_flip_loss_db']} dB" if "k4_latent_flip_loss_db" in da else ""
        self.add_check(
            "generation", "Image Generation Speed & Quality Showdown", g_status,
            f"Best quality: {gr['best_quality_sampler']} | Fastest: {gr['best_fastest_sampler']} | Balanced: {gr['best_balanced_sampler']} ({gr['checkpoint_used']}){da_txt}{k4_txt}",
            elapsed_s=time.perf_counter() - t0, data=gr,
        )

    def _check_integrations(self) -> None:
        t0 = time.perf_counter()
        info = dict(self.context.get("integrations") or {})
        self.telemetry["integrations"] = info
        hf = info.get("hf") or {}
        kg = info.get("kaggle_guard") or {}
        cat = info.get("catalog") or {}
        parts = [
            f"HF_HUB={'CONNECTED' if hf.get('connected') else 'disconnected'}" + (f" ({hf.get('free_label')} free)" if hf.get("free_label") else ""),
            f"KaggleAPI={'VERIFIED' if kg.get('api_verified') else ('configured' if kg.get('api_configured') else 'missing')}",
            f"Catalog ready={cat.get('ready', 0)} scanning={cat.get('scanning', 0)} failed={cat.get('failed', 0)}",
        ]
        if kg.get("rate_limit_retry_in"):
            parts.append(f"rate_limit={kg['rate_limit_retry_in']}s")
        st = "WARN" if (kg.get("rate_limit_retry_in") or cat.get("failed", 0) > 0) else "PASS"
        self.add_check("integrations", "HF Hub, Kaggle Secrets & Catalog Status", st, " | ".join(parts), elapsed_s=time.perf_counter() - t0, data=info)

    def _collect_server_logs(self) -> None:
        t0 = time.perf_counter()
        scratch = resolve_scratch(self.cfg)
        lab_log = scratch / "lab.log"
        dst = self.out_dir / "server_logs_tail.log"
        highlights: list[str] = []
        if lab_log.is_file():
            try:
                sz = lab_log.stat().st_size
                with lab_log.open("rb") as fh:
                    fh.seek(max(0, sz - 200 * 1024))
                    raw = fh.read().decode("utf-8", errors="replace")
                lines = [scrub_diag(l, self.secrets) for l in raw.splitlines()[-500:]]
                dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
                highlights = [l[:320] for l in lines if _ERROR_LINE_RE.search(l)][-40:]
            except OSError as exc:
                dst.write_text(f"Could not read lab.log: {type(exc).__name__}\n", encoding="utf-8")
        else:
            dst.write_text("lab.log not present yet.\n", encoding="utf-8")
        self.telemetry["error_highlights"] = highlights
        self.add_check("logs", "Server Log Tail & Error Scan", "WARN" if highlights else "PASS", f"Captured scrubbed tail of lab.log ({len(highlights)} highlight line(s)).", elapsed_s=time.perf_counter() - t0, data={"highlight_count": len(highlights), "sample_highlights": highlights[-10:]})

    # ------------------------------------------------------------------
    # Summary Markdown & ZIP bundle
    # ------------------------------------------------------------------
    def _build_summary_md(self, report: dict[str, Any]) -> str:
        c = report["counts"]
        tel = report.get("telemetry") or {}
        env = tel.get("env") or {}
        gpus = tel.get("gpus") or []
        rk = report.get("rankings") or {}
        lines = [
            f"# Image Training Lab — System & Research Diagnostic Report (`{report['run_id']}`)",
            "",
            f"- **Preset:** `{report['options']['preset']}` | **Mode:** `{report['options']['mode']}` | **Duration:** {report['duration_s']:.2f}s | **Cancelled:** {report['cancelled']}",
            f"- **Summary:** **{c['PASS']} PASS** · **{c['WARN']} WARN** · **{c['FAIL']} FAIL** · **{c['SKIP']} SKIP**",
            f"- **Platform:** `{env.get('platform', '?')}` | Python `{env.get('python', '?')}` | PyTorch `{env.get('torch', '?')}` | CUDA `{env.get('cuda_compiled') or 'none'}` | Muon=`{env.get('muon_available')}` | Kaggle=`{env.get('is_kaggle')}`",
            f"- **CPUs:** {os.cpu_count()} | Core plan: `{env.get('core_plan', {}).get('label', '?')}` | RAM: `{env.get('ram', {})}`",
            "",
        ]
        if tel.get("fidelity"):
            from src.train.fidelity_trial import fidelity_summary
            lines.extend(fidelity_summary(tel["fidelity"]))
        if tel.get("arch_arena"):
            from src.train.arch_arena import arena_summary
            lines.extend(arena_summary(tel["arch_arena"]))
        if rk:
            lines += ["## Winner Summary (Measured)", ""]
            if rk.get("architecture"):
                lines.append(f"- **Fastest Architecture:** `{rk['architecture'].get('best_speed')}` | **Smallest:** `{rk['architecture'].get('smallest_params')}`")
            if rk.get("optimizer"):
                lines.append(f"- **Fastest Optimizer:** `{rk['optimizer'].get('best_speed')}` | **CPU Offload vs GPU:** `{rk['optimizer'].get('cpu_offload_vs_gpu_pct')}%`")
            if rk.get("generation"):
                lines.append(f"- **Best Quality Sampler:** `{rk['generation'].get('best_quality')}` | **Fastest:** `{rk['generation'].get('best_fastest')}` | **Balanced:** `{rk['generation'].get('best_balanced')}` (ckpt=`{rk['generation'].get('checkpoint_used')}`)")
            lines.append("")
        if gpus:
            lines += ["## GPUs", ""]
            for g in gpus:
                lines.append(f"- **GPU {g['index']}:** {g['name']} (cc `{g['compute_capability']}`, `{g['free_gib']}/{g['total_gib']} GiB` free, FP16=`{g.get('fp16_tflops', 'n/a')}` TF, FP32=`{g.get('fp32_tflops', 'n/a')}` TF, BW=`{g.get('vram_copy_gb_s', 'n/a')}` GB/s)")
            lines.append("")
        ar = tel.get("arch_showdown")
        if ar and ar.get("rows"):
            lines += ["## Architecture Showdown", "", "| Architecture | Params (M) | AR MB | norm dtype | img/s | VRAM GiB |", "|---|---:|---:|---|---:|---:|"]
            for r in ar["rows"]:
                if r.get("status") == "PASS":
                    lines.append(f"| `{r['name']}` | {r['params_m']} | {r['allreduce_mb_2gpu']} | `{r['blk0_norm_dtype']}` | {r['img_per_s']} | {r['peak_gib']} |")
                else:
                    lines.append(f"| `{r['name']}` | - | - | - | - | {scrub_diag(str(r.get('error', '')), max_len=240)} |")
            lines.append("")
        op = tel.get("opt_showdown")
        if op and op.get("rows"):
            lines += ["## Optimizer, Offload & EMA-K Showdown", "", "| Variant | Status | img/s | step ms | VRAM GiB | val drop % |", "|---|---|---:|---:|---:|---:|"]
            for r in op["rows"]:
                if r.get("status") == "PASS":
                    lines.append(f"| `{r['name']}` | PASS | {r['img_per_s']} | {r['step_ms']} | {r['peak_gib']} | {r['val_drop_pct']}% |")
                else:
                    lines.append(f"| `{r['name']}` | {r.get('status')} | - | - | - | {scrub_diag(str(r.get('detail') or r.get('error', '')), max_len=240)} |")
            lines.append("")
        gr = tel.get("generation_showdown")
        if gr and gr.get("samplers"):
            lines += ["## Image Generation Sampler Showdown (vs RK4 Reference)", "", "| Sampler | Steps | NFE | ms/img | VRAM GiB | PSNR dB | L-CQI % |", "|---|---:|---:|---:|---:|---:|---:|"]
            for r in gr["samplers"]:
                if r.get("status") == "PASS":
                    lines.append(f"| `{r['sampler']}` | {r['steps']} | {r['nfe']} | {r['ms_per_img']} | {r['peak_gib']} | {r['psnr_vs_rk4_db']} | {r['lcqi_vs_rk4']}% |")
            lines.append("")
        lines += ["## All Checks", "", "| Category | Check | Status | Time (s) | Detail |", "|---|---|---|---|---|"]
        for ch in report["checks"]:
            det = str(ch["detail"]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {ch['category']} | {ch['name']} | **{ch['status']}** | {ch['elapsed_s'] if ch['elapsed_s'] is not None else '-'} | {det} |")
        hl = tel.get("error_highlights") or []
        if hl:
            lines += ["", "## Recent Error / Warning Highlights (from `lab.log`)", ""]
            for h in hl[-25:]:
                safe_h = h.replace("`", "'")
                lines.append(f"- `{safe_h}`")
        return "\n".join(lines) + "\n"

    def run(self) -> dict[str, Any]:
        self.log(f"Starting diagnostic suite run_id={self.run_id} preset={self.options.preset} mode={self.options.mode}")
        resources = ("resources", "Runtime & Versions", self._check_env_and_resources)
        devices = ("gpus", "CUDA GPUs & Compute Bench", self._check_gpus_and_bench)
        steps = [
            resources,
            ("resources", "/dev/shm & Disk I/O", self._check_shm_and_disk_io),
            devices,
            ("model", "Model Precision & SC-HFR Oracle", self._check_model_correctness),
            ("model", "torch.compile Smoke", self._check_torch_compile),
            ("ddp", "2-GPU NCCL / DDP Test", self._check_ddp_nccl),
            ("paths", "Project & Dataset Paths", self._check_paths),
            ("pipeline", "Data Pipeline & Worker Sweep", self._check_data_pipeline),
            ("research", "SC-HFR architecture and optimizer benchmarks", self._check_research_showdowns),
            ("generation", "Image Generation Speed & Quality", self._check_generation_showdown),
            ("integrations", "HF Hub & Kaggle Secrets Status", self._check_integrations),
            ("logs", "Server Log Tail & Error Scan", self._collect_server_logs),
        ]
        if self.options.preset == "fidelity":
            from src.train.fidelity_trial import _cases, run_fidelity
            steps = [resources, devices, ("fidelity", "Time to 90% fidelity", lambda: run_fidelity(self))]
            self.total_steps = len(steps) + len(_cases(self.options.fidelity_160))
        elif self.options.preset == "backward_test":
            from src.train.arch_arena import run_backward_test
            steps = [resources, devices, ("arch_arena", "1× vs X× Backward Pass Test", lambda: run_backward_test(self))]
            self.total_steps = len(steps) + 2
        elif self.options.preset == "arch_arena":
            from src.train.arch_arena import build_arena_cases, photo_counts_for, run_arch_arena
            counts = photo_counts_for(self.options.arena_photos)
            steps = [resources, devices, ("arch_arena", "360p Neural Network Arena", lambda: run_arch_arena(self))]
            self.total_steps = len(steps) + len(build_arena_cases(self.options.arena_archs, counts))
        else:
            # Paths resolve the prepared data and checkpoint. Run the requested comparison
            # immediately afterward, keeping the other checks and their report entries.
            target = self.options.preset
            if target in ("generation", "research"):
                priority = [resources] + [step for step in steps if step[0] in ("paths", target)]
                steps = priority + [step for step in steps if step not in priority]
            self.total_steps = len(steps)
        self.done_steps = 0
        timings = self.telemetry["phase_seconds"] = {}
        for cat, name, fn in steps:
            begin = time.monotonic()
            self._step(cat, name, fn)
            timings[name] = round(time.monotonic()-begin, 3)

        if any(key in self.telemetry for key in ("arch_showdown", "opt_showdown", "generation_showdown")):
            from src.train.research_bench import generate_comparison_charts
            self.charts_saved = generate_comparison_charts(self.telemetry, self.out_dir)
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
        for ch in self.checks:
            counts[ch["status"]] = counts.get(ch["status"], 0) + 1
        finished_at = time.time()
        report = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": finished_at,
            "duration_s": round(finished_at - self.started_at, 3),
            "cancelled": bool(self.cancel.is_set()),
            "options": asdict(self.options),
            "paused_job": self.context.get("paused_job"),
            "counts": counts,
            "rankings": self.rankings,
            "charts": list(self.charts_saved) + (["gen_comparison_grid.png"] if (self.out_dir / "gen_comparison_grid.png").is_file() else []),
            "checks": self.checks,
            "telemetry": self.telemetry,
        }
        self.phase = "packaging"
        self.current_check = "Saving report and image bundle"
        self._emit_progress()
        (self.out_dir / "summary.md").write_text(self._build_summary_md(report), encoding="utf-8")
        self.log(f"Finished ({self.options.preset}): {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL, {counts['SKIP']} SKIP in {report['duration_s']:.2f}s.")

        report["bundle_name"] = f"lab-diagnostics-{self.run_id}.zip"
        write_json(self.out_dir / "report.json", report)
        bundle_path = self.out_dir / "bundle.zip"
        bundle_files = [
            "report.json", "summary.md", "test_runner.log", "server_logs_tail.log",
            "gpu_nvidia_smi.txt", "env_versions.json", "config_snapshot.json",
            *self.charts_saved, "gen_comparison_grid.png", *self.extra_files,
        ]
        seen_arc = set()
        pending_bundle = bundle_path.with_suffix(".zip.part")
        with zipfile.ZipFile(pending_bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as zf:
            for fn in bundle_files:
                if fn in seen_arc:
                    continue
                fp = self.out_dir / fn
                if fp.is_file():
                    compression = zipfile.ZIP_STORED if fp.suffix.lower() in (".png", ".jpg", ".webp") else zipfile.ZIP_DEFLATED
                    zf.write(fp, arcname=f"{self.run_id}/{fn}", compress_type=compression)
                    seen_arc.add(fn)
        pending_bundle.replace(bundle_path)
        report["bundle_size"] = bundle_path.stat().st_size
        write_json(self.out_dir / "report.json", report)
        self.phase = "done" if not self.cancel.is_set() else "cancelled"
        self.current_check = "complete"
        self._emit_progress()
        return report


def run_system_diagnostics(
    cfg: dict[str, Any], out_dir: Path, *,
    run_id: str | None = None,
    options: DiagOptions | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    context: dict[str, Any] | None = None,
    runner_ref: list[Any] | None = None,
) -> dict[str, Any]:
    rid = run_id or time.strftime("diag-%Y%m%d-%H%M%S")
    runner = _DiagRunner(cfg, out_dir, run_id=rid, options=options or options_from_preset("all"), cancel_event=cancel_event, progress_cb=progress_cb, context=context)
    if runner_ref is not None:
        runner_ref.append(runner)
    try:
        return runner.run()
    finally:
        if runner_ref is not None and runner in runner_ref:
            runner_ref.remove(runner)


def main() -> None:
    parser = argparse.ArgumentParser(description="Image Training Lab 2x T4 GPU, Pipeline, Research & Generation Diagnostic Suite")
    parser.add_argument("--preset", choices=list(PRESETS), default="all")
    parser.add_argument("--trial-source", help="Dataset ID in the saved lab catalog")
    parser.add_argument("--trial-seed", type=int, default=42)
    parser.add_argument("--fidelity-minutes", type=int, choices=FIDELITY_MINUTES, default=DiagOptions.fidelity_minutes,
                        help="Minutes per stage. Zero removes the time limit. Five checks without improvement still end a stage.")
    parser.add_argument("--fidelity-every", type=int, choices=FIDELITY_INTERVALS, default=DiagOptions.fidelity_every)
    parser.add_argument("--fidelity-160", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fidelity-continue", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--arena-scale", choices=list(ARENA_SCALES), default=DiagOptions.arena_scale)
    parser.add_argument("--arena-minutes", type=int, choices=ARENA_MINUTES, default=DiagOptions.arena_minutes)
    parser.add_argument("--arena-every", type=int, choices=ARENA_INTERVALS, default=DiagOptions.arena_every)
    parser.add_argument("--arena-steps", type=int, choices=ARENA_STEPS, default=DiagOptions.arena_steps)
    parser.add_argument("--arena-photos", type=int, choices=ARENA_PHOTOS, default=DiagOptions.arena_photos)
    parser.add_argument("--arena-continue", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--arena-until-plateau", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--arena-archs", nargs="+", choices=list(ARENA_DEFAULT_ARCHS), default=list(ARENA_DEFAULT_ARCHS))
    parser.add_argument("--bw-arch", choices=list(ARENA_DEFAULT_ARCHS), default=DiagOptions.bw_arch)
    parser.add_argument("--bw-scale", choices=list(ARENA_SCALES), default=DiagOptions.bw_scale)
    parser.add_argument("--bw-passes", type=int, default=DiagOptions.bw_passes)
    parser.add_argument("--bw-mode", choices=list(BW_MODES), default=DiagOptions.bw_mode)
    parser.add_argument("--bw-photos", type=int, default=DiagOptions.bw_photos)
    parser.add_argument("--bw-target-cqi", type=float, default=DiagOptions.bw_target_cqi)
    parser.add_argument("--bw-every", type=int, choices=BW_INTERVALS, default=DiagOptions.bw_every)
    parser.add_argument("--bw-max-cycles", type=int, default=DiagOptions.bw_max_cycles)
    parser.add_argument("--bw-minutes", type=int, choices=BW_MINUTES, default=DiagOptions.bw_minutes)
    parser.add_argument("--out", default="")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--mode", choices=("quick", "full"), default=None)
    args = parser.parse_args()
    cfg = load_config(tiny=args.tiny)
    rid = time.strftime("diag-%Y%m%d-%H%M%S")
    out = Path(args.out).resolve() if args.out else (resolve_scratch(cfg) / "diagnostics" / rid)
    opts = options_from_preset(args.preset, vars(args))
    context = {}
    if opts.preset in ("fidelity", "arch_arena", "backward_test"):
        from src.config import setup_runtime
        from src.data.catalog import Catalog
        if args.tiny or not args.trial_source:
            parser.error(f"Use a real dataset with --trial-source for the {opts.preset} test.")
        setup_runtime(cfg)
        catalog = Catalog(cfg)
        try:
            context["trial_source"] = catalog.selected([args.trial_source])[0]
        finally:
            catalog.close()
    rep = run_system_diagnostics(cfg, out, run_id=rid, options=opts, context=context)
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"Bundle written: {out / 'bundle.zip'} ({rep['bundle_size']} bytes)")


if __name__ == "__main__":
    main()
