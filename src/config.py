"""Configuration loading, validation, runtime paths, and Kaggle environment setup."""
import math
import re
import time
import copy
import hashlib
import json
import os
import shutil
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/default.yaml"
TRAINING_SIZES = (128, 192, 256, 320, 360, 384, 480, 512)


def latent_hw(model: dict) -> tuple[int, int]:
    height = int(model["latent"])
    wide = height == 45 and model.get("landscape_360", False)
    return height, 80 if wide else height


def image_wh(c: dict) -> tuple[int, int]:
    height, width = latent_hw(c["model"])
    return width * 8, height * 8


def legacy_model(model: dict) -> dict:
    """Original square DiT recipe, including the exact historical checkpoint keys."""
    m = dict(model)
    if m.get("architecture") == "nn4_umem":
        for k in ("architecture", "landscape_360", "conv_ch", "mem_slots", "mlp_ratio"):
            m.pop(k, None)
        m.update(width=384, depth=12, heads=6)
    return m


def patch_grid(latent: int, patch: int) -> int:
    return (latent + patch - 1) // patch


def is_kaggle() -> bool:
    return os.name == "posix" and Path("/kaggle/working").is_dir() and (
        Path("/kaggle/input").is_dir() or Path("/kaggle/temp").is_dir()
        or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")))


_ALL_CPUS: tuple[int, ...] = tuple(
    sorted(os.sched_getaffinity(0))
    if hasattr(os, "sched_getaffinity")
    else range(os.cpu_count() or 1)
)


def core_plan() -> dict[str, Any]:
    """Reserve CPU 0 for the API server/tunnel/control loop; assign remaining cores to workers."""
    cpus = list(_ALL_CPUS)
    env_ctrl = os.environ.get("LAB_CONTROL_CORE", "").strip()
    env_work = os.environ.get("LAB_WORKER_CORES", "").strip()
    if env_ctrl.isdigit() and env_work:
        workers = [int(x) for x in env_work.split(",") if x.strip().isdigit()]
        if workers:
            return {
                "isolated": True,
                "total": max(len(cpus), len(workers) + 1),
                "control_core": int(env_ctrl),
                "worker_cores": workers,
                "worker_nice": 0,
                "label": f"CPU {env_ctrl} ctrl · CPU{'s' if len(workers) > 1 else ''} {','.join(map(str, workers))} train",
            }
    can_pin = hasattr(os, "sched_setaffinity")
    force_isolate = os.environ.get("LAB_ISOLATE_CTRL_CORE", "").strip().lower() in ("1", "true", "yes")
    if can_pin and len(cpus) >= 2 and (len(cpus) > 4 or force_isolate):
        ctrl = cpus[0]
        workers = cpus[1:]
        w_label = str(workers[0]) if len(workers) == 1 else f"{workers[0]}-{workers[-1]}"
        return {
            "isolated": True,
            "total": len(cpus),
            "control_core": ctrl,
            "worker_cores": workers,
            "worker_nice": 0,
            "label": f"CPU {ctrl} ctrl · CPUs {w_label} train",
        }
    return {
        "isolated": False,
        "total": max(1, len(cpus)),
        "control_core": None,
        "worker_cores": cpus or [0],
        "worker_nice": 10 if (os.name == "posix" and len(cpus) >= 2) else 0,
        "label": f"{max(1, len(cpus))} CPU core{'s' if len(cpus) != 1 else ''} (shared, workers nice +10)" if len(cpus) >= 2 else f"{max(1, len(cpus))} CPU core (shared)",
    }


def pin_control_thread() -> bool:
    """Pin the calling thread (and child tunnel) to the dedicated control CPU core on Linux."""
    plan = core_plan()
    if not plan["isolated"] or plan["control_core"] is None:
        return False
    try:
        os.sched_setaffinity(0, {int(plan["control_core"])})
        return True
    except (AttributeError, OSError):
        return False


def pin_worker_thread() -> bool:
    """Pin workers to non-control cores when isolated, or lower priority (nice +10) on <=4 vCPUs."""
    plan = core_plan()
    if plan["isolated"] and plan["worker_cores"]:
        try:
            os.sched_setaffinity(0, {int(x) for x in plan["worker_cores"]})
            return True
        except (AttributeError, OSError):
            return False
    nice_val = int(plan.get("worker_nice") or 0)
    if nice_val > 0 and hasattr(os, "nice"):
        try:
            if os.nice(0) < nice_val:
                os.nice(nice_val - os.nice(0))
            return True
        except OSError:
            return False
    return False


def worker_env(base_env: dict[str, str] | None = None, *, world: int = 1) -> dict[str, str]:
    """Build subprocess environment declaring the core split, clamping BLAS/OMP threads, and scrubbing secrets."""
    env = dict(os.environ if base_env is None else base_env)
    # Always strip account/notification secret aliases from GPU/data worker subprocesses.
    secret_prefixes = (
        "HF_TOKEN", "HF_REPO", "HUGGINGFACE_", "HUGGING_FACE_",
        "KAGGLE_API", "KAGGLE_TOKEN", "KAGGLE_USER", "KAGGLE_KEY",
        "KAGGLE_KERNEL", "KAGGLE_IAP_", "KAGGLE_NOTEBOOK_",
        "NTFY_", "DISCORD_WEBHOOK", "TELEGRAM_", "WEBHOOK_URL", "LAB_WEBHOOK_URL",
    )
    exact_secrets = {
        "HF_TOKEN", "HF_REPO_ID", "HF_REPO", "HF_API_TOKEN", "HUGGINGFACE_TOKEN",
        "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_REPO_ID",
        "KAGGLE_API_TOKEN", "KAGGLE_TOKEN", "KAGGLE_USERNAME", "KAGGLE_USER",
        "KAGGLE_KEY", "KAGGLE KEY", "KAGGLE_KERNEL_SLUG", "KAGGLE_NOTEBOOK_SLUG",
        "KAGGLE_IAP_TOKEN", "KAGGLE_USER_SECRETS_TOKEN",
        "LAB_AUTO_RESUME_KERNEL", "LAB_NOTEBOOK_SECRET_FD", "LAB_NOTEBOOK_SECRET_PROTOCOL",
        "LAB_SECRET_SNAPSHOT",
        "NTFY_TOPIC", "DISCORD_WEBHOOK_URL", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
        "WEBHOOK_URL", "LAB_WEBHOOK_URL",
    }
    for key in list(env.keys()):
        norm = key.strip().upper()
        if norm in exact_secrets or (
            norm != "KAGGLE_KERNEL_RUN_TYPE" and any(norm.startswith(p) for p in secret_prefixes)
        ):
            env.pop(key, None)
    plan = core_plan()
    n_workers = worker_cpu_count()
    threads = str(max(1, n_workers // max(1, int(world))))
    if plan["isolated"] and plan["control_core"] is not None:
        env["LAB_CONTROL_CORE"] = str(plan["control_core"])
        env["LAB_WORKER_CORES"] = ",".join(str(x) for x in plan["worker_cores"])
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = threads
    return env


def cpu_quota() -> float | None:
    """Linux CPU time available to this container, including fractional cores."""
    if os.name != "posix":
        return None
    root = Path("/sys/fs/cgroup")
    try:
        quota, period = (root / "cpu.max").read_text().split()
    except (OSError, ValueError):
        try:
            quota, period = [(root / "cpu" / f"cpu.cfs_{k}_us").read_text().strip()
                             for k in ("quota", "period")]
        except OSError:
            return None
    if quota.isdigit() and period.isdigit() and int(quota) > 0 and int(period) > 0:
        return int(quota) / int(period)
    return None


def _quota_cores() -> int | None:
    quota = cpu_quota()
    return math.ceil(quota) if quota else None


def worker_cpu_count() -> int:
    """Training and preparation respect the control core reservation."""
    plan = core_plan()
    if not plan["isolated"]:
        return cpu_count()
    # The affinity mask already excludes the control core. A quota limits total CPU
    # time, so subtracting a second core can halve throughput on a two-CPU quota.
    count = len(plan["worker_cores"])
    return max(1, min(count, _quota_cores() or count))


def cpu_count() -> int:
    """Respect Linux affinity and cgroup quotas even when the host exposes more cores."""
    count = os.cpu_count() or 1
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    return max(1, min(count, _quota_cores() or count))


def scan_cpu_count() -> int:
    """Use the job's capacity, independent of the API thread's inherited one-core mask."""
    available = core_plan()["total"]
    return max(1, min(available, _quota_cores() or available))


def pin_scan_thread() -> None:
    """Let I/O workers borrow idle cores while giving priority to the server thread."""
    if not hasattr(os, "sched_setaffinity"):
        return
    plan = core_plan()
    cpus = set(plan["worker_cores"])
    if plan["control_core"] is not None:
        cpus.add(plan["control_core"])
    try:
        os.sched_setaffinity(0, cpus)
        if hasattr(os, "nice"):
            cur = os.nice(0)
            if cur < 1:
                os.nice(1 - cur)
    except OSError:
        pass


def digest(value: Any, length: int = 20) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf8")).hexdigest()[:length]


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf8") as fh:
            fh.write(json.dumps(obj, allow_nan=False, indent=None))
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        for attempt in range(8):
            try:
                tmp.replace(path)
                break
            except PermissionError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32) or attempt == 7:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def apply_tiny_profile(c: dict) -> dict:
    """Configure small CPU-friendly settings for offline end-to-end verification."""
    c = copy.deepcopy(c)
    c["tiny"] = True
    c["data"].update(
        image_size=32,
        caption_image_size=64,
        min_short_side=32,
        max_aspect_ratio=2.5,
        work_unit_images=25,
        val_fraction=0.2,
        min_free_gb=0.0,
    )
    c["caption"].update(batch_size=8, max_new_tokens=24, num_beams=1)
    c["vae"].update(batch_size=8)
    c["text"].update(max_tokens=24)
    c["model"] = legacy_model(c["model"])
    c["train"].update(grad_checkpointing=False, caption_delta_weight=0.0)
    c["model"].update(patch=2, width=32, depth=2, heads=4, text_dim=32, latent=4)
    c["score"].update(val_images=8, kid_images=8, prompt_accuracy_images=8)
    c.setdefault("dino", {}).update(dim=32, image_size=32, batch_size=8)
    c["train"].update(
        cycles=None,
        eval_every_cycles=1,
        patience=2,
        total_steps=50,
        batch_per_gpu=4,
        grad_accum=1,
        lr=1.0e-3,
        final_lr=1.0e-4,
        warmup_steps=5,
        log_every=10,
        checkpoint_every=25,
        checkpoint_minutes=min(10, c["train"].get("checkpoint_minutes", 10)),
        ema_decay=0.95,
        eval_every=25,
        score_every=25,
        kid_every=50,
        keep_checkpoints=3,
    )
    c["model"].update(repa_dim=32, repa_block=1)
    c["sample"].update(steps=4, guidance=2.0)
    if c["storage"]["backup"] == "auto":
        c["storage"]["backup"] = "none"
    return c


def load_config(path: Path | None = None, *, tiny: bool = False, overrides: dict | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    c = yaml.safe_load(cfg_path.read_text(encoding="utf8"))
    if overrides:
        c = _deep_merge(c, overrides)
    c.setdefault("tiny", False)
    if tiny:
        c = apply_tiny_profile(c)
    if is_kaggle():
        c["storage"].update(backup="none", restore_run_id="")
    validate_config(c)
    return c


def validate_config(c: dict) -> None:
    d, m, t = c["data"], c["model"], c["train"]
    def positive(v, key, *, zero=False, integer=True):
        if (type(v) not in ((int,) if integer else (int, float)) or not math.isfinite(v)
                or v < 0 or (not zero and v == 0)):
            raise ValueError(f"Invalid {key}: {v}")
    def finite_float(v, key) -> float:
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError(f"Invalid {key}: {v}")
        return float(v)
    def opt_bool(section_dict: dict, key: str, label: str) -> None:
        if key in section_dict and type(section_dict[key]) is not bool:
            raise ValueError(f"{label} must be a boolean: {section_dict[key]!r}")
    def non_empty_str(v, key: str) -> None:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"Invalid {key}: must be a non-empty string")
    def opt_non_empty_str(v, key: str) -> None:
        if v is not None:
            non_empty_str(v, key)
    def seed_int(v, key: str) -> None:
        if type(v) is not int or v < 0:
            raise ValueError(f"Invalid {key}: must be a non-negative integer")
    for section, keys in {
        "data": "image_size caption_image_size min_short_side max_file_mb max_pixels work_unit_images prefetch_batches",
        "model": "latent heads width patch depth text_dim", "text": "max_tokens",
        "train": "total_steps grad_accum log_every checkpoint_every eval_every score_every keep_checkpoints prefetch_factor",
        "sample": "steps", "score": "val_images kid_images validation_batch", "caption": "num_beams max_new_tokens",
        "server": "request_timeout heartbeat_timeout_seconds queue_limit poll_seconds heartbeat_seconds startup_timeout shutdown_grace",
    }.items():
        for key in keys.split():
            positive(c[section].get(key, 1), key)
    if "port" in c["server"]:
        port = c["server"]["port"]
        if type(port) is not int or not (1 <= port <= 65535):
            raise ValueError(f"Invalid server.port: {port!r}")
    if "min_free_gb" in d:
        positive(d["min_free_gb"], "data.min_free_gb", zero=True, integer=False)
    if "revision" in d:
        positive(d["revision"], "data.revision", zero=True)
    for k in ("hf_split", "hf_column"):
        if k in d:
            non_empty_str(d[k], f"data.{k}")
    for k in ("hf_caption_column", "hf_label_column", "hf_revision"):
        if k in d:
            opt_non_empty_str(d[k], f"data.{k}")
    if "sources" in d:
        if not isinstance(d["sources"], list):
            raise ValueError("data.sources must be a list")
        for entry in d["sources"]:
            if isinstance(entry, str):
                non_empty_str(entry, "data.sources[]")
            elif isinstance(entry, dict):
                non_empty_str(entry.get("id"), "data.sources[].id")
            else:
                raise ValueError(f"Invalid data.sources entry: {entry!r}")
    for k in ("split_seed", "sample_seed"):
        if k in d:
            seed_int(d[k], f"data.{k}")
    if "seed" in t:
        seed_int(t["seed"], "train.seed")
    if "seed" in c["score"]:
        seed_int(c["score"]["seed"], "score.seed")
    for k in ("use_folder_labels", "preserve_embedded_text", "flips", "random_each_time"):
        opt_bool(d, k, f"data.{k}")
    opt_bool(c["text"], "length_buckets", "text.length_buckets")
    opt_bool(c["score"], "cache_features", "score.cache_features")
    if "dino" in c:
        opt_bool(c["dino"], "cache_features", "dino.cache_features")
    for k in ("landscape_360", "swiglu", "rmsnorm", "rope_2d", "qk_norm", "adaln_single", "fused_qkv", "long_skip", "dual_stream", "repa"):
        opt_bool(m, k, f"model.{k}")
    if m.get("landscape_360", False) and int(m["latent"]) != 45:
        raise ValueError("model.landscape_360=true requires model.latent == 45 (360p).")
    for k in ("optimizer_cpu", "ema_cpu", "dual_ema", "grad_checkpointing", "compile", "group_shard_reads", "show_results_after_training"):
        opt_bool(t, k, f"train.{k}")
    for k in ("hf_archive_logs", "hf_archive_graphs"):
        opt_bool(c["storage"], k, f"storage.{k}")
    opt_bool(c, "tiny", "tiny")
    if c["data"].get("scan_workers", "auto") != "auto":
        positive(c["data"]["scan_workers"], "scan_workers")
    for key in ("warmup_steps", "kid_every", "preview_every", "first_save", "preview_steps"):
        positive(t.get(key, 0), key, zero=True)
    for key in ("lr", "final_lr", "checkpoint_minutes"):
        positive(t[key], key, integer=False)
    if t.get("grad_clip") is not None:
        positive(t["grad_clip"], "grad_clip", zero=True, integer=False)
    if t.get("cycles") is not None and t.get("cycles") != "max":
        positive(t["cycles"], "cycles")
    positive(t.get("eval_every_cycles", 1), "eval_every_cycles")
    positive(t.get("results_every_cycles", 0), "results_every_cycles", zero=True)
    positive(t.get("patience", 6), "patience")
    if t.get("optimizer", "adamw") not in ("adamw", "muon"):
        raise ValueError("train.optimizer must be adamw or muon")
    if t.get("optimizer", "adamw") == "muon" and bool(t.get("optimizer_cpu", False)):
        raise ValueError("train.optimizer='muon' cannot be combined with train.optimizer_cpu=true.")
    if t.get("loss_type", "sc_hfr_latent") != "sc_hfr_latent":
        raise ValueError("Only Fixed SC-HFR is supported. Set train.loss_type to sc_hfr_latent.")
    for key in ("min_snr_gamma", "time_shift"):
        positive(t.get(key, 0.0), key, zero=True, integer=False)
    positive(t.get("ema_update_every", 1), "ema_update_every")
    positive(t.get("weight_decay", 0.0), "weight_decay", zero=True, integer=False)
    positive(t.get("muon_lr", 1e-4), "muon_lr", integer=False)
    if not (0 <= finite_float(t.get("muon_momentum", 0.95), "train.muon_momentum") < 1):
        raise ValueError("train.muon_momentum must be in [0, 1)")
    for key in ("direction_loss_weight", "repa_weight", "perceptual_weight"):
        positive(t.get(key, 0.0), key, zero=True, integer=False)
    if t.get("perceptual_weight", 0.0):
        raise ValueError("Perceptual training is not implemented. Set train.perceptual_weight to 0.")
    if not (0 <= finite_float(t.get("repa_off_after", 0.8), "train.repa_off_after") <= 1
            and 0 <= finite_float(t.get("perceptual_start_frac", 0.9), "train.perceptual_start_frac") <= 1):
        raise ValueError("repa_off_after and perceptual_start_frac must be in [0, 1]")
    if not (0 <= finite_float(t.get("autoguidance_frac", 0.125), "train.autoguidance_frac") <= 1):
        raise ValueError("autoguidance_frac must be in [0, 1]")
    if not (0 <= finite_float(t.get("ema_decay_fast", 0.999), "train.ema_decay_fast") <= 1):
        raise ValueError("ema_decay_fast must be in [0, 1]")
    if str(c["caption"].get("mode", "auto")).lower() not in ("auto", "florence", "external_only", "hybrid"):
        raise ValueError("caption.mode must be auto, florence, external_only, or hybrid")
    if "label_mode" in c["caption"] and c["caption"]["label_mode"] != "medium":
        raise ValueError("caption.label_mode must be 'medium'")
    for k in ("model", "task"):
        if k in c["caption"]:
            non_empty_str(c["caption"][k], f"caption.{k}")
    if "model" in c["score"]:
        non_empty_str(c["score"]["model"], "score.model")
    if "model" in c["text"]:
        non_empty_str(c["text"]["model"], "text.model")
    if "model" in c["vae"]:
        non_empty_str(c["vae"]["model"], "vae.model")
    if str(d.get("subset_balance", "uniform_union")).lower() not in ("uniform_union", "balanced"):
        raise ValueError("data.subset_balance must be uniform_union or balanced")
    if d.get("per_source_cap") is not None:
        positive(d["per_source_cap"], "per_source_cap")
    positive(d.get("min_per_source", 0), "min_per_source", zero=True)
    if d.get("per_source_cap") is not None and int(d.get("min_per_source", 0)) > int(d["per_source_cap"]):
        raise ValueError("data.per_source_cap must be >= data.min_per_source")
    positive(d.get("min_sharpness", 0.0), "min_sharpness", zero=True, integer=False)
    positive(c["score"].get("prompt_accuracy_images", 100), "prompt_accuracy_images")
    if c["sample"].get("sampler", "euler") not in ("euler", "heun", "ab2", "am2_pc"):
        raise ValueError("sample.sampler must be euler, heun, ab2, or am2_pc")
    guidance_val = finite_float(c["sample"].get("guidance", 0.0), "sample.guidance")
    if not (0.0 <= guidance_val <= 20.0):
        raise ValueError("sample.guidance must be finite and in [0, 20]")
    if not (0.0 <= finite_float(c["sample"].get("rescale_cfg", 0.0), "sample.rescale_cfg") <= 1.0):
        raise ValueError("sample.rescale_cfg must be in [0, 1]")
    if c["sample"].get("preview_decoder", "sd") not in ("sd", "taesd"):
        raise ValueError("sample.preview_decoder must be sd or taesd")
    iv = c["sample"].get("guidance_interval", [0.0, 1.0])
    if (not isinstance(iv, (list, tuple)) or len(iv) != 2
            or not (0.0 <= finite_float(iv[0], "sample.guidance_interval[0]") <= finite_float(iv[1], "sample.guidance_interval[1]") <= 1.0)):
        raise ValueError("sample.guidance_interval must be [low, high] inside [0, 1]")
    positive(c["sample"].get("autoguidance_weight", 0.0), "autoguidance_weight", zero=True, integer=False)
    positive(c["sample"].get("best_of", 1), "best_of")
    if c["sample"].get("best_of", 1) > 8:
        raise ValueError("sample.best_of must be between 1 and 8")
    if c["sample"].get("autoguidance_weight", 0.0) > 10:
        raise ValueError("sample.autoguidance_weight must be between 0 and 10")
    positive(m.get("text_adapter_layers", 0), "text_adapter_layers", zero=True)
    positive(m.get("registers", 0), "registers", zero=True)
    positive(m.get("pad_text_mult", 0), "pad_text_mult", zero=True)
    positive(m.get("repa_block", 4), "repa_block")
    positive(m.get("repa_dim", 768), "repa_dim")
    if int(m.get("repa_block", 4)) > int(m["depth"]):
        raise ValueError("model.repa_block cannot exceed model.depth")
    if m.get("rope_2d") and (m["width"] // m["heads"]) % 4 != 0:
        raise ValueError("rope_2d requires head_dim divisible by 4")
    if "dino" in c:
        positive(c["dino"].get("dim", 768), "dino.dim")
        positive(c["dino"].get("image_size", 224), "dino.image_size")
        if c["dino"].get("batch_size", "auto") != "auto":
            positive(c["dino"]["batch_size"], "dino.batch_size")
        if not (-1.0 <= finite_float(c["dino"].get("copy_threshold", 0.92), "dino.copy_threshold") <= 1.0):
            raise ValueError("dino.copy_threshold must be in [-1, 1]")
        if (bool(c["dino"].get("cache_features")) or float(t.get("repa_weight", 0.0)) > 0.0) and int(c["dino"].get("dim", 768)) != int(m.get("repa_dim", 768)):
            raise ValueError("dino.dim must equal model.repa_dim when REPA or DINO caching is enabled")
    for section, key in (("caption","batch_size"), ("vae","batch_size"), ("train","batch_per_gpu")):
        if c[section][key] != "auto":
            positive(c[section][key], key)
    positive(c["server"]["max_worker_restarts"], "max_worker_restarts", zero=True)
    positive(c["storage"].get("remote_gb",32),"remote_gb",integer=False)
    positive(t.get("kid_reserve_seconds",0),"kid_reserve_seconds",zero=True)
    session = c["session"]
    if session.get("remaining_seconds") is not None:
        positive(session["remaining_seconds"],"remaining_seconds",zero=True,integer=False)
    for k in ("max_hours", "stop_margin_minutes"):
        positive(session[k], k, zero=True, integer=False)
    if session["max_hours"] and session["stop_margin_minutes"] >= session["max_hours"] * 60:
        raise ValueError("Session margin must leave time to work")
    elif not session["max_hours"] and session.get("remaining_seconds") is not None and session["remaining_seconds"] > 0 and session["stop_margin_minutes"] >= session["remaining_seconds"] / 60:
        raise ValueError("Session margin must leave time to work")
    if t.get("lr_schedule", "hold_cosine") not in ("hold_cosine", "cosine", "wsd"):
        raise ValueError("Invalid LR schedule")
    for k in ("spool_gb", "upload_timeout", "max_pending"):
        positive(c["storage"].get(k, 1), k, integer=(k != "spool_gb"))
    positive(c["storage"].get("hf_keep_versions", 10), "hf_keep_versions")
    positive(c["storage"].get("backup_minutes",0), "backup_minutes", zero=True, integer=False)
    prompts = c["score"]["prompts"]
    if (not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts)
            or type(d["near_bits"]) is not int or not 0 <= d["near_bits"] <= 3):
        raise ValueError("Need score prompts and near_bits between 0 and 3")
    if m.get("architecture", "t4_dit_v2") not in ("t4_dit_v2", "nn4_umem"):
        raise ValueError("Unsupported model architecture")
    if m.get("architecture") == "nn4_umem":
        if m.get("repa") or t.get("repa_weight", 0) > 0:
            raise ValueError("NN4 does not have a REPA projection head")
        for field in ("conv_ch", "mem_slots"):
            positive(m[field], "model." + field)
        positive(m["mlp_ratio"], "model.mlp_ratio", integer=False)
    if not 0 <= finite_float(t.get("caption_delta_weight", 0), "train.caption_delta_weight") <= 1:
        raise ValueError("caption_delta_weight must be between 0 and 1")
    if d["image_size"] != m["latent"] * 8:
        raise ValueError("data.image_size must equal model.latent * 8")
    if m["patch"] > m["latent"] or m["width"] % m["heads"] != 0 or m["width"] % 4 != 0:
        raise ValueError("Check model patch size and width/head divisibility")
    if not (0 < finite_float(d["val_fraction"], "data.val_fraction") < 1):
        raise ValueError("data.val_fraction must be between 0 and 1")
    if finite_float(d["max_aspect_ratio"], "data.max_aspect_ratio") < 1 or d["work_unit_images"] < 1 or d["min_short_side"] < 1:
        raise ValueError("Check data image size and work_unit_images")
    if t["total_steps"] < 1 or t["grad_accum"] < 1 or t["lr"] <= 0 or t["final_lr"] <= 0:
        raise ValueError("Check train step count, grad_accum, lr, and final_lr")
    if c["storage"]["backup"] not in ("auto", "hf", "kaggle", "working", "none"):
        raise ValueError("storage.backup must be one of auto, hf, kaggle, working, none")
    if not (0 <= finite_float(t["caption_dropout"], "train.caption_dropout") <= 1
            and 0 <= finite_float(t["ema_decay"], "train.ema_decay") <= 1):
        raise ValueError("Probabilities and ema_decay must be in [0, 1]")


def temporary_path(requested, default: Path) -> Path:
    path = Path(requested).resolve() if requested and requested != "auto" else default.resolve()
    if is_kaggle() and not path.is_relative_to(Path("/kaggle/temp").resolve()):
        import warnings
        warnings.warn("Using /kaggle/temp for temporary lab files on Kaggle.", stacklevel=2)
        path = default.resolve()
        if not path.is_relative_to(Path("/kaggle/temp").resolve()):
            raise ValueError("Temporary files must stay under /kaggle/temp")
    return path


def resolve_scratch(c: dict) -> Path:
    default = Path("/kaggle/temp/image-lab-v2") if is_kaggle() else ROOT / ".lab_scratch"
    return temporary_path(c["storage"].get("scratch_dir"), default)


def resolve_input_root(c: dict) -> Path:
    custom = c["data"].get("input_root")
    if custom:
        return Path(custom).resolve()
    if is_kaggle():
        return Path("/kaggle/input")
    return resolve_scratch(c) / "inputs"


def resolve_output_dir(c: dict) -> Path:
    if is_kaggle():
        return Path("/kaggle/working")
    custom = c["storage"].get("output_dir")
    if custom:
        return Path(custom).resolve()
    return resolve_scratch(c) / "output"


def with_image_size(c: dict, size: int, *, default_size=None, min_side=None, landscape: bool | None = None) -> dict:
    default_size = c["data"]["image_size"] if default_size is None else default_size
    min_side = c["data"]["min_short_side"] if min_side is None else min_side
    sizes = sorted({default_size, *TRAINING_SIZES})
    if type(size) is not int or size not in sizes:
        raise ValueError(f"Unsupported training size. Choose one of {sizes}.")
    if landscape is not None and type(landscape) is not bool:
        raise ValueError("landscape must be a bool or None.")
    minimum = min(min_side, size) if size < default_size else min_side
    new_model = dict(c["model"], latent=size // 8)
    if size != 360:
        new_model["landscape_360"] = False
    elif landscape is not None:
        new_model["landscape_360"] = landscape
    is_land = bool(new_model.get("landscape_360", False) and size == 360)
    if minimum < size and (size > default_size or is_land):
        target_desc = "640x360 landscape" if is_land else str(size)
        warnings.warn(
            f"Image size {target_desc} with min_short_side={minimum} will upscale smaller sources unless min_short_side is raised.",
            RuntimeWarning,
            stacklevel=2,
        )
    cfg = dict(c, data=dict(c["data"], image_size=size, min_short_side=minimum), model=new_model)
    validate_config(cfg)
    return cfg


_SOURCE_OVERRIDE_ALIASES = {
    "split": "hf_split",
    "image_column": "hf_column",
    "caption_column": "hf_caption_column",
    "label_column": "hf_label_column",
}


def _normalized_source_overrides(c: dict, dataset_ids: set[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for entry in c["data"].get("sources") or []:
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("id", "")).strip()
        if not sid or sid not in dataset_ids:
            continue
        norm: dict[str, Any] = {}
        for k, v in entry.items():
            if k == "id" or v is None:
                continue
            norm[_SOURCE_OVERRIDE_ALIASES.get(k, k)] = v
        if norm:
            out[sid] = norm
    return out


def run_id(c: dict, dataset_ids: list[str], subset: dict | None = None, *, _legacy=False) -> str:
    ds_set = set(dataset_ids)
    lh, lw = latent_hw(c["model"])
    p = c["model"]["patch"]
    data_excl = {
        "min_free_gb", "input_root", "sources",
        "scan_workers", "prefetch_batches", "work_unit_images",
        "random_each_time", "sample_seed",
    }
    dino_grid = patch_grid(lh, p) if lh == lw else [patch_grid(lh, p), patch_grid(lw, p)]
    payload = {
        "schema": 2,
        "inventory": c.get("inventory"),
        "datasets": sorted(ds_set),
        "subset": subset["id"] if subset else None,
        "data": {k: v for k, v in c["data"].items() if k not in data_excl},
        "caption": {k: v for k, v in c["caption"].items() if k != "batch_size"},
        "text": {k: v for k, v in c["text"].items() if k != "length_buckets"},
        "text_dim": int(c["model"]["text_dim"]),
        "vae": {k: v for k, v in c["vae"].items() if k != "batch_size"},
        "dino": (dict({k: v for k, v in c["dino"].items() if k not in ("batch_size", "copy_threshold")},
                      patch_grid=dino_grid)
                 if c.get("dino", {}).get("cache_features") or c["train"].get("repa_weight", 0) > 0 else None),
        "tiny": bool(c.get("tiny")),
    }
    src_ov = _normalized_source_overrides(c, ds_set)
    if src_ov:
        payload["source_overrides"] = src_ov
    if _legacy:
        # Read-only compatibility with the earlier fingerprint. Never generate
        # a new directory with it or allow it to bypass source overrides.
        payload.pop("text_dim")
        payload["data"] = {k:v for k,v in c["data"].items() if k not in ("min_free_gb", "input_root", "sources")}
        payload["text"] = c["text"]
        if payload["dino"]:
            payload["dino"]["patch_grid"] = patch_grid(c["model"]["latent"], p)
    if image_wh(c)[0] != c["data"]["image_size"]:
        payload["image_width"] = image_wh(c)[0]
    payload["label_mode"] = "medium"
    return digest(payload, 16)


def matches_data_binding(c, datasets, subset, saved_id):
    if run_id(c, datasets, subset) == saved_id:
        return True
    # Legacy bindings did not encode text width. Only accept the known
    # encoder defaults, with all original knobs and source revisions identical.
    width = 32 if c.get("tiny") else 512
    return (c["model"]["text_dim"] == width and not _normalized_source_overrides(c, set(datasets))
            and run_id(c, datasets, subset, _legacy=True) == saved_id)


def objective_tags(t: dict) -> dict:
    tags = {}
    if t.get("time_shift", 0.0):
        tags["time_shift_rule"] = "sd3-alpha-v1"
    if t.get("min_snr_gamma", 0.0) not in (0.0, 5.0):
        tags["snr_rule"] = "uniform-flow-cap-v2"
    if t.get("caption_delta_weight", 0):
        tags["caption_delta_weight"] = float(t["caption_delta_weight"])
    tags["schfr_rule"] = "latent-hierarchical-sc-v1"
    return tags


def train_run_id(c: dict, data_run_id: str, *, _schema=3) -> str:
    payload = {
        **objective_tags(c["train"]),
        "data_run": data_run_id,
        "model": c["model"],
        "tiny": bool(c.get("tiny")),
        "seed": c["train"]["seed"],
        "lr": c["train"]["lr"],
        "final_lr": c["train"]["final_lr"],
        "warmup": c["train"]["warmup_steps"],
        "lr_schedule": c["train"].get("lr_schedule", "hold_cosine"),
        "weight_decay": c["train"].get("weight_decay", 0.01),
        "grad_clip": c["train"].get("grad_clip", 1.0),
        "caption_dropout": c["train"].get("caption_dropout", 0.1),
        "label_mode": "medium",
        "loss_type": c["train"].get("loss_type", "sc_hfr_latent"),
        "min_snr_gamma": c["train"].get("min_snr_gamma", 0.0),
        "time_shift": c["train"].get("time_shift", 0.0),
        "ema_decay": c["train"].get("ema_decay", 0.9999),
        "ema_decay_fast": c["train"].get("ema_decay_fast", 0.999),
        "ema_update_every": c["train"].get("ema_update_every", 1),
        "ema_cpu": bool(c["train"].get("ema_cpu", False)),
        "dual_ema": bool(c["train"].get("dual_ema", False)),
        "optimizer": c["train"].get("optimizer", "adamw"),
        "optimizer_cpu": bool(c["train"].get("optimizer_cpu", False)),
        "muon_lr": c["train"].get("muon_lr"),
        "muon_momentum": c["train"].get("muon_momentum"),
        "batch_per_gpu": c["train"].get("batch_per_gpu", "auto"),
        "grad_accum": c["train"].get("grad_accum", 1),
        "total_steps": int(c["train"]["total_steps"]),
        "patience": int(c["train"].get("patience", 6)),
        "direction_loss_weight": c["train"].get("direction_loss_weight", 0.0),
        "repa_weight": c["train"].get("repa_weight", 0.0),
        "repa_off_after": c["train"].get("repa_off_after", 0.8),
        "autoguidance_frac": c["train"].get("autoguidance_frac", 0.125),
        "flow_convention": "noise_t1_data_t0",
        "flips": c["data"]["flips"],
    }
    if _schema >= 3:
        payload["cycles"] = c["train"].get("cycles")
    elif _schema == 1:
        payload.pop("total_steps")
        payload.pop("patience")
    return digest(payload, 16)


def free_disk_gb(path: Path) -> float:
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    return shutil.disk_usage(target).free / (2**30)


def check_disk(c: dict, path: Path, extra_gb: float = 0.0) -> float:
    free = free_disk_gb(path)
    minimum = float(c["data"].get("min_free_gb", 2.0)) + extra_gb
    if free < minimum:
        raise OSError(f"Low scratch disk: {free:.2f} GiB free (need at least {minimum:.2f} GiB).")
    return free


def record_timing(root, phase, seconds):
    path = Path(root) / f"{phase}_times.json"
    prev = read_json(path, [])
    if not isinstance(prev, list):
        prev = []
    cleaned = [float(x) for x in prev if type(x) in (int, float) and math.isfinite(x)]
    if type(seconds) in (int, float) and math.isfinite(seconds):
        cleaned.append(float(seconds))
    write_json(path, cleaned[-64:])


def session_budget(c: dict) -> dict:
    """The supervisor computes these monotonic deadlines once for all local children."""
    session = c["session"]
    needs_upload = c["storage"]["backup"] != "none" or is_kaggle()
    budget_key = (
        session.get("max_hours"),
        session.get("remaining_seconds"),
        session.get("stop_margin_minutes"),
        needs_upload,
    )
    if "budget" in c and tuple(c.get("_budget_key") or ()) == budget_key:
        return c["budget"]
    now = time.monotonic()
    seconds = float(session["max_hours"]) * 3600
    if session.get("remaining_seconds") is not None:
        remaining = float(session["remaining_seconds"])
        if not math.isfinite(remaining) or remaining < 0:
            raise ValueError("Invalid remaining_seconds")
        seconds = min(seconds, remaining) if seconds else remaining
    elif not seconds:
        c["_budget_key"] = budget_key
        c["budget"] = dict(start=now, end=None, stop=None)
        return c["budget"]
    def p95(phase):
        raw_vals = read_json(resolve_scratch(c)/f"{phase}_times.json", [])
        if not isinstance(raw_vals, list):
            return 0.0
        values = sorted(x for x in raw_vals if type(x) in (int, float) and math.isfinite(x))
        return values[math.ceil(.95*len(values))-1] if values else 0.
    # Prior observations only ever increase the operator's reserve (include HF Hub uploads on Kaggle too).
    recovery = p95("save") + (2 * p95("upload") if needs_upload else 0.0)
    reserve = max(float(session["stop_margin_minutes"]) * 60, 1.25 * recovery)
    c["_budget_key"] = budget_key
    c["budget"] = dict(start=now, end=now + seconds, stop=now + max(0, seconds - reserve))
    return c["budget"]


def setup_runtime(c: dict) -> dict:
    """Create scratch caches and set thread limits. Only the controller polls Secrets."""
    session_budget(c)
    scratch = resolve_scratch(c)
    scratch.mkdir(parents=True, exist_ok=True)
    if is_kaggle():
        c["storage"].update(scratch_dir=str(scratch), output_dir=str(resolve_output_dir(c)),
                            backup="none", restore_run_id="")
        for var, sub in {
            "HF_HOME": "hf",
            "HF_HUB_CACHE": "hf/hub",
            "HUGGINGFACE_HUB_CACHE": "hf/hub",
            "HF_MODULES_CACHE": "hf/modules",
            "HF_XET_CACHE": "hf/xet",
            "HF_DATASETS_CACHE": "hf/datasets",
            "TORCH_HOME": "torch",
            "TORCH_EXTENSIONS_DIR": "torch/extensions",
            "TORCH_COMPILE_DEBUG_DIR": "torch/debug",
            "XDG_CACHE_HOME": "cache",
            "TMPDIR": "tmp",
            "TEMP": "tmp",
            "TMP": "tmp",
            "CUDA_CACHE_PATH": "cuda",
            "TRITON_CACHE_DIR": "triton",
            "TORCHINDUCTOR_CACHE_DIR": "inductor",
        }.items():
            sub_dir = scratch / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            os.environ[var] = str(sub_dir)
        tempfile.tempdir = str(scratch / "tmp")
    # Set allocator/NCCL/runtime env vars BEFORE importing torch so CUDA/NCCL init picks them up.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    gpus = 1
    try:
        import torch
        gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    except Exception:
        pass
    threads = str(max(1, cpu_count() // gpus))
    os.environ.setdefault("OMP_NUM_THREADS", threads)
    os.environ.setdefault("MKL_NUM_THREADS", threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", threads)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", threads)
    c["runtime"] = {"scratch": str(scratch), "input_root": str(resolve_input_root(c)), "output_dir": str(resolve_output_dir(c))}
    return c
