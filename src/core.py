import hashlib
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/lab.yaml"


def config(profile: str = "full") -> dict:
    c = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    profiles = c.pop("profiles")
    if profile != "full":
        for section, values in profiles[profile].items():
            c[section].update(values)
    c["profile"] = profile
    d, t, n = c["data"], c["train"], c["network"]
    perf = c["performance"]
    backup = c["backup"]
    if type(backup["enabled"]) is not bool or any(type(backup[k]) is not int or backup[k] < 1
            for k in ("local_every", "cloud_every", "first_save")):
        raise ValueError("Check Kaggle backup settings and positive save intervals")
    for key, low, high in (("clean_workers", 0, 16), ("prep_gpus", 1, 2),
                           ("prefetch", 0, 8), ("shard_cache_mb", 1, 2048)):
        if type(perf[key]) is not int or not low <= perf[key] <= high:
            raise ValueError(f"performance.{key} must be an integer from {low} to {high}")
    if os.environ.get("LAB_TRAIN_STEPS"):
        t["steps"] = int(os.environ["LAB_TRAIN_STEPS"])
        t["warmup"] = min(t["warmup"], max(1, t["steps"] // 10))
    if not (0 <= d["near_bits"] <= 3 and d["size"] == n["latent"] * 8
            and n["latent"] % n["patch"] == 0 and n["width"] % n["heads"] == 0
            and n["width"] % 4 == 0 and n["text_dim"] == 512):
        raise ValueError("Check image size, model dimensions and near_bits in lab.yaml")
    if min(t[k] for k in ("batch", "accumulate", "save_every", "steps", "keep", "log_every", "gpus")) < 1:
        raise ValueError("Training counts must be positive")
    if min(d[k] for k in ("shard", "caption_batch", "vae_batch", "tokens", "caption_beams", "caption_tokens")) < 1:
        raise ValueError("Preparation batch sizes must be positive")
    if (not 0 < t["validation_fraction"] < 1 or t["overfit"] < 0 or d["limit"] < 0
            or any(not 0 <= t[k] <= 1 for k in ("null_prob", "short_prob", "flip_prob", "ema"))
            or t["lr"] <= 0 or t["grad_clip"] <= 0):
        raise ValueError("Invalid split, image count, probability, learning rate or gradient clip")
    if not c["eval"]["prompts"] or min(c["eval"]["steps"], c["eval"]["validation_images"]) < 1:
        raise ValueError("Set evaluation prompts, sampling steps and validation count")
    if t["text_cache_mb"] < 0 or t["warmup"] < 0 or d["max_ratio"] < 1:
        raise ValueError("Check text cache, warmup and aspect ratio")
    return c


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def temp(c: dict) -> Path:
    return Path(c["paths"]["temp"])


def workspace(c: dict, ids: list[str]) -> Path:
    content = {k: v for k, v in c["data"].items() if k not in ("caption_batch", "vae_batch", "reserve_gib")}
    return temp(c) / "data" / digest([sorted(set(ids)), content, c["models"]])


def run_dir(c: dict, ids: list[str]) -> Path:
    t = c["train"]
    key = digest([workspace(c, ids).name, c["network"], c["profile"], t["seed"],
                  t["overfit"], t["experiment"], t["init_weights"], t["validation_fraction"],
                  t["gpus"], t["accumulate"], t["batch"]])
    return temp(c) / "runs" / key


def read(file: Path, default: Any = None) -> Any:
    return json.loads(file.read_text(encoding="utf8")) if file.is_file() else default


def write(file: Path, obj: Any) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
        tmp.replace(file)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def check_space(c: dict, extra: int = 0) -> None:
    if shutil.disk_usage(temp(c)).free < c["data"]["reserve_gib"] * 2**30 + extra:
        raise OSError("Insufficient temporary disk. Reduce data.limit or free scratch space.")


def cpu_count() -> int:
    """Respect container limits even when the notebook sees the whole host."""
    count = os.cpu_count() or 1
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    root = Path("/sys/fs/cgroup")
    try:
        quota, period = (root / "cpu.max").read_text().split()
    except (OSError, ValueError):
        try:
            quota, period = ((root / "cpu" / f"cpu.cfs_{x}_us").read_text()
                             for x in ("quota", "period"))
        except OSError:
            return max(1, count)
    if quota.strip().isdigit() and int(period) > 0:
        count = min(count, (int(quota) + int(period) - 1) // int(period))
    return max(1, count)


def setup(c: dict) -> None:
    if not (Path("/kaggle/input").is_dir() and Path("/kaggle/working").is_dir()
            and os.name == "posix"):
        raise SystemExit("Kaggle runtime required. No downloads started.")
    root = temp(c).resolve()
    if not root.is_relative_to(Path("/kaggle/temp").resolve()) or root.is_relative_to(Path("/kaggle/working")):
        raise ValueError("The scratch directory must be under /kaggle/temp")
    root.mkdir(parents=True, exist_ok=True)
    c["backup"]["active"] = c["backup"]["enabled"] and os.getenv("LAB_KAGGLE_BACKUP", "1") == "1"
    for var, sub in {
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_DATASETS_CACHE": "hf/datasets",
        "HF_XET_CACHE": "hf/xet", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "cache",
        "TMPDIR": "tmp", "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "mpl",
        "TRITON_CACHE_DIR": "triton", "TORCHINDUCTOR_CACHE_DIR": "inductor"
    }.items():
        (root / sub).mkdir(exist_ok=True, parents=True)
        os.environ[var] = str(root / sub)
    tempfile.tempdir = str(root / "tmp")
    for key in ("TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE", "DIFFUSERS_CACHE"):
        os.environ.pop(key, None)
    threads = str(max(1, cpu_count() // c["train"]["gpus"]))
    os.environ.update(TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0",
                      PYTHONUNBUFFERED="1", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                      HF_HUB_DISABLE_TELEMETRY="1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not os.getenv("HF_TOKEN") and not os.getenv("LAB_SECRETS_CHECKED"):
        os.environ["LAB_SECRETS_CHECKED"] = "1"
        try:
            from kaggle_secrets import UserSecretsClient
            secret = UserSecretsClient().get_secret("HF_TOKEN")
            if secret and secret.strip():
                os.environ["HF_TOKEN"] = secret.strip()
        except Exception:
            if c["train"]["private_repo"]:
                raise RuntimeError("Enable the HF_TOKEN Kaggle secret for private resume.") from None
    check_space(c)
