"""Single-cell Kaggle launcher for Image Training Lab v2.

Paste this file into a Kaggle notebook cell (GPU T4 x2, Internet ON) or run Kaggle_Web_Launcher.ipynb.
Optional Kaggle secret HF_TOKEN enables authenticated model downloads.
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_URL = os.environ.get("LAB_V2_REPO_URL", "").strip()
KAGGLE = Path("/kaggle/working").is_dir() or Path("/kaggle/temp").is_dir()
APP_DIR = Path("/kaggle/temp/image-training-lab-v2") if KAGGLE else Path.cwd()
if KAGGLE:
    temporary_root = Path("/kaggle/temp/image-lab-v2")
    (temporary_root / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(temporary_root / "tmp"), TMP=str(temporary_root / "tmp"),
                      TEMP=str(temporary_root / "tmp"), PYTHONPYCACHEPREFIX=str(temporary_root / "pycache"),
                      XDG_CACHE_HOME=str(temporary_root / "cache"), HF_HOME=str(temporary_root / "hf"),
                      TORCH_HOME=str(temporary_root / "torch"))
RUN_CHECKS = os.environ.get("LAB_V2_RUN_GPU_CHECK", "1") == "1"
EXTRA_ARGS = shlex.split(os.environ.get("LAB_V2_ARGS", "--tunnel"))


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=str(cwd) if cwd else None)


def _is_job_running(state_path: Path) -> bool:
    if not state_path.is_file():
        return False
    try:
        import json
        st = json.loads(state_path.read_text(encoding="utf8"))
        return st.get("stage") in ("listing", "processing", "verifying", "training")
    except Exception:
        return False


def main() -> None:
    if REPO_URL:
        if not (APP_DIR / ".git").is_dir():
            APP_DIR.parent.mkdir(parents=True, exist_ok=True)
            _run(["git", "clone", REPO_URL, str(APP_DIR)])
        elif not _is_job_running(APP_DIR / ".lab_scratch" / "state.json") and not _is_job_running(Path("/kaggle/temp/image-lab-v2/state.json")):
            _run(["git", "pull", "--ff-only"], cwd=APP_DIR)
        else:
            print("Active job detected in state.json; skipping git pull to avoid mid-run code drift.", flush=True)

    if not (APP_DIR / "run.py").is_file():
        raise SystemExit(
            f"run.py not found in {APP_DIR}. Set LAB_V2_REPO_URL or upload image-training-lab-v2 first."
        )

    # Install pinned packages while preserving Kaggle's matched CUDA PyTorch + torchvision wheels.
    _run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-r", "requirements.txt"], cwd=APP_DIR)

    if RUN_CHECKS:
        _run([sys.executable, "-u", str(APP_DIR / "tests" / "gpu_check.py")], cwd=APP_DIR)

    # Launch authenticated Cloudflare Quick Tunnel web lab.
    _run([sys.executable, "-u", "run.py", *EXTRA_ARGS], cwd=APP_DIR)


if __name__ == "__main__":
    main()
