# Paste this whole file into one Kaggle cell. Choose GPU T4 x2 and enable Internet.
REPO = "https://github.com/ritheshsriram167-cmyk/Image-generation-model-training-project.git"
PROFILE = "full"  # full, lean, smoke or overfit
TRAIN_STEPS = None  # Optional positive target, for example 500 for a short run
DATASETS = []  # Optional paths, for example ["/kaggle/input/my-images"]
PRIVATE_GITHUB = False  # Set True for a private repo and attach the GITHUB_TOKEN secret.

import base64
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


def launch_lab():
    if os.name != "posix" or not all(Path(p).is_dir() for p in ("/kaggle/input", "/kaggle/working")):
        raise RuntimeError("Run this cell in Kaggle. No downloads started.")
    if PROFILE not in {"full", "lean", "smoke", "overfit"}:
        raise ValueError("Unknown training profile.")
    if not re.fullmatch(r"https://github[.]com/[\w.-]+/[\w.-]+", REPO):
        raise ValueError("Use the HTTPS GitHub repository URL, without credentials.")
    paths = [DATASETS] if isinstance(DATASETS, str) else DATASETS
    scratch = Path("/kaggle/temp")
    scratch.mkdir(exist_ok=True)
    project = scratch / "image-training-lab"
    env = dict(os.environ, TMPDIR=str(scratch), PIP_NO_CACHE_DIR="1", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    if TRAIN_STEPS is not None:
        if type(TRAIN_STEPS) is not int or TRAIN_STEPS < 1:
            raise ValueError("TRAIN_STEPS must be a positive integer or None.")
        env["LAB_TRAIN_STEPS"] = str(TRAIN_STEPS)
    git = dict(env, GIT_TERMINAL_PROMPT="0")
    if PRIVATE_GITHUB:
        from kaggle_secrets import UserSecretsClient
        key = UserSecretsClient().get_secret("GITHUB_TOKEN")
        auth = base64.b64encode(("x-access-token:" + key).encode()).decode()
        git.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                   GIT_CONFIG_VALUE_0="Authorization: Basic " + auth)
    if not project.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(project)], env=git, check=True)
    else:
        origin = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=project, text=True).strip()
        if origin.removesuffix(".git") != REPO.removesuffix(".git"):
            raise RuntimeError("Different project already checked out in this session.")
        if not subprocess.check_output(["git", "status", "--porcelain"], cwd=project):
            subprocess.run(["git", "pull", "--ff-only"], cwd=project, env=git, check=True)
        else:
            print("Keeping local edits in the Kaggle checkout. Skipping pull.")
    if not (project / "src/data/catalog.py").is_file():
        raise RuntimeError("Push the updated repository to GitHub before using this launcher.")
    print("Installing lab packages. Keep this cell running while using the private link.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                   env=env, cwd=project, check=True)
    args = [flag for name in paths for flag in ("--dataset", name)]
    # Forward the private link through Python so it is visible in the notebook output.
    command = [sys.executable, "-u", "run.py", "ui", "--profile", PROFILE, "--tunnel", *args]
    server = subprocess.Popen(command, env=env, cwd=project, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace",
                              bufsize=1, start_new_session=True)
    try:
        for line in server.stdout:
            print(line, end="", flush=True)
        if server.wait():
            raise RuntimeError("The server exited. See the startup messages above.")
    except KeyboardInterrupt:
        print("Stopping the lab. Waiting for active work to save.", flush=True)
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
        server.wait()


launch_lab()
