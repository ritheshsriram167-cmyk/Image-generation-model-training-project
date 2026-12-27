# Paste your dataset folder between the quotes. Leave empty for auto-scan.
DATASET_PATH = ""
PRIVATE_GITHUB = False  # Enable the GITHUB_TOKEN Kaggle secret for a private repository.
PROFILE = "full"  # full, lean, smoke, overfit
TRAIN_STEPS = None
POLL = 10
REPO = "https://github.com/ritheshsriram167-cmyk/Image-generation-model-training-project.git"

import os, re, signal, subprocess as sp, sys, tempfile, threading, time
from pathlib import Path
from IPython.display import clear_output
import requests, yaml

def launch_lab():
    if os.name != "posix" or not Path("/kaggle/input").is_dir():
        raise RuntimeError("Run this cell in Kaggle.")
    root = Path("/kaggle/temp")
    root.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="lab-", dir=root))
    env = dict(os.environ, TMPDIR=str(root), GIT_TERMINAL_PROMPT="0",
               PYTHONDONTWRITEBYTECODE="1", PIP_NO_CACHE_DIR="1")
    if TRAIN_STEPS is not None:
        env["LAB_TRAIN_STEPS"] = str(int(TRAIN_STEPS))
    paths = ([DATASET_PATH] if DATASET_PATH else []) if isinstance(DATASET_PATH, str) else DATASET_PATH
    flags = [v for path in paths for v in ("--dataset", path)]

    git_env = env.copy()
    if PRIVATE_GITHUB:
        import base64
        from kaggle_secrets import UserSecretsClient
        if not re.fullmatch(r"https://github[.]com/[\w.-]+/[\w.-]+", REPO):
            raise ValueError("Use an HTTPS GitHub URL.")
        key = UserSecretsClient().get_secret("GITHUB_TOKEN")
        auth = base64.b64encode(("x-access-token:" + key).encode()).decode()
        git_env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                       GIT_CONFIG_VALUE_0="Authorization: Basic " + auth)

    def git(*args):
        return sp.check_output(["git", *args], cwd=folder, env=git_env,
                               stderr=sp.DEVNULL, timeout=90, text=True).strip()

    def drain(pipe, state):
        for line in iter(lambda: pipe.readline(4096), b""):
            if line.startswith(b"Open the private lab link"):
                match = re.search(rb"https://[a-z0-9-]+\.trycloudflare\.com/\?token=[\w-]+", line)
                if match:
                    state["url"] = match[0].decode()

    def idle(url, port):
        base = f"http://127.0.0.1:{port}/api/"
        def get(endpoint):
            r = requests.get(base + endpoint, timeout=5, allow_redirects=False,
                             cookies={"lab": url.split("?token=")[1]})
            r.raise_for_status()
            return r.json()
        try:
            return (get("status")["job"] is None and
                    all(d["state"] != "scanning" for d in get("datasets")))
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return False

    clear_output(wait=False)
    git("clone", "-q", "--depth=1", "-b", "main", REPO, ".")
    current = git("rev-parse", "HEAD")
    installed = previous = failed = None
    while True:
        p, state = None, {}
        try:
            req = (folder / "requirements.txt").read_bytes()
            if installed != req:
                installed = None
                sp.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                       cwd=folder, env=env, stdout=sp.DEVNULL, stderr=sp.DEVNULL, check=True)
                installed = req
            port = yaml.safe_load((folder / "configs/lab.yaml").read_text())["server"]["port"]
            p = sp.Popen([sys.executable, "-u", "run.py", "ui", "--tunnel",
                          "--profile", PROFILE, *flags], cwd=folder, env=env,
                         stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True)
            threading.Thread(target=drain, args=(p.stdout, state), daemon=True).start()
            shown, check = None, time.monotonic() + POLL
            while p.poll() is None:
                url = state.get("url")
                if url and url != shown:
                    clear_output(wait=True)
                    print(url, flush=True)
                    shown = url
                time.sleep(0.5)
                if time.monotonic() < check:
                    continue
                check = time.monotonic() + POLL
                try:
                    git("fetch", "-q", "--no-tags", "origin", "main")
                    new = git("rev-parse", "FETCH_HEAD")
                except (sp.SubprocessError, OSError):
                    continue
                if new not in (current, failed) and url and idle(url, port):
                    break
            else:
                raise RuntimeError("Lab stopped.")
        except Exception:
            if previous is None or state.get("url"):
                raise
            failed, new = current, previous
        finally:
            if p and p.poll() is None:
                p.send_signal(signal.SIGINT)
                p.wait()
        git("checkout", "-q", "--detach", new)
        previous, current = (None if failed == current else current), new

try:
    launch_lab()
except KeyboardInterrupt:
    clear_output(wait=False)
except Exception:
    clear_output(wait=True)
    print("Lab could not start. Check Internet, T4 x2, dataset path and tunnel access.")
