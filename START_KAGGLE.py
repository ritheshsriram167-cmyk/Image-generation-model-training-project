# Put your folder or ZIP path inside the quotes. Empty means automatic discovery.
DATASET_PATH = ""
PRIVATE_GITHUB = False  # Enable GITHUB_TOKEN in Kaggle Secrets for private code
PROFILE = "full"  # full, lean, smoke, overfit
KAGGLE_BACKUP = True  # Enable KAGGLE_API_TOKEN in Kaggle Secrets. Never paste a key here.
TRAIN_STEPS = None
POLL = 10
REPO = "https://github.com/ritheshsriram167-cmyk/Image-generation-model-training-project.git"

import os, re, signal, subprocess as sp, sys, tempfile, threading, time
from html import escape
from pathlib import Path
from IPython.display import HTML, display, clear_output
import requests, yaml

clear_output(wait=False)
panel = display(HTML("Starting Image Training Lab…"), display_id=True)
last = None

def show(text, url="", done=0, total=0, note=""):
    global last
    key = (text, url, done, total, note)
    if key == last:
        return
    last = key
    value = f'max="{total}" value="{done}"' if total else ""
    link = (f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
            'Open Image Training Lab ↗</a><br>') if url else ""
    card = HTML(f'<div style="max-width:620px;padding:12px;font:15px system-ui">'
        f'{link}<b>{escape(text)}</b><br><progress style="width:100%" {value}></progress>'
        f'<br><small>{escape(note)}</small></div>')
    if panel is None:
        clear_output(wait=True)
        display(card)
    else:
        panel.update(card)

def launch_lab():
    if os.name != "posix" or not Path("/kaggle/input").is_dir():
        raise ValueError("Use a Kaggle notebook with Internet and two T4 GPUs.")
    if PROFILE not in ("full", "lean", "smoke", "overfit"):
        raise ValueError("Check PROFILE.")
    if TRAIN_STEPS is not None and (type(TRAIN_STEPS) is not int or TRAIN_STEPS < 1):
        raise ValueError("Use a positive TRAIN_STEPS or None.")
    paths = [DATASET_PATH] if isinstance(DATASET_PATH, str) else DATASET_PATH
    paths = list(dict.fromkeys(str(x).strip().rstrip("/") for x in paths if str(x).strip()))
    for name in paths:
        f = Path(name)
        if re.fullmatch(r"[\w-]+/[\w.-]+", name) and ".." not in name:
            continue
        if not (f.is_absolute() and f.resolve().is_relative_to(Path("/kaggle/input"))
                and (f.is_dir() or (f.is_file() and f.suffix.lower() == ".zip"))):
            raise ValueError("Check DATASET_PATH. Copy the mounted folder or ZIP path from Add Input.")
    flags = [x for name in paths for x in ("--dataset", name)]
    root = Path("/kaggle/temp")
    root.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="lab-", dir=root))
    env = dict(os.environ, TMPDIR=str(root), GIT_TERMINAL_PROMPT="0",
               PYTHONDONTWRITEBYTECODE="1", PIP_NO_CACHE_DIR="1",
               LAB_KAGGLE_BACKUP="1" if KAGGLE_BACKUP else "0")
    if TRAIN_STEPS is not None:
        env["LAB_TRAIN_STEPS"] = str(int(TRAIN_STEPS))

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

    def read_server(pipe, state):
        for line in iter(lambda: pipe.readline(4096), b""):
            if line.startswith(b"Open the private lab link"):
                m = re.search(rb"https://[a-z0-9-]+\.trycloudflare\.com/\?token=[\w-]+", line)
                if m:
                    state["url"] = m[0].decode()
            elif b"Select GPU" in line:
                state["error"] = "Select GPU T4 x2 and restart the session."
            elif b"Another controller" in line:
                state["error"] = "Stop the previous lab cell first."
            elif b"Insufficient temporary disk" in line:
                state["error"] = "Free space in /kaggle/temp and retry."
            elif b"ModuleNotFoundError" in line or b"ImportError" in line:
                state["error"] = "Package import failed. Try a fresh Kaggle GPU session."
            elif b"Tunnel startup failed" in line or b"No tunnel connection" in line:
                state["error"] = "Tunnel unavailable. Check Internet and Cloudflare access."
            elif any(tag in line for tag in (b"Error:", b"Traceback", b"Address already in use", b"OSError:")):
                text = line.decode(errors="replace").strip()
                text = re.sub(r"https?://\S+", "[URL]", text)
                text = re.sub(r"(?i)(token|key|bearer)=[\w.-]+", r"\1=[REDACTED]", text)
                if "error" not in state and text and "Traceback" not in text:
                    state["last_error"] = text[:160]

    show("Connecting to GitHub…")
    git("clone", "-q", "--depth=1", "-b", "main", REPO, ".")
    current = git("rev-parse", "HEAD")
    version = [current, ""]
    stop = threading.Event()

    def watch():
        delay = POLL
        while not stop.wait(delay):
            started = time.monotonic()
            try:
                git("fetch", "-q", "--no-tags", "origin", "main")
                version[:] = [git("rev-parse", "FETCH_HEAD"), ""]
            except (sp.SubprocessError, OSError):
                version[1] = "GitHub unreachable · retrying"
            delay = max(1, POLL - (time.monotonic() - started))

    threading.Thread(target=watch, daemon=True).start()
    local = requests.Session()
    local.trust_env = False
    installed = previous = failed = None
    try:
        while True:
            p, state, live = None, {}, False
            try:
                show("Checking dependencies…")
                req = (folder / "requirements.txt").read_bytes()
                if installed != req:
                    installed = None
                    sp.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                           cwd=folder, env=env, stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                           check=True, timeout=1200)
                    installed = req
                port = yaml.safe_load((folder / "configs/lab.yaml").read_text())["server"]["port"]
                base = f"http://127.0.0.1:{port}/api/"
                show("Checking GPUs and connecting the private URL…")
                p = sp.Popen([sys.executable, "-u", "run.py", "ui", "--tunnel",
                              "--profile", PROFILE, *flags], cwd=folder, env=env,
                             stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True)
                threading.Thread(target=read_server, args=(p.stdout, state), daemon=True).start()
                deadline = time.monotonic() + 600
                cursor, seen = 0, ""
                while p.poll() is None:
                    if not live and time.monotonic() > deadline:
                        raise RuntimeError("Startup timed out. Check GPU and Internet access.")
                    url = state.get("url")
                    if not url:
                        time.sleep(0.5)
                        continue
                    if not live:
                        show("Connecting to the dataset service…", url)
                    def api(path):
                        r = local.get(base + path, timeout=6, allow_redirects=False,
                                      cookies={"lab": url.split("?token=")[1]})
                        r.raise_for_status()
                        return r.json()
                    try:
                        s = api(f"status?compact=true&cursor={cursor}&seen={seen}")
                        rows = api("datasets")
                        cursor, seen = s.get("cursor", 0), s.get("seen", "")
                    except (requests.RequestException, ValueError):
                        show("Reconnecting to the lab…", url)
                        time.sleep(3)
                        continue
                    live = True
                    new, warning = version
                    update = new not in (current, failed)
                    scan = any(r["state"] == "scanning" for r in rows)
                    if update and not (s["job"] or scan or s.get("busy")):
                        token = url.split("?token=")[1]
                        try:
                            claim = local.post(base + "update/claim", json={}, timeout=6,
                                               allow_redirects=False, cookies={"lab": token},
                                               headers={"X-Lab-Update": token})
                            if claim.status_code == 200:
                                show("Applying GitHub update…")
                                break
                        except requests.RequestException:
                            pass
                    note = warning or ("Update queued until idle" if update else
                                       "Update rolled back" if new == failed else f"GitHub · {current[:8]} · {POLL}s")
                    chosen = [r for r in rows if not paths or r["id"] in paths]
                    n = sum(r["images"] for r in chosen)
                    done = total = 0
                    backup = s.get("backup", {})
                    if backup.get("error"):
                        note = backup["error"]
                    elif backup.get("state") == "verified":
                        note += " · Private Kaggle backup verified at step " + str(backup["step"])
                    if s.get("resuming"):
                        label = "Checking interrupted work…"
                    elif s.get("error") and not s["job"]:
                        label, total = "Job interrupted · see the lab logs", 1
                    elif s["job"] == "prepare":
                        stage = s["prep"]
                        done, total = stage["done"], stage["total"]
                        label = stage["stage"].capitalize()
                    elif s["job"] == "backup" or backup.get("state") == "uploading" and s["job"] == "train" and s["step"] >= s["total"]:
                        label = "Saving private Kaggle backup…"
                    elif s["job"] == "train":
                        label, done, total = "Training", s["step"], s["total"]
                    elif s["job"]:
                        label = "Generating image…"
                    elif s.get("prep", {}).get("stage") == "failed":
                        label, total = "Preparation interrupted · retry in Datasets", 1
                        if s["prep"].get("error"):
                            note = str(s["prep"]["error"])[:140]
                    elif backup.get("pending"):
                        label = "Local save kept · retry Kaggle backup in Training"
                    elif backup.get("model"):
                        label, done, total = "Finished · private model uploaded", 1, 1
                    elif len(chosen) < len(paths) or any(r["state"] == "failed" for r in chosen):
                        label = "Input unavailable · check Datasets in the lab"
                    elif any(r["state"] == "scanning" for r in chosen):
                        label = f"Scanning · {n:,} images found"
                    else:
                        label = f"{n:,} images indexed" if n else "No images found · check Add Input"
                        done = total = 1
                    if total > 1:
                        label += f" · {done:,} / {total:,}"
                    show(label, url, done, total, note)
                    time.sleep(3)
                else:
                    fallback = state.get("last_error") or "Lab stopped. Check GPU, disk and tunnel access."
                    raise RuntimeError(state.get("error", fallback))
            except Exception:
                if previous is None or live:
                    raise
                failed, new = current, previous
                show("Restoring the previous version…")
            finally:
                if p and p.poll() is None:
                    p.send_signal(signal.SIGINT)
                    try:
                        p.wait(timeout=30)
                    except sp.TimeoutExpired:
                        p.kill()
                        p.wait(timeout=10)
            git("checkout", "-q", "--detach", new)
            previous, current = (None if failed == current else current), new
    finally:
        stop.set()
        local.close()

try:
    launch_lab()
except KeyboardInterrupt:
    show("Lab stopped", done=1, total=1)
except (RuntimeError, ValueError) as e:
    show(str(e)[:160], done=0, total=1)
except sp.CalledProcessError as e:
    show("GitHub access failed." if e.cmd[0] == "git" else "Dependency installation failed. Check Internet and scratch space.", total=1)
except Exception as e:
    show(f"Setup failed ({type(e).__name__}). Check GitHub, Internet and disk space.", total=1)
