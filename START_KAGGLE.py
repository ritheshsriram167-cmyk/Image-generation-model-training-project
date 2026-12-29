# ============================================================
# IMAGE TRAINING LAB — LIVE KAGGLE LAUNCHER
# ============================================================

# PASTE YOUR DATASET PATH BETWEEN THESE QUOTES (leave empty for auto-discovery)
DATASET_PATH = "/kaggle/input/datasets/starktony45/image-dataset/train2014"

PROFILE = "full"
# full    = T4-DiT-v2 · SC-HFR Latent · WSD · AB2 · 3-Tier Labels · 10-min MEGA Sync (3h Guard)
# lean    = CPU AdamW + CPU EMA + gradient checkpointing (lower VRAM)
# smoke   = Quick 50-step check
# overfit = Small learning test (16 imgs, CFG=1.0, zero dropout/short/med/flips)

IMAGE_SIZE = None           # Optional fixed size: 128, 192, 256, 384, or 512 (None = config default)
TRAIN_STEPS = None          # Optional int (overrides cycles with exact optimizer steps)
CYCLES = None               # Optional int or "max"
SESSION_MAX_HOURS = 3.0     # Kaggle 3h shutdown guard (flushes checkpoint + specs + calibration before cutoff)
POLL = 10                   # GitHub check interval (seconds)
STATUS_PRINT_SECONDS = 300  # Print full status summary every 5 minutes (300 s)

REPO = "https://github.com/ritheshsriram167-cmyk/Image-generation-model-training-project.git"

# ============================================================
# AUTOMATIC SYSTEM
# ============================================================

import os
import re
import sys
import time
import signal
import tempfile
import threading
import subprocess as sp
from collections import deque
from html import escape
from pathlib import Path

import requests
import yaml
from IPython.display import HTML, clear_output, display

REPO = os.environ.get("LAB_REPO_URL", REPO).strip()
clear_output(wait=False)
panel = display(HTML("Starting Image Training Lab…"), display_id=True)
last_card = None


def _scrub(text: str, token: str = "") -> str:
    s = str(text or "")
    if token and len(token) >= 4:
        s = s.replace(token, "[REDACTED]")
    s = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED]", s)
    s = re.sub(r"hf_[A-Za-z0-9_-]{8,}", "[REDACTED]", s)
    s = re.sub(r"(?i)(token|password|passwd|authorization|api[_-]?key|secret)([:= ]+)[^\s,;\"']+", r"\1\2[REDACTED]", s)
    return " ".join(s.split())[:240]


def _hydrate_kaggle_secrets() -> list[str]:
    """Scan Kaggle Secrets into env (names logged ONLY; values are never printed)."""
    found: list[str] = []
    groups = {
        "MEGA_EMAIL": ("MEGA_EMAIL", "MEGA_MAIL", "Mega_Email", "Mega_mail", "Mega mail", "mega_email", "mega_mail"),
        "MEGA_PASSWORD": ("MEGA_PASSWORD", "MEGA_PASS", "Mega_Password", "Mega_password", "Mega password", "mega_password"),
        "MEGA": ("MEGA", "Mega", "mega"),
        "MEGA_FOLDER": ("MEGA_FOLDER", "Mega_Folder"),
        "KAGGLE_API_TOKEN": ("KAGGLE_API_TOKEN", "KAGGLE_TOKEN"),
        "KAGGLE_USERNAME": ("KAGGLE_USERNAME", "Kaggle_Username"),
        "KAGGLE_KEY": ("KAGGLE_KEY", "Kaggle_Key", "kaggle_key"),
        "KAGGLE_KERNEL_SLUG": ("KAGGLE_KERNEL_SLUG", "LAB_AUTO_RESUME_KERNEL"),
        "HF_TOKEN": ("HF_TOKEN",),
        "NTFY_TOPIC": ("NTFY_TOPIC",),
        "DISCORD_WEBHOOK_URL": ("DISCORD_WEBHOOK_URL",),
        "TELEGRAM_BOT_TOKEN": ("TELEGRAM_BOT_TOKEN",),
        "TELEGRAM_CHAT_ID": ("TELEGRAM_CHAT_ID",),
        "WEBHOOK_URL": ("WEBHOOK_URL", "LAB_WEBHOOK_URL"),
    }
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        client = None
    for canonical, candidates in groups.items():
        if os.getenv(canonical, "").strip():
            found.append(canonical)
            continue
        if client is None:
            continue
        for name in candidates:
            try:
                val = client.get_secret(name)
                if isinstance(val, str) and val.strip():
                    os.environ[canonical] = val.strip()
                    found.append(name)
                    break
            except Exception:
                continue
    return found


def show(text: str, url: str = "", done: int = 0, total: int = 0, note: str = "") -> None:
    global last_card
    key = (text, url, done, total, note)
    if key == last_card:
        return
    last_card = key
    value = f'max="{total}" value="{done}"' if total else ""
    link = (
        f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
        f'Open Image Training Lab ↗</a><br>'
    ) if url else ""
    card = HTML(f"""
    <div style="max-width:660px;padding:20px;border-radius:16px;background:#edf5ff;border:1px solid #c5ddfa;font-family:Arial,sans-serif;color:#12365e;">
        <div style="font-size:20px;font-weight:bold;margin-bottom:14px;">Image Training Lab</div>
        <div style="margin-bottom:12px;font-size:16px;">{link}</div>
        <div style="margin-bottom:10px"><b>{escape(text)}</b></div>
        <progress style="width:100%;height:16px;accent-color:#1479ef;" {value}></progress>
        <div style="margin-top:10px;font-size:12px;color:#496789;">{escape(note)}</div>
    </div>
    """)
    if panel is None:
        clear_output(wait=True)
        display(card)
    else:
        panel.update(card)


def build_runtime_config(folder: Path) -> tuple[Path, int]:
    cfg_path = folder / "configs" / "default.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}. Ensure the latest repo commit is pushed to GitHub.")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if IMAGE_SIZE is not None:
        sz = int(IMAGE_SIZE)
        if sz not in (128, 192, 256, 320, 360, 384, 480, 512):
            raise ValueError("IMAGE_SIZE must be one of 128, 192, 256, 320, 360, 384, 480, 512.")
        cfg["data"]["image_size"] = sz
        cfg["model"]["latent"] = sz // 8
    if PROFILE == "lean":
        cfg["train"].update(optimizer_cpu=True, ema_cpu=True, grad_checkpointing=True)
        cfg["data"]["work_unit_images"] = 256
    elif PROFILE == "smoke":
        cfg["train"].update(
            cycles=None, total_steps=50, warmup_steps=5,
            checkpoint_every=25, eval_every=25, score_every=25, kid_every=0,
        )
        cfg["sample"]["steps"] = 10
    elif PROFILE == "overfit":
        cfg["train"].update(
            cycles=None, total_steps=3000, warmup_steps=100,
            caption_dropout=0.0, short_caption_ratio=0.0, medium_caption_ratio=0.0,
            checkpoint_every=250, eval_every=250, kid_every=0,
        )
        cfg["sample"]["guidance"] = 1.0
        cfg["data"]["flips"] = False
    if CYCLES is not None:
        cfg["train"]["cycles"] = "max" if CYCLES == "max" else int(CYCLES)
    if TRAIN_STEPS is not None:
        cfg["train"]["cycles"] = None
        cfg["train"]["total_steps"] = int(TRAIN_STEPS)
    cfg.setdefault("session", {})["max_hours"] = float(SESSION_MAX_HOURS)
    cfg["session"].setdefault("stop_margin_minutes", 15)
    out = folder / ".launcher_cfg.yaml"
    out.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return out, int(cfg["server"]["port"])


def print_full_status(
    status: dict,
    datasets: list[dict],
    url: str,
    current: str,
    started_at: float,
    warning: str = "",
) -> None:
    elapsed = int(time.monotonic() - started_at)
    h, rem = divmod(elapsed, 3600)
    m, s = divmod(rem, 60)
    prep = status.get("prep") or {}
    counts = prep.get("counts") or {}
    perf = status.get("perf") or {}
    proj = status.get("project") or {}
    mg = status.get("mega") or {}
    mg_st = mg.get("storage") or {}
    kg = status.get("kaggle_guard") or {}
    sess = status.get("session") or {}
    res = status.get("results") or {}
    gpu = status.get("gpu")
    gpu_txt = " / ".join(f"{v}%" for v in gpu) if gpu else "N/A"
    mem = perf.get("gpu_mem") or status.get("memory")
    mem_txt = " / ".join(str(v) for v in mem) if mem else "N/A"
    indexed = sum(int(d.get("images", 0)) for d in datasets)
    rem_s = sess.get("remaining_s")
    rem_txt = f"{int(rem_s) // 3600:02d}:{(int(rem_s) % 3600) // 60:02d}" if rem_s is not None else "N/A"
    print("=" * 72, flush=True)
    print(
        f"[STATUS {time.strftime('%H:%M:%S')}] Uptime: {h:02d}:{m:02d}:{s:02d} | "
        f"3h Guard Left: {rem_txt} | Commit: {current[:8]}" + (f" ({warning})" if warning else ""),
        flush=True,
    )
    print(f"Web UI URL (private): {url or 'not ready yet'}", flush=True)
    print(
        f"Project: {proj.get('name') or 'none'} | Fixed Size: {status.get('image_size', 256)}x{status.get('image_size', 256)} | "
        f"Version: {mg.get('latest_version') or 'v0000'} ({mg.get('version_count', 0)} saved) | Loss={status.get('active_loss') or status.get('default_loss_type')}",
        flush=True,
    )
    print(
        f"MEGA Storage: connected={bool(mg.get('connected'))} | account={mg.get('email') or 'N/A'} | "
        f"used={mg_st.get('used_label', 'N/A')} / {mg_st.get('total_label', 'N/A')} "
        f"(free={mg_st.get('free_label', 'N/A')}) | folder=/{mg.get('folder_name', 'ImageTrainingLab')} | "
        f"error={mg.get('error') or 'none'}",
        flush=True,
    )
    print(
        f"Kaggle Guard: api_verified={bool(kg.get('api_verified'))} | "
        f"auto_resume={bool(kg.get('auto_resume_enabled'))} | "
        f"secrets={', '.join(kg.get('found_secret_names') or []) or 'none'}",
        flush=True,
    )
    print(
        f"Stage: {status.get('stage', 'unknown')} | Job: {status.get('job') or 'idle'} | "
        f"Busy: {bool(status.get('busy'))} | Checkpoint: {status.get('checkpoint') or 'none'}",
        flush=True,
    )
    print(
        f"Datasets: {len(datasets)} source(s), {indexed:,} images indexed | "
        f"Confirmed: {(status.get('plan') or {}).get('count', 'none')}",
        flush=True,
    )
    print(
        f"Prep (3-tier): {prep.get('stage', 'not_started')} | "
        f"found={counts.get('found', 0):,} cleaned={counts.get('cleaned', 0):,} "
        f"captioned={counts.get('captioned', 0):,} encoded={counts.get('encoded', 0):,} "
        f"kept={counts.get('kept', 0):,} rejected={counts.get('rejected', 0):,}"
        + (f" | ETA={prep['eta']}" if prep.get("eta") else ""),
        flush=True,
    )
    print(
        f"Train: step={status.get('step', 0):,}/{status.get('total', 0):,} | "
        f"loss={status.get('loss')} | val={status.get('val')} | "
        f"siglip={status.get('clip')} | kid={status.get('kid')} | "
        f"CQI={res.get('cqi')} | L-CQI={res.get('l_cqi')}",
        flush=True,
    )
    print(
        f"Speed: {perf.get('images_per_sec', 0)} img/s | "
        f"data_wait={perf.get('data_wait_pct', 0)}% | ETA={status.get('eta') or 'N/A'}",
        flush=True,
    )
    print(
        f"Hardware: GPU={gpu_txt} | VRAM(GiB)={mem_txt} | "
        f"CPU={perf.get('cpu_pct', 'N/A')}% | FreeDisk={perf.get('free_gb', 'N/A')} GiB | "
        f"Bottleneck={perf.get('bottleneck') or 'none'}",
        flush=True,
    )
    if status.get("error"):
        print(f"Error: {status['error']}", flush=True)
    print("=" * 72, flush=True)


def launch_lab() -> None:
    if os.name != "posix" or not Path("/kaggle/input").is_dir():
        raise ValueError("Run inside Kaggle with Internet and GPU T4 x2 enabled.")
    if PROFILE not in ("full", "lean", "smoke", "overfit"):
        raise ValueError("Invalid training profile.")
    if TRAIN_STEPS is not None and (type(TRAIN_STEPS) is not int or TRAIN_STEPS < 1):
        raise ValueError("Invalid TRAIN_STEPS value.")
    if CYCLES is not None and CYCLES != "max" and (type(CYCLES) is not int or CYCLES < 1):
        raise ValueError("Invalid CYCLES value (use a positive int or 'max').")

    paths = [DATASET_PATH] if isinstance(DATASET_PATH, str) else list(DATASET_PATH)
    paths = list(dict.fromkeys(str(x).strip().rstrip("/") for x in paths if str(x).strip()))
    for name in paths:
        f = Path(name)
        if re.fullmatch(r"[\w-]+/[\w.-]+", name) and ".." not in name:
            continue
        if not (
            f.is_absolute()
            and f.resolve().is_relative_to(Path("/kaggle/input"))
            and (f.is_dir() or (f.is_file() and f.suffix.lower() == ".zip"))
        ):
            raise ValueError("Invalid DATASET_PATH. Copy your dataset folder path from Kaggle.")

    flags = [val for name in paths for val in ("--dataset", name)]
    found_secrets = _hydrate_kaggle_secrets()
    print(f"[SECRETS] Detected Kaggle secrets ({len(found_secrets)}): {', '.join(found_secrets) or 'none'}", flush=True)
    root = Path("/kaggle/temp")
    root.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="lab-", dir=root))
    env = dict(
        os.environ,
        TMPDIR=str(root),
        GIT_TERMINAL_PROMPT="0",
        PYTHONDONTWRITEBYTECODE="1",
        PIP_NO_CACHE_DIR="1",
    )
    git_lock = threading.Lock()
    started_at = time.monotonic()

    def git(*args: str) -> str:
        with git_lock:
            res = sp.run(
                ["git", *args], cwd=folder, env=env,
                stdout=sp.PIPE, stderr=sp.PIPE, timeout=90, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"git {args[0]} failed: {_scrub(res.stderr or res.stdout)}")
            return res.stdout.strip()

    def read_server(pipe, state: dict) -> None:
        tail = state.setdefault("tail", deque(maxlen=25))
        for raw in iter(lambda: pipe.readline(4096), b""):
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            if "Open the private lab link" in text:
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com/\?token=[\w-]+", text)
                if m:
                    state["url"] = m[0]
                    state["token"] = m[0].split("?token=", 1)[1].strip()
                    print(f"[LINK] {m[0]}", flush=True)
                continue
            cleaned = _scrub(text, state.get("token", ""))
            tail.append(cleaned)
            if "Select GPU" in text:
                state["error"] = "Select GPU T4 x2 and restart."
            elif "Another controller" in text:
                state["error"] = "Stop the previous launcher cell or restart the Kaggle session first."
            elif "Low scratch disk" in text or "Insufficient temporary disk" in text:
                state["error"] = "Insufficient Kaggle temporary storage."
            elif "ModuleNotFoundError" in text or "ImportError" in text:
                state["error"] = f"Dependency error: {cleaned}"
            elif "Address already in use" in text:
                state["error"] = "Port 8000 is already in use. Stop the previous cell first."
            elif "Tunnel ERR:" in text or "Tunnel did not register" in text or "checksum mismatch" in text:
                print(f"[TUNNEL] {cleaned}", flush=True)

    show("Connecting to GitHub…")
    git("clone", "-q", "--depth=1", "-b", "main", REPO, ".")
    current = git("rev-parse", "HEAD")
    print(f"[SETUP] Cloned {REPO} @ {current[:8]} into {folder}", flush=True)
    has_v2 = "api/ping" in (folder / "src" / "server" / "api.py").read_text(encoding="utf-8", errors="replace")
    print(f"[SETUP] Connection engine: {'v2-stable (CPU-0 ctrl + one-time scan + /api/ping + 25s timeout)' if has_v2 else 'LEGACY COMMIT — push latest local edits to GitHub main!'}", flush=True)
    version = [current, ""]
    stop = threading.Event()
    def _on_sigterm(*_):
        print("[SHUTDOWN] SIGTERM received; triggering graceful checkpoint + MEGA handoff…", flush=True)
        stop.set()
        raise KeyboardInterrupt()
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sigterm)

    def watch() -> None:
        delay = POLL
        while not stop.wait(delay):
            t0 = time.monotonic()
            try:
                git("fetch", "-q", "--no-tags", "origin", "main")
                version[:] = [git("rev-parse", "FETCH_HEAD"), ""]
            except (RuntimeError, sp.SubprocessError, OSError):
                version[1] = "GitHub unreachable · retrying"
            delay = max(1, POLL - (time.monotonic() - t0))

    threading.Thread(target=watch, daemon=True).start()
    local = requests.Session()
    local.trust_env = False
    installed = previous = failed = None
    next_status_print = 0.0
    next_dataset_poll = 0.0
    last_status: dict = {}
    last_datasets: list[dict] = []
    state: dict = {}

    try:
        while True:
            process = None
            state = {}
            live = False
            try:
                show("Checking and installing dependencies…")
                requirements = (folder / "requirements.txt").read_bytes()
                if installed != requirements:
                    installed = None
                    pip_res = sp.run(
                        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q", "-r", "requirements.txt"],
                        cwd=folder, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, timeout=1200,
                    )
                    if pip_res.returncode != 0:
                        tail = " | ".join(pip_res.stdout.splitlines()[-5:])
                        raise RuntimeError(f"pip install failed: {_scrub(tail)}")
                    installed = requirements

                cfg_file, port = build_runtime_config(folder)
                base = f"http://127.0.0.1:{port}/api/"
                show("Checking GPUs and opening Cloudflare tunnel…")

                process = sp.Popen(
                    [sys.executable, "-u", "run.py", "serve", "--tunnel", "--config", str(cfg_file), *flags],
                    cwd=folder, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True,
                )
                reader_t = threading.Thread(target=read_server, args=(process.stdout, state), daemon=True)
                reader_t.start()

                deadline = time.monotonic() + 600
                next_wait_log = time.monotonic() + 60
                cursor = 0
                seen = ""
                last_url_shown = ""

                while process.poll() is None:
                    now = time.monotonic()
                    url = state.get("url", "")
                    token = state.get("token", "")
                    if not url:
                        if now > deadline:
                            tail = "\n".join(state.get("tail", []))
                            raise RuntimeError(f"Timed out waiting for tunnel URL. Last output:\n{tail}")
                        if now >= next_wait_log:
                            print(f"[WAIT {time.strftime('%H:%M:%S')}] Still waiting for Cloudflare tunnel URL…", flush=True)
                            next_wait_log = now + 60
                        time.sleep(0.5)
                        continue

                    if url != last_url_shown:
                        last_url_shown = url
                        show("Connecting to dataset service…", url)
                        next_status_print = 0.0

                    def api(path: str, timeout_s: float = 25.0):
                        resp = local.get(
                            base + path, timeout=timeout_s, allow_redirects=False,
                            cookies={"lab_v2_token": token},
                        )
                        resp.raise_for_status()
                        return resp.json()

                    try:
                        from urllib.parse import quote
                        status = api(f"status?cursor={cursor}&seen={quote(str(seen), safe='')}", timeout_s=25.0)
                        new_v, _warn_v = version
                        pending_upd = new_v not in (current, failed)
                        was_scanning = any(item.get("state") == "scanning" for item in last_datasets)
                        # Only poll /api/datasets when needed (initial, scanning, update check, or status print).
                        if (not last_datasets) or pending_upd or (was_scanning and now >= next_dataset_poll) or now >= next_status_print:
                            try:
                                last_datasets = api("datasets", timeout_s=15.0)
                            except (requests.RequestException, ValueError):
                                pass
                            next_dataset_poll = now + 10.0
                        datasets = last_datasets
                        cursor = status.get("cursor", 0)
                        seen = status.get("seen", "")
                        last_status = status
                    except (requests.RequestException, ValueError) as exc:
                        ping_state = "down"
                        try:
                            if api("ping", timeout_s=5.0).get("ok"):
                                ping_state = "alive-slow-status"
                        except Exception:
                            pass
                        show(f"Reconnecting to the lab… ({type(exc).__name__} · {ping_state})", url)
                        if now >= next_status_print:
                            print(f"[STATUS {time.strftime('%H:%M:%S')}] API unreachable ({ping_state}): {_scrub(exc, token)}", flush=True)
                            next_status_print = now + STATUS_PRINT_SECONDS
                        time.sleep(3)
                        continue

                    live = True
                    new, warning = version
                    update = new not in (current, failed)
                    scanning = any(item["state"] == "scanning" for item in datasets)
                    active_stage = status.get("stage") in ("listing", "processing", "verifying", "training")
                    if update and not (status.get("job") or status.get("busy") or active_stage or scanning):
                        show("Applying GitHub update…", url)
                        print("[UPDATE] Idle detected; applying GitHub update…", flush=True)
                        break

                    if now >= next_status_print:
                        print_full_status(status, datasets, url, current, started_at, warning)
                        next_status_print = now + STATUS_PRINT_SECONDS

                    note = warning or (
                        "Update queued until idle" if update
                        else "Update rolled back" if new == failed
                        else f"GitHub · {current[:8]} · Status every {STATUS_PRINT_SECONDS // 60}m"
                    )
                    done = total = 0
                    if status.get("error") and not status.get("job"):
                        label, total = "Job interrupted · check lab logs", 1
                    elif status.get("job") == "prepare":
                        st_prep = status.get("prep", {})
                        done, total = int(st_prep.get("done", 0)), int(st_prep.get("total", 0))
                        label = str(st_prep.get("stage", "preparing")).capitalize()
                    elif status.get("job") == "train":
                        label, done, total = "Training model", int(status.get("step", 0)), int(status.get("total", 0))
                    elif status.get("job"):
                        label = "Generating image…"
                    else:
                        label = "Ready"
                        done = total = 1
                    show(label, url, done, total, note)
                    time.sleep(3)
                else:
                    reader_t.join(timeout=3.0)
                    tail = "\n".join(state.get("tail", []))
                    err_msg = state.get("error") or f"Lab exited with code {process.returncode}."
                    if tail:
                        print(f"[SERVER TAIL]\n{tail}", flush=True)
                    raise RuntimeError(err_msg)
            except Exception:
                if previous is None or live:
                    raise
                failed = current
                new = previous
                show("Restoring previous working version…")
            finally:
                if process and process.poll() is None:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGINT)
                        process.wait(timeout=45)
                    except (OSError, sp.TimeoutExpired):
                        try:
                            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                            process.wait(timeout=10)
                        except (OSError, sp.TimeoutExpired):
                            try:
                                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                            except OSError:
                                try:
                                    process.kill()
                                except OSError:
                                    pass
                            try:
                                process.wait(timeout=10)
                            except (OSError, sp.TimeoutExpired):
                                pass
            git("checkout", "-q", "--detach", new)
            previous, current = (None if failed == current else current), new
    finally:
        if last_status:
            print_full_status(last_status, last_datasets, state.get("url", ""), current, started_at, "exiting")
        stop.set()
        local.close()


try:
    launch_lab()
except KeyboardInterrupt:
    show("Image Training Lab stopped", done=1, total=1)
    print("[STOP] Stopped by user.", flush=True)
except Exception as error:
    msg = _scrub(f"{type(error).__name__}: {error}")
    show(msg, done=0, total=1)
    print(f"[ERROR] {error}", flush=True)
