# ============================================================
# IMAGE TRAINING LAB — KAGGLE JUPYTER BRIDGE LAUNCHER (v2-stable)
# ZERO Cloudflare · ZERO Loading Animation · Dedicated CPU 0 Control
# ============================================================

# PASTE YOUR DATASET PATH BETWEEN THESE QUOTES (leave "" for auto-discovery)
DATASET_PATH = "/kaggle/input/datasets/starktony45/image-dataset/train2014"

PROFILE = "full"
# full    = NN4 U-MemDiT ~200M, SC-HFR, 1x backward, WSD, AM2-PC
# lean    = CPU AdamW + CPU EMA + gradient checkpointing (lower VRAM)
# smoke   = Quick 50-step check
# overfit = Small learning test (16 imgs, CFG=1.0, zero dropout/flips)

IMAGE_SIZE = None           # Optional fixed size: 128, 192, 256, 320, 360, 384, 480, or 512 (None = config default)
TRAIN_STEPS = None          # Optional int (overrides cycles with exact optimizer steps)
CYCLES = None               # Optional int or "max" (overrides the default 150 cycles)
SESSION_MAX_HOURS = 0.0     # Disable the lab timer even on older checkouts. None uses the project setting.
USE_TUNNEL = False          # False = ZERO Cloudflare! Connect via official Kaggle Jupyter Server + START_LOCAL.bat
ENABLE_NOTIFICATION_SECRETS = False  # True to read optional alert credentials once on launch
POLL = 10                   # GitHub main branch only. Secrets are read once per launch.
STATUS_PRINT_SECONDS = 300  # Print full status summary every 5 minutes (300 s)

REPO = "https://github.com/ritheshsriram167-cmyk/Image-generation-model-training-project.git"

# ============================================================
# AUTOMATIC SYSTEM
# ============================================================

import json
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
from urllib.parse import quote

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


# Project recovery gets first access, before optional or Kaggle API lookups.
CORE_SECRET_LABELS = ("HF_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME")
SECRET_LABELS = ("HF_TOKEN", "HF_REPO_ID", "KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_KERNEL_SLUG", "KAGGLE_API_TOKEN")
HF_ENV_NAMES = ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_API_TOKEN", "Hf_Token", "hf_token")
if ENABLE_NOTIFICATION_SECRETS:
    SECRET_LABELS += ("NTFY_TOPIC", "DISCORD_WEBHOOK_URL", "TELEGRAM_BOT_TOKEN",
                      "TELEGRAM_CHAT_ID", "WEBHOOK_URL", "LAB_WEBHOOK_URL")
SUPPORTED_IMAGE_SIZES = (128, 192, 256, 320, 360, 384, 480, 512)


def _lookup_error(exc):
    # Never print exception bodies from the secret service.
    # The SDK may wrap an HTTP error inside a generic ConnectionError.
    codes, messages = set(), []
    cause = exc
    seen = set()
    for _ in range(6):
        if cause is None or id(cause) in seen:
            break
        seen.add(id(cause))
        response = getattr(cause, "response", None)
        codes.update(str(getattr(obj, field, "")) for obj, field in (
            (cause, "code"), (cause, "status_code"), (response, "status_code"),
        ))
        messages.append(str(cause).lower())
        cause = cause.__cause__ or cause.__context__
    msg = " ".join(messages)
    if "429" in codes or re.search(r"\b429\b|rate[ _-]?limit|too many requests|resource.exhausted", msg):
        return "rate_limited"
    if codes & {"401", "403"} or type(exc).__name__ == "CredentialError":
        return "denied"
    if "404" in codes or isinstance(exc, KeyError) or type(exc).__name__ == "NotFoundError" or any(
        word in msg for word in ("no user secrets exist", "no user secret exists", "not attached", "secret not found")
    ):
        return "missing"
    if isinstance(exc, TimeoutError) or "timeout" in msg or "timed out" in msg:
        return "timeout"
    return "unavailable"


def _read_once(client, key):
    # One outstanding request at most. Stop the pass if the SDK hangs.
    result = ("", "unavailable")
    def read():
        nonlocal result
        try:
            raw = client.get_secret(key)
            if isinstance(raw, str) and raw.strip() and "\x00" not in raw:
                result = (raw.strip(), "found")
            else:
                result = ("", "invalid")
        except Exception as exc:
            result = ("", _lookup_error(exc))
    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(timeout=15)
    return ("", "timeout") if worker.is_alive() else result


def _startup_secrets():
    """One pass per launch. Retain only an in-memory copy for the lab and its restarts."""
    values, states = {}, {}
    blocked = ""
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception as exc:
        blocked = _lookup_error(exc)

    print("[SECRETS] One startup check · no periodic lookups", flush=True)
    for key in SECRET_LABELS:
        state = blocked
        if key in ("HF_TOKEN", "HF_REPO_ID"):
            for name in (HF_ENV_NAMES if key == "HF_TOKEN" else (key,)):
                existing = re.sub(r"[\ufeff\u200b-\u200d\u2060]", "", os.getenv(name, "")).strip()
                if existing:
                    values[key], state = existing, "env"
                    break
        if not blocked and key not in values:
            value, state = _read_once(client, key)
            if state == "found":
                values[key] = value
            elif state in ("rate_limited", "timeout"):
                blocked = state
        if key not in values:
            fallback = os.getenv(key, "")
            if fallback.strip():
                values[key] = fallback.strip()
                state = "env"
        states[key] = state
        result = {
            "found": "✓ enabled and readable", "env": "✓ using an existing environment value",
            "missing": "✗ label not attached", "invalid": "✗ empty or invalid",
            "denied": "? access denied", "timeout": "? check stopped by timeout",
            "rate_limited": "? check stopped by rate limit", "unavailable": "? service unavailable",
        }[state]
        print(f"[SECRETS] {key}  {result}", flush=True)
    if all(states.get(k) in ("found", "env") for k in CORE_SECRET_LABELS):
        print("[SECRETS] ✓ All core labels are readable. Account connections are checked once.", flush=True)
    if blocked == "rate_limited":
        print("[SECRETS] No automatic retries. Wait for Kaggle's limit to clear before rerunning.", flush=True)
    elif blocked == "timeout":
        print("[SECRETS] Kaggle did not respond in time. Remaining checks skipped. No automatic retries.", flush=True)
    elif any(k not in values for k in CORE_SECRET_LABELS):
        print("[SECRETS] Check the labels and notebook access above, then rerun the cell to check again.", flush=True)
    if values.get("KAGGLE_KEY", "").startswith("KGAT_"):
        tok = values.pop("KAGGLE_KEY")
        values.setdefault("KAGGLE_API_TOKEN", tok)
    # Only status and timestamp go into this marker. It also disables backend polling.
    values["LAB_SECRET_SNAPSHOT"] = json.dumps({"checked": time.time(), "labels": states})
    return values


def show(text: str, url: str = "", done: int = 0, total: int = 0, note: str = "", extra: str = "") -> None:
    """Static numeric status card — ZERO bouncing/indeterminate loading animation."""
    global last_card
    pct = max(0.0, min(100.0, (100.0 * done / total) if total > 0 else 0.0))
    counts_txt = f"{done:,} / {total:,} ({pct:.1f}%)" if total > 0 else (f"{done:,}" if done > 0 else "0 / 0")
    key = (text, url, done, total, note, extra)
    if key == last_card:
        return
    last_card = key
    link = (
        f'<div style="margin-bottom:10px;font-size:15px;"><a href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
        f'Open Image Training Lab ↗</a></div>'
    ) if url else ""
    extra_html = f'<div style="margin-top:8px;font-size:12px;color:#12365e;background:#dcecff;padding:8px 10px;border-radius:8px;font-family:monospace;">{escape(extra)}</div>' if extra else ""
    card = HTML(f"""
    <div style="max-width:680px;padding:18px 20px;border-radius:14px;background:#edf5ff;border:1px solid #b9d6f3;font-family:Arial,sans-serif;color:#0b2545;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px;">
            <span style="font-size:18px;font-weight:bold;">Image Training Lab</span>
            <span style="font-size:12px;font-weight:bold;color:#0753c4;background:#dcecff;padding:3px 9px;border-radius:999px;">{"Tunnel" if USE_TUNNEL else "Kaggle Jupyter Bridge · No Cloudflare"}</span>
        </div>
        {link}
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-size:14px;">
            <b>{escape(text)}</b>
            <span style="font-family:monospace;font-weight:bold;color:#0753c4;">{escape(counts_txt)}</span>
        </div>
        <div style="width:100%;height:14px;background:#cfe4f9;border-radius:999px;overflow:hidden;">
            <div style="width:{pct:.1f}%;height:100%;background:#0b72e7;"></div>
        </div>
        {extra_html}
        <div style="margin-top:8px;font-size:12px;color:#44638c;">{escape(note)}</div>
    </div>
    """)
    if panel is not None:
        panel.update(card)


def build_runtime_config(folder: Path) -> tuple[Path, int]:
    cfg_path = folder / "configs" / "default.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}. Ensure the latest repo commit is pushed to GitHub.")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if IMAGE_SIZE is not None:
        if type(IMAGE_SIZE) is not int or IMAGE_SIZE not in SUPPORTED_IMAGE_SIZES:
            raise ValueError(f"Invalid IMAGE_SIZE (choose one of {SUPPORTED_IMAGE_SIZES}).")
        sz = int(IMAGE_SIZE)
        cfg["data"]["image_size"] = sz
        if sz < int(cfg["data"].get("min_short_side", 256)):
            cfg["data"]["min_short_side"] = sz
        cfg["model"]["latent"] = sz // 8
        if sz != 360:
            cfg["model"]["landscape_360"] = False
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
            caption_dropout=0.0,
            checkpoint_every=250, eval_every=250, kid_every=0,
        )
        cfg["data"]["flips"] = False
    if CYCLES is not None:
        cfg["train"]["cycles"] = "max" if CYCLES == "max" else int(CYCLES)
    if TRAIN_STEPS is not None:
        cfg["train"]["cycles"] = None
        cfg["train"]["total_steps"] = int(TRAIN_STEPS)
    if SESSION_MAX_HOURS is not None:
        cfg.setdefault("session", {})["max_hours"] = float(SESSION_MAX_HOURS)
    session = cfg.get("session", {})
    hours, remaining = session.get("max_hours", 0), session.get("remaining_seconds")
    if remaining is not None:
        seconds = min(remaining, hours * 3600) if hours else remaining
        timer = f"budget {seconds:g}s including preparation and save reserve"
    else:
        timer = f"budget {hours:g}h including preparation and save reserve" if hours else "off"
    print(f"[SESSION] Lab timer {timer}. Kaggle limits still apply.", flush=True)
    out = folder / ".launcher_cfg.yaml"
    out.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return out, int(cfg["server"]["port"])


def print_full_status(
    status: dict,
    datasets: list[dict],
    endpoint_label: str,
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
    res = status.get("results") or {}
    hf = status.get("hf") or {}
    st_q = hf.get("storage") or {}
    kg = status.get("kaggle_guard") or {}
    sess = status.get("session") or {}
    cpu_iso = status.get("cpu_isolation") or {}
    gpu = status.get("gpu")
    gpu_txt = " / ".join(f"{v}%" for v in gpu) if gpu else "N/A"
    mem = perf.get("gpu_mem") or status.get("memory")
    mem_txt = " / ".join(str(v) for v in mem) if mem else "N/A"
    rem_s = sess.get("remaining_s")
    rem_txt = f"{int(rem_s) // 60}m" if rem_s is not None else "lab timer off"
    indexed = sum(int(d.get("images", 0)) for d in datasets)
    print("=" * 72, flush=True)
    print(
        f"[STATUS {time.strftime('%H:%M:%S')}] Uptime: {h:02d}:{m:02d}:{s:02d} | "
        f"Commit: {current[:8]} | Lab pause: {rem_txt}" + (f" ({warning})" if warning else ""),
        flush=True,
    )
    if status.get("stage") == "stopped":
        print(f"[PAUSED] {status.get('stop_reason') or 'reason unavailable'} | "
              f"Checkpoint: {status.get('checkpoint') or 'none'} | "
              f"Resume on startup: {bool(status.get('resume_pending'))}", flush=True)
    print(f"Endpoint: {endpoint_label} | Cores: {cpu_iso.get('label', 'shared')}", flush=True)
    print(
        f"Stage: {status.get('stage', 'unknown')} | Job: {status.get('job') or 'idle'} | "
        f"Busy: {bool(status.get('busy'))} | Algorithm: {status.get('active_loss') or status.get('default_loss_type')} | "
        f"Checkpoint: {status.get('checkpoint') or 'none'}",
        flush=True,
    )
    print(
        f"HF Hub: {'CONNECTED' if hf.get('connected') else 'DISCONNECTED'} | "
        f"Free: {st_q.get('free_label', 'N/A')} / {st_q.get('total_label', 'N/A')} | "
        f"Keep last: {hf.get('keep_versions', 10)} models | Last synced: {hf.get('last_synced_version') or 'none recorded'} | "
        f"Kaggle API: {'VERIFIED' if kg.get('api_verified') else 'pending'}",
        flush=True,
    )
    print(
        f"Datasets: {len(datasets)} source(s), {indexed:,} images indexed | "
        f"Confirmed: {(status.get('plan') or {}).get('count', 'none')}",
        flush=True,
    )
    print(
        f"Prep (medium label): {prep.get('stage', 'not_started')} | "
        f"found={counts.get('found', 0):,} cleaned={counts.get('cleaned', 0):,} "
        f"captioned={counts.get('captioned', 0):,} encoded={counts.get('encoded', 0):,} "
        f"kept={counts.get('kept', 0):,} rejected={counts.get('rejected', 0):,}"
        + (f" | ETA={prep['eta']}" if prep.get("eta") else ""),
        flush=True,
    )
    print(
        f"Train: step={status.get('step', 0):,}/{status.get('total', 0):,} | "
        f"cycle={status.get('cycle', 0)}/{status.get('total_cycles') or 'max'} | "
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
        print(f"Error: {_scrub(status['error'])}", flush=True)
    print("=" * 72, flush=True)


def _idle_for_update(status, datasets):
    if not isinstance(status, dict) or status.get("busy") is not False or any(status.get(flag) for flag in (
        "job", "running", "resuming", "startup_busy", "recovery_failed", "input_check",
        "eval_running", "resume_pending",
    )):
        return False
    if status.get("stage") in ("listing", "processing", "verifying", "training", "exporting", "stopping"):
        return False
    if any(d.get("state") == "scanning" for d in datasets):
        return False
    hf = status.get("hf") or {}
    if hf.get("sync_busy") or hf.get("connecting") or (status.get("kaggle_guard") or {}).get("verifying"):
        return False
    if (status.get("diagnostics") or {}).get("running"):
        return False
    if (status.get("queue") or {}).get("pending"):
        return False
    return not any((job or {}).get("pending") for job in (status.get("backups") or {}).values())


def _find_bridge_token(pid: int) -> str:
    for p in (Path("/kaggle/temp/lab_bridge.json"), Path("/kaggle/temp/image-lab-v2/lab_bridge.json")):
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if doc.get("token") and int(doc.get("pid") or -1) == pid:
                return str(doc["token"])
        except Exception:
            continue
    return ""


def launch_lab() -> None:
    if os.name != "posix" or not Path("/kaggle/input").is_dir():
        raise ValueError("Run inside Kaggle with Internet and GPU T4 x2 enabled.")
    if PROFILE not in ("full", "lean", "smoke", "overfit"):
        raise ValueError("Invalid training profile.")
    if IMAGE_SIZE is not None and (type(IMAGE_SIZE) is not int or IMAGE_SIZE not in SUPPORTED_IMAGE_SIZES):
        raise ValueError(f"Invalid IMAGE_SIZE (choose one of {SUPPORTED_IMAGE_SIZES}).")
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
    show("Checking Kaggle Secrets once…")
    credentials = _startup_secrets()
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
    # Neither Git nor pip needs the notebook's authorization or the account secrets.
    # Older checkouts cannot poll the Secrets service without its session token.
    for key in ("KAGGLE_USER_SECRETS_TOKEN", "KAGGLE_IAP_TOKEN", "LAB_NOTEBOOK_SECRET_FD",
                "LAB_NOTEBOOK_SECRET_PROTOCOL", "LAB_SECRET_SNAPSHOT"):
        env.pop(key, None)
    lab_env = dict(env)
    if "KAGGLE_API_TOKEN" in credentials:
        lab_env.pop("KAGGLE_KEY", None)
    elif "KAGGLE_KEY" in credentials:
        lab_env.pop("KAGGLE_API_TOKEN", None)
        lab_env.pop("KAGGLE_TOKEN", None)
    lab_env.update(credentials)
    for key in (*SECRET_LABELS, *HF_ENV_NAMES, "KAGGLE_API_TOKEN", "KAGGLE_TOKEN",
                "HF_REPO_ID", "NTFY_TOPIC", "DISCORD_WEBHOOK_URL",
                "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "WEBHOOK_URL", "LAB_WEBHOOK_URL"):
        env.pop(key, None)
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
            if text.startswith("[CORES]") or text.startswith("[SERVER]") or "Local bridge ready" in text:
                print(text, flush=True)
            cleaned = _scrub(text, state.get("token", ""))
            tail.append(cleaned)
            if "Hugging Face Hub connected" in text or "HF Hub one-time" in text or "HF Hub scanned" in text or "HF Hub synced" in text or "Auto-recovered project" in text or "Kaggle API verified" in text or "[KAGGLE-GUARD]" in text:
                print(cleaned, flush=True)
            if "Select GPU" in text:
                state["error"] = "Select GPU T4 x2 and restart."
            elif "Another controller" in text:
                state["error"] = "Stop the previous launcher cell first."
            elif "Low scratch disk" in text or "Insufficient temporary disk" in text:
                state["error"] = "Insufficient Kaggle temporary storage."
            elif "ModuleNotFoundError" in text or "ImportError" in text:
                state["error"] = f"Dependency error: {cleaned}"
            elif "Address already in use" in text:
                state["error"] = "Port 8000 is already in use. Stop the previous cell first."
            elif "Tunnel ERR:" in text or "Tunnel did not register" in text or "checksum mismatch" in text:
                print(f"[TUNNEL] {cleaned}", flush=True)
            elif "Tunnel disconnected" in text:
                print("[TUNNEL] Disconnected; retrying…", flush=True)

    show("Connecting to GitHub…", done=0, total=0)
    git("clone", "-q", "--depth=1", "-b", "main", REPO, ".")
    current = git("rev-parse", "HEAD")
    print(f"[SETUP] main @ {current[:8]} · GitHub every {POLL}s · status every {STATUS_PRINT_SECONDS // 60} min", flush=True)
    has_bridge = (folder / "src" / "server" / "bridge.py").is_file()
    print(f"[SETUP] Mode: {'Cloudflare Tunnel' if USE_TUNNEL else 'Kaggle Jupyter Server Bridge (ZERO Cloudflare)'} | engine={'v2-stable' if has_bridge else 'LEGACY — push latest repo!'}", flush=True)
    version = [current, ""]
    stop = threading.Event()
    _in_cleanup = False

    def _on_sigterm(*_):
        print("[SHUTDOWN] SIGTERM received; triggering graceful checkpoint + HF Hub flush…", flush=True)
        stop.set()
        if not _in_cleanup:
            raise KeyboardInterrupt()

    old_handler = signal.signal(signal.SIGTERM, _on_sigterm) if hasattr(signal, "SIGTERM") else None

    def watch() -> None:
        delay = POLL
        while not stop.wait(delay):
            t0 = time.monotonic()
            try:
                head = git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()
                if len(head) != 2 or head[1] != "refs/heads/main":
                    raise RuntimeError("Cannot read main")
                commit = head[0]
                if commit != version[0]:
                    git("fetch", "-q", "--depth=1", "--no-tags", "origin", "refs/heads/main")
                    commit = git("rev-parse", "--verify", "FETCH_HEAD^{commit}")
                    print(f"[UPDATE] Found main @ {commit[:8]}. Waiting for an idle lab.", flush=True)
                version[:] = [commit, ""]
            except (RuntimeError, sp.SubprocessError, OSError):
                version[1] = "GitHub unreachable · retrying"
            elapsed = time.monotonic() - t0
            delay = POLL - elapsed if elapsed < POLL else POLL

    threading.Thread(target=watch, daemon=True).start()
    local = requests.Session()
    local.trust_env = False
    installed = previous = failed = None
    next_status_print = started_at + STATUS_PRINT_SECONDS
    next_checkpoint_report = started_at + 600
    last_status: dict = {}
    last_datasets: list[dict] = []
    state: dict = {}

    try:
        while True:
            process = None
            state = {}
            live = False
            last_datasets = []
            next_dataset_poll = 0.0
            try:
                show("Installing dependencies…", done=0, total=0)
                requirements = (folder / "requirements.txt").read_bytes()
                if installed != requirements:
                    def _reqs_satisfied(req_bytes: bytes) -> bool:
                        try:
                            import importlib.metadata as _md
                            from packaging.requirements import Requirement
                            for raw_line in req_bytes.decode("utf-8", errors="ignore").splitlines():
                                line = raw_line.split("#", 1)[0].strip()
                                if not line or line.startswith("-"):
                                    continue
                                req = Requirement(line)
                                if req.marker and not req.marker.evaluate():
                                    continue
                                ver = _md.version(req.name)
                                if req.specifier and not req.specifier.contains(ver, prereleases=True):
                                    return False
                            return True
                        except Exception:
                            return False
                    if _reqs_satisfied(requirements):
                        print("[SETUP] All requirements already satisfied; skipping pip install.", flush=True)
                        installed = requirements
                    else:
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
                scanner = folder / "src/control/secrets_scanner.py"
                if not scanner.is_file() or "LAB_SECRET_SNAPSHOT" not in scanner.read_text(encoding="utf-8"):
                    print("[SECRETS] Older backend detected. Credentials are supplied from the startup cache. "
                          "Update main for the cached-only dashboard.", flush=True)
                base = f"http://127.0.0.1:{port}/api/"
                show("Starting backend on CPU 0 (zero Cloudflare)…", done=0, total=0)

                serve_cmd = [sys.executable, "-u", "run.py", "serve"]
                if USE_TUNNEL:
                    serve_cmd.append("--tunnel")
                serve_cmd.extend(["--config", str(cfg_file), *flags])

                process = sp.Popen(
                    serve_cmd, cwd=folder, env=lab_env, stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True,
                )
                reader_t = threading.Thread(target=read_server, args=(process.stdout, state), daemon=True)
                reader_t.start()

                deadline = time.monotonic() + 600
                next_wait_log = time.monotonic() + 60
                cursor = 0
                seen = ""
                announced = False
                endpoint_label = f"local-bridge (http://127.0.0.1:8080 -> :{port})"

                while process.poll() is None:
                    now = time.monotonic()
                    url = state.get("url", "")
                    token = state.get("token", "")
                    if not USE_TUNNEL and not token:
                        found_tok = _find_bridge_token(process.pid)
                        if found_tok:
                            token = state["token"] = found_tok
                            url = state["url"] = "bridge://kaggle-jupyter"
                    if not url or not token:
                        if now > deadline:
                            tail = "\n".join(state.get("tail", []))
                            raise RuntimeError(f"Timed out waiting for backend startup. Last output:\n{tail}")
                        if now >= next_wait_log:
                            print(f"[WAIT {time.strftime('%H:%M:%S')}] Waiting for {'tunnel URL' if USE_TUNNEL else 'local backend on port ' + str(port)}…", flush=True)
                            next_wait_log = now + 60
                        time.sleep(0.5)
                        continue

                    if not announced:
                        announced = True
                        if not USE_TUNNEL:
                            print("=" * 72, flush=True)
                            print(f"[READY] Backend live on 127.0.0.1:{port} inside Kaggle (ZERO Cloudflare!)", flush=True)
                            print("[STEP 1] Menu: Run -> Kaggle Jupyter Server -> Copy 'VS Code Compatible URL'", flush=True)
                            print("[STEP 2] On your PC: double-click START_LOCAL.bat (or: python LOCAL_BRIDGE.py)", flush=True)
                            print("[STEP 3] Paste the URL -> dashboard opens at http://127.0.0.1:8080", flush=True)
                            print("=" * 72, flush=True)

                    def api(path: str, timeout_s: float = 25.0):
                        resp = local.get(
                            base + path, timeout=timeout_s, allow_redirects=False,
                            cookies={"lab_v2_token": token},
                        )
                        resp.raise_for_status()
                        return resp.json()

                    try:
                        status = api(f"status?cursor={cursor}&seen={quote(str(seen), safe='')}", timeout_s=25.0)
                        new_v, _warn_v = version
                        pending_upd = new_v not in (current, failed)
                        was_scanning = any(item.get("state") == "scanning" for item in last_datasets)
                        fresh_datasets = False
                        # Keep the notebook's progress current during a scan and stay idle otherwise.
                        if (pending_upd and not status.get("busy")) or not live or now >= next_status_print or (
                            (not last_datasets or was_scanning) and now >= next_dataset_poll
                        ):
                            try:
                                rows = api("datasets", timeout_s=15.0)
                                if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                                    raise ValueError("Invalid dataset status")
                                last_datasets = rows
                                fresh_datasets = True
                            except (requests.RequestException, ValueError):
                                pass
                            next_dataset_poll = now + 10.0
                        datasets = last_datasets
                        cursor = status.get("cursor", 0)
                        seen = status.get("seen", "")
                        last_status = status
                    except (requests.RequestException, ValueError) as exc:
                        if not live and time.monotonic() > deadline:
                            raise RuntimeError("Backend started but did not return a valid status.") from exc
                        ping_state = "down"
                        try:
                            if api("ping", timeout_s=5.0).get("ok"):
                                ping_state = "alive-slow-status"
                        except Exception:
                            pass
                        show(
                            f"Reconnecting ({type(exc).__name__} · {ping_state})",
                            url if USE_TUNNEL else "",
                            done=0, total=0,
                            note="Local backend probe running (no animation).",
                        )
                        if now >= next_status_print:
                            print(f"[STATUS {time.strftime('%H:%M:%S')}] API unreachable ({ping_state}): {_scrub(exc, token)}", flush=True)
                            next_status_print = started_at + (int((now - started_at) // STATUS_PRINT_SECONDS) + 1) * STATUS_PRINT_SECONDS
                        time.sleep(3)
                        continue

                    first_status = not live
                    live = True
                    now = time.monotonic()
                    new, warning = version
                    update = new not in (current, failed)
                    scanning = any(item.get("state") == "scanning" for item in datasets)
                    if update and new == new_v and fresh_datasets and _idle_for_update(status, datasets):
                        # A job may have started while the dataset request was in flight.
                        try:
                            latest = api("status", timeout_s=5.0)
                        except (requests.RequestException, ValueError):
                            time.sleep(3)
                            continue
                        if not _idle_for_update(latest, datasets) or new != version[0]:
                            time.sleep(3)
                            continue
                        show("Applying GitHub update…", url if USE_TUNNEL else "", done=0, total=0)
                        print("[UPDATE] Idle detected; applying GitHub update…", flush=True)
                        break

                    if now >= next_status_print or first_status:
                        print_full_status(
                            status, datasets,
                            "private tunnel" if USE_TUNNEL else endpoint_label,
                            current, started_at, warning,
                        )
                        next_status_print = started_at + (int((now - started_at) // STATUS_PRINT_SECONDS) + 1) * STATUS_PRINT_SECONDS
                    if now >= next_checkpoint_report:
                        hf = status.get("hf") or {}
                        print(f"[10 MIN] Checkpoint {status.get('checkpoint') or 'pending'} · "
                              f"Last HF Hub sync {hf.get('last_synced_version') or 'none recorded'} · "
                              f"Step {status.get('step', 0):,}", flush=True)
                        next_checkpoint_report = started_at + (int((now - started_at) // 600) + 1) * 600

                    chosen = [item for item in datasets if not paths or item.get("id") in paths]
                    image_count = sum(int(item.get("images", 0)) for item in chosen)
                    done = total = 0
                    if status.get("error") and not status.get("job"):
                        label, done, total = "Job interrupted · check logs", 0, 1
                    elif status.get("job") == "prepare":
                        st_prep = status.get("prep") or {}
                        done, total = int(st_prep.get("done", 0)), int(st_prep.get("total", 0))
                        label = f"Preparing · {st_prep.get('stage', 'working')}"
                    elif status.get("job") == "train":
                        done, total = int(status.get("step", 0)), int(status.get("total", 0))
                        label = f"Training · loss={status.get('loss') if status.get('loss') is not None else '–'}"
                    elif status.get("job"):
                        jname = {"diagnostics": "Running diagnostics", "eval": "Running evaluation", "export": "Exporting model"}.get(str(status.get("job")), "Generating image")
                        label, done, total = jname, 1, 1
                    elif status.get("stage") == "stopped":
                        cause = status.get("stop_reason") or "check logs"
                        label = f"Paused · {cause} · {status.get('checkpoint') or 'no checkpoint'}"
                        done, total = int(status.get("step", 0)), int(status.get("total", 0))
                    elif not paths and not datasets:
                        label, done, total = "Ready · add a dataset in the UI", 1, 1
                    elif len(chosen) < len(paths) or any(item.get("state") == "failed" for item in chosen):
                        label, done, total = "Dataset unavailable · check Datasets tab", 0, 1
                    elif scanning:
                        active_scans = [item for item in datasets if item.get("state") == "scanning"
                                        and item.get("phase") != "queued"]
                        done = sum(int(item.get("images", 0)) for item in active_scans)
                        rate = sum(float(item.get("images_per_sec", 0)) for item in active_scans)
                        label = f"Indexing {len(active_scans)} sources · {done:,} images"
                        if rate:
                            label += f" · {rate:,.1f} images/s"
                    else:
                        label = f"Ready · {image_count:,} images cached" if image_count else "Ready · add dataset in UI"
                        done = total = 1

                    cpu_iso = status.get("cpu_isolation") or {}
                    note = warning or (
                        "Update queued until idle" if update
                        else "Update rolled back" if new == failed
                        else f"Commit {current[:8]} · {cpu_iso.get('label', 'shared')} · Status every {STATUS_PRINT_SECONDS // 60}m"
                    )
                    bridge_hint = (
                        "Connect: Run -> Kaggle Jupyter Server -> Copy VS Code Compatible URL -> paste in START_LOCAL.bat (http://127.0.0.1:8080/bridge)"
                        if not USE_TUNNEL else ""
                    )
                    show(label, url if USE_TUNNEL else "", done, total, note, bridge_hint)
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
                show("Restoring previous working version…", done=0, total=0)
            finally:
                _in_cleanup = True
                if process and process.poll() is None:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGINT)
                        process.wait(timeout=120)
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
                if not stop.is_set():
                    _in_cleanup = False
            if process and process.poll() is None:
                raise RuntimeError("Backend is still active. Repository files were left untouched.")
            git("checkout", "-q", "--detach", new)
            previous, current = (None if failed == current else current), new
    finally:
        _in_cleanup = True
        stop.set()
        local.close()
        if old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)
        if last_status:
            print_full_status(last_status, last_datasets, "tunnel" if USE_TUNNEL else "local-bridge", current, started_at, "exiting")


try:
    launch_lab()
except KeyboardInterrupt:
    show("Image Training Lab stopped", done=1, total=1)
    print("[STOP] Stopped by user.", flush=True)
except Exception as error:
    msg = _scrub(f"{type(error).__name__}: {error}")
    show(msg, done=0, total=1)
    print(f"[ERROR] {msg}", flush=True)
