import hashlib
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import uvicorn

from src.core import temp
from src.server.app import create_app

# Official Linux amd64 release and published checksum. Avoid GitHub API rate limits.
RELEASE = "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-linux-amd64"
SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"


def tunnel(folder: Path, url: str) -> subprocess.Popen:
    binary = folder / "cloudflared"
    if not binary.exists() or hashlib.sha256(binary.read_bytes()).hexdigest() != SHA256:
        for attempt in range(3):
            try:
                with urlopen(RELEASE, timeout=60) as r:
                    raw = r.read()
                if hashlib.sha256(raw).hexdigest() != SHA256:
                    raise RuntimeError("Cloudflare binary failed integrity verification.")
                part = binary.with_suffix(".part")
                part.write_bytes(raw)
                part.chmod(0o700)
                part.replace(binary)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    env = {k: os.environ[k] for k in ("PATH", "LANG", "TMPDIR", "SSL_CERT_FILE") if k in os.environ}
    env["HOME"] = str(folder)
    return subprocess.Popen([str(binary), "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", url],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            cwd=folder, env=env)


def announce(lines, token: str, ready: threading.Event) -> None:
    link, registered = None, False
    for line in lines:
        match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if match:
            link = match[0]
        if "Registered tunnel connection" in line:
            registered = True
        if link and registered and not ready.is_set():
            print("Open the private lab link (keep it secret)", link + "/?token=" + token, flush=True)
            ready.set()
        elif "ERR" in line:
            print(line.strip(), flush=True)


def serve(c: dict, public: bool) -> None:
    port = c["server"]["port"]
    url, token = f"http://127.0.0.1:{port}", secrets.token_urlsafe(32)
    server = uvicorn.Server(uvicorn.Config(create_app(c, token, public), host="127.0.0.1",
                                            port=port, access_log=False))
    stop = threading.Event()
    failed = threading.Event()

    def monitor():
        while not server.started:
            if stop.wait(.1):
                return
        for attempt in range(3):
            if stop.is_set():
                return
            ready = threading.Event()
            proc = None
            try:
                print(f"Connecting the web interface ({attempt+1}/3)…", flush=True)
                proc = tunnel(temp(c), url)
                threading.Thread(target=announce, args=(proc.stdout, token, ready), daemon=True).start()
                deadline = time.monotonic() + 75
                while not stop.wait(.5) and proc.poll() is None:
                    if not ready.is_set() and time.monotonic() > deadline:
                        break
            except Exception as exc:
                print("Tunnel startup failed", exc, flush=True)
            finally:
                if proc and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            if stop.wait(2):
                return
            print("Tunnel disconnected. Watch for the replacement URL.", flush=True)
        failed.set()
        server.should_exit = True

    if public:
        worker = threading.Thread(target=monitor, daemon=True)
        worker.start()
    else:
        print("Local lab link:", url + "/?token=" + token, flush=True)
    try:
        server.run()
    finally:
        stop.set()
        if public:
            worker.join(timeout=8)
    if failed.is_set():
        raise RuntimeError("No tunnel connection. Check Kaggle Internet and outbound access to Cloudflare.")
