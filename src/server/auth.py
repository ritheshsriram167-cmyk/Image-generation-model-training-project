"""Token-based authentication middleware and SHA-256 verified optional Cloudflare quick tunnel."""
import hashlib
import hmac
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import urlopen

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse

from src.control.secrets_scanner import scrub_secrets as scrub

COOKIE_NAME = "lab_v2_token"
SESSION_COOKIE = "lab_v2_sid"
REMEMBER_BROWSER_SECONDS = 30 * 24 * 60 * 60
RELEASE_URL = "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-linux-amd64"
RELEASE_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"
REGISTER_DEADLINE_SECONDS = 75.0


def make_access_token() -> str:
    return secrets.token_urlsafe(32)


def install_auth_middleware(app, token: str, *, secure: bool = False) -> None:
    @app.middleware("http")
    async def _auth(request: Request, call_next):
        q_tok = request.query_params.get("token", "")
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if request.url.path == "/" and q_tok and hmac.compare_digest(q_tok.encode(), token.encode()):
            resp = RedirectResponse("/", status_code=303)
            resp.set_cookie(COOKIE_NAME, token, httponly=True, secure=secure, samesite="lax")
            if not request.cookies.get(SESSION_COOKIE):
                resp.set_cookie(SESSION_COOKIE, secrets.token_hex(12), httponly=True, secure=secure, samesite="lax")
        elif not hmac.compare_digest(request.cookies.get(COOKIE_NAME, "").encode(), token.encode()):
            msg = "Open the private notebook link with your access token."
            return JSONResponse({"error": msg, "detail": msg}, status_code=401)
        elif request.method == "POST" and content_type != "application/json":
            msg = "Content-Type must be application/json."
            return JSONResponse({"error": msg, "detail": msg}, status_code=415)
        else:
            resp = await call_next(request)
            remember = getattr(request.state, "remember_lab", None)
            if remember is not None and resp.status_code < 400:
                # This cookie only opens this server instance. HF/Kaggle credentials stay in session memory or Kaggle Secrets.
                resp.set_cookie(COOKIE_NAME, token, httponly=True, secure=secure, samesite="lax",
                                max_age=REMEMBER_BROWSER_SECONDS if remember else None)
            if request.url.path == "/" and not request.cookies.get(SESSION_COOKIE):
                resp.set_cookie(SESSION_COOKIE, secrets.token_hex(12), httponly=True, secure=secure, samesite="lax")
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Frame-Options"] = "DENY"
        return resp


def _read_lines_with_deadline(proc: subprocess.Popen, stop_event: threading.Event, token: str) -> bool:
    """Watch tunnel stdout; return True if registered, False if deadline expired or process exited."""
    assert proc.stdout is not None
    link: str | None = None
    registered = False
    announced = False
    deadline = time.monotonic() + REGISTER_DEADLINE_SECONDS
    timed_out = threading.Event()

    def _timer():
        while not timed_out.is_set() and proc.poll() is None:
            if stop_event.is_set() or (not announced and time.monotonic() >= deadline):
                timed_out.set()
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                break
            time.sleep(0.5)

    watcher = threading.Thread(target=_timer, daemon=True)
    watcher.start()
    try:
        for line in proc.stdout:
            if stop_event.is_set():
                break
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                link = m[0]
            if "Registered tunnel connection" in line:
                registered = True
            if " ERR " in line or line.lstrip().startswith("ERR"):
                print(f"Tunnel ERR: {scrub(line, extra=(token,))}", flush=True)
            if link and registered and not announced:
                print(f"Open the private lab link (keep it secret): {link}/?token={token}", flush=True)
                announced = True
    finally:
        timed_out.set()
        watcher.join(timeout=4)
        proc.stdout.close()
    if not announced and not stop_event.is_set():
        print("Tunnel did not register within deadline; retrying…", flush=True)
    return announced


def start_tunnel(folder: Path, local_url: str, token: str, stop_event: threading.Event) -> None:
    binary = folder / "cloudflared"
    def _bin_sha(p: Path) -> str:
        with p.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    if not binary.exists() or _bin_sha(binary) != RELEASE_SHA256:
        for attempt in range(3):
            try:
                with urlopen(RELEASE_URL, timeout=60) as r:
                    raw = r.read()
                if hashlib.sha256(raw).hexdigest() != RELEASE_SHA256:
                    raise RuntimeError("cloudflared checksum mismatch.")
                part = binary.with_suffix(".part")
                try:
                    part.write_bytes(raw)
                    part.chmod(0o700)
                    part.replace(binary)
                except BaseException:
                    part.unlink(missing_ok=True)
                    raise
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    env = {k: os.environ[k] for k in ("PATH", "LANG", "TMPDIR", "SSL_CERT_FILE") if k in os.environ}
    env["HOME"] = str(folder)
    backoff = 2.0
    while not stop_event.is_set():
        started = time.monotonic()
        proc = subprocess.Popen(
            [str(binary), "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", local_url],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", cwd=folder, env=env,
        )
        try:
            announced = _read_lines_with_deadline(proc, stop_event, token)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        if announced and (time.monotonic() - started) >= 30.0:
            backoff = 2.0
        if not stop_event.wait(backoff):
            print(f"Tunnel disconnected; reconnecting in {int(backoff)}s…", flush=True)
            backoff = min(30.0, backoff * 2.0)
