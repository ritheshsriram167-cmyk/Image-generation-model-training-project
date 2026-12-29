"""Zero-Cloudflare local bridge forwarding browser /api/* traffic to Kaggle's official Jupyter Server.

Architecture:
- Runs strictly on http://127.0.0.1:<port> on the user's own PC (never exposed publicly).
- Connects outbound ONLY to the user's authenticated Kaggle Jupyter Server URL
  (Run -> Kaggle Jupyter Server -> Copy 'VS Code Compatible URL').
- Maintains a persistent, auto-reconnecting WebSocket to a lightweight helper kernel
  (zero GPU VRAM, <25 MB RAM) that forwards requests to 127.0.0.1:8000 inside the
  same Kaggle container using /kaggle/temp/lab_bridge.json.
- Never logs, prints, or persists the Kaggle JWT or lab access token in plaintext.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from src.config import ROOT

_ALLOWED_KAGGLE_SUFFIXES = (".jupyter-proxy.kaggle.net", ".kaggle.net", ".kaggle.com")
_LOCAL_TEST_HOSTS = {"127.0.0.1", "localhost", "::1"}
_MAX_CHUNK_BYTES = 1_500_000  # stay safely under WebSocket frame limits

# Installed once inside our dedicated idle helper kernel on Kaggle.
# Uses stdlib only + a bounded ThreadPoolExecutor so concurrent /api/status and /api/generate never block each other.
_REMOTE_BOOTSTRAP = r'''
import base64, concurrent.futures, glob, json, os, sys, threading, urllib.error, urllib.request
from pathlib import Path

if not globals().get("__lab_bridge_ready"):
    __lab_bridge_lock = threading.Lock()
    __lab_bridge_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="lab-rpc")
    __lab_bridge_cfg = {"port": 8000, "token": ""}

    def __lab_load_cfg():
        cands = []
        env_p = os.getenv("LAB_BRIDGE_FILE", "").strip()
        if env_p:
            cands.append(env_p)
        cands.extend([
            "/kaggle/temp/lab_bridge.json",
            "/kaggle/temp/image-lab-v2/lab_bridge.json",
        ])
        cands.extend(sorted(glob.glob("/kaggle/temp/*/lab_bridge.json")))
        best = None
        best_ts = -1.0
        for p in cands:
            try:
                fp = Path(p)
                if fp.is_file():
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    ts = float(doc.get("ts") or fp.stat().st_mtime)
                    if doc.get("token") and ts >= best_ts:
                        best = doc
                        best_ts = ts
            except Exception:
                continue
        if best is not None:
            __lab_bridge_cfg["port"] = int(best.get("port") or 8000)
            __lab_bridge_cfg["token"] = str(best["token"])
        return bool(__lab_bridge_cfg.get("token"))

    def __lab_emit(prefix, rid, text):
        with __lab_bridge_lock:
            sys.stdout.write(f"{prefix}:{rid}:{text}\n")
            sys.stdout.flush()

    def __lab_do_http(rid, method, path, b64_body, ctype, timeout_s):
        def _once():
            port = int(__lab_bridge_cfg.get("port") or 8000)
            tok = str(__lab_bridge_cfg.get("token") or "")
            url = f"http://127.0.0.1:{port}{path}"
            headers = {"Cookie": f"lab_v2_token={tok}"}
            data = None
            if method.upper() == "POST":
                data = base64.b64decode(b64_body) if b64_body else b"{}"
                headers["Content-Type"] = ctype or "application/json"
            req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    return resp.status, dict(resp.headers), resp.read()
            except urllib.error.HTTPError as err:
                return err.code, dict(err.headers or {}), err.read()

        try:
            if not __lab_bridge_cfg.get("token"):
                __lab_load_cfg()
            if not __lab_bridge_cfg.get("token"):
                payload = json.dumps({"s": 503, "ct": "application/json", "b": base64.b64encode(
                    json.dumps({"error": "Lab server not running yet inside Kaggle. Run START_KAGGLE.py first.", "detail": "Lab server not running yet inside Kaggle. Run START_KAGGLE.py first."}).encode()
                ).decode()})
                __lab_emit("LAB_RPC", rid, payload)
                return
            status, hdrs, raw = _once()
            if status == 401 and __lab_load_cfg():
                status, hdrs, raw = _once()
            low = {k.lower(): v for k, v in hdrs.items()}
            ct = low.get("content-type", "application/json")
            cd = low.get("content-disposition", "")
            if len(raw) <= 1048576:
                meta = {"s": int(status), "ct": ct, "cd": cd, "b": base64.b64encode(raw).decode("ascii")}
                __lab_emit("LAB_RPC", rid, json.dumps(meta))
            else:
                b64 = base64.b64encode(raw).decode("ascii")
                chunk_sz = 1048576
                total = (len(b64) + chunk_sz - 1) // chunk_sz
                for idx in range(total):
                    part = b64[idx * chunk_sz : (idx + 1) * chunk_sz]
                    __lab_emit("LAB_CHUNK", rid, f"{idx}/{total}:{part}")
                meta = {"s": int(status), "ct": ct, "cd": cd, "chunks": total}
                __lab_emit("LAB_RPC", rid, json.dumps(meta))
        except Exception as exc:
            msg = json.dumps({"error": f"Bridge upstream error: {type(exc).__name__}", "detail": f"Bridge upstream error: {type(exc).__name__}"}).encode()
            __lab_emit("LAB_RPC", rid, json.dumps({"s": 502, "ct": "application/json", "cd": "", "b": base64.b64encode(msg).decode("ascii")}))

    def __lab_dispatch(rid, method, path, b64_body="", ctype="application/json", timeout_s=35.0):
        __lab_bridge_pool.submit(__lab_do_http, rid, method, path, b64_body, ctype, float(timeout_s))

    __lab_bridge_ready = True

__lab_ok = __lab_load_cfg()
print(f"LAB_BOOT_OK:{int(__lab_ok)}:{__lab_bridge_cfg.get('port', 8000)}", flush=True)
'''


def _scrub(text: str, extra: tuple[str, ...] = ()) -> str:
    s = str(text or "")
    for val in extra:
        if val and len(val) >= 4:
            s = s.replace(val, "[REDACTED]")
    s = re.sub(r"/k/[^/\s]+/[^/\s]+/", "/k/[ID]/[TOKEN]/", s)
    s = re.sub(r"([?&]token=)[^&\s]+", r"\1[REDACTED]", s)
    s = re.sub(r"(?i)(token|authorization|bearer)([:= ]+)[^\s,;\"']+", r"\1\2[REDACTED]", s)
    return " ".join(s.split())[:240]


def parse_jupyter_url(raw_url: str) -> tuple[str, str, str, str]:
    """Validate & normalize a Kaggle Jupyter Server URL -> (http_base, ws_base, token, display_label)."""
    txt = str(raw_url or "").strip()
    if not txt:
        raise ValueError("Paste the 'VS Code Compatible URL' from Kaggle (Run -> Kaggle Jupyter Server).")
    if len(txt) >= 2 and txt[0] == txt[-1] and txt[0] in ("'", '"'):
        txt = txt[1:-1].strip()
    parsed = urlparse(txt)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("Invalid URL. Use the https:// Kaggle Jupyter Server URL.")
    host = parsed.hostname.lower()
    is_kaggle_host = any(host.endswith(suf) for suf in _ALLOWED_KAGGLE_SUFFIXES)
    is_local_test = host in _LOCAL_TEST_HOSTS
    if not (is_kaggle_host or is_local_test):
        raise ValueError("Only official Kaggle Jupyter Server URLs (*.kaggle.net / *.kaggle.com) are allowed.")
    if is_kaggle_host and parsed.scheme != "https":
        raise ValueError("Kaggle Jupyter Server URLs must use HTTPS.")
    path = parsed.path.rstrip("/")
    qs = parse_qs(parsed.query)
    token = (qs.get("token") or [""])[0].strip()
    netloc = parsed.netloc
    http_base = f"{parsed.scheme}://{netloc}{path}"
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    ws_base = f"{ws_scheme}://{netloc}{path}"
    safe_path = re.sub(r"/k/[^/]+/[^/]+", "/k/[session]/[token]", path)
    label = f"{parsed.scheme}://{host}{safe_path}"
    return http_base, ws_base, token, label


class BridgeDisconnectedError(RuntimeError):
    """Retryable disconnect error raised when the WebSocket drops mid-flight."""


class KaggleJupyterBridge:
    """Persistent, auto-reconnecting multiplexed client over Kaggle's official Jupyter WebSocket."""

    def __init__(self, *, allow_insecure_local: bool = True):
        self._allow_insecure_local = allow_insecure_local
        self._http_base = ""
        self._ws_base = ""
        self._token = ""
        self._display_url = ""
        self._kernel_id: str | None = None
        self._session_id = secrets.token_hex(12)
        self._state = "disconnected"
        self._last_error: str | None = None
        self._reconnect_count = 0
        self._connected_at: float | None = None
        self._latency_ms: int | None = None
        self._remote_ready = False
        self._remote_port = 8000
        self._auto_reconnect = True
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._ws = None
        self._supervisor_task: asyncio.Task | None = None
        self._pending: dict[str, asyncio.Future] = {}
        self._chunks: dict[str, dict[int, str]] = {}
        self._boot_event: asyncio.Event | None = None
        self._boot_ok = False
        self._lock = threading.Lock()
        self._send_lock = asyncio.Lock()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "configured": bool(self._http_base),
                "connected": self._state == "connected",
                "state": self._state,
                "url_label": self._display_url,
                "kernel_id": (self._kernel_id[:8] + "…") if self._kernel_id else None,
                "remote_ready": self._remote_ready,
                "remote_port": self._remote_port,
                "latency_ms": self._latency_ms,
                "reconnect_count": self._reconnect_count,
                "auto_reconnect": self._auto_reconnect,
                "uptime_s": round(time.monotonic() - self._connected_at, 1) if (self._state == "connected" and self._connected_at) else 0.0,
                "last_error": self._last_error,
            }

    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._lock:
            self._state = state
            self._last_error = _scrub(error, extra=(self._token,)) if error else None
            if state != "connected":
                self._connected_at = None

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"token {self._token}"} if self._token else {}

    def _add_token_qs(self, url: str) -> str:
        if not self._token:
            return url
        sep = "&" if "?" in url else "?"
        return f"{url}{sep}token={self._token}"

    async def configure_and_start(self, raw_url: str) -> dict[str, Any]:
        http_base, ws_base, token, label = parse_jupyter_url(raw_url)
        await self.disconnect()
        with self._lock:
            self._http_base = http_base
            self._ws_base = ws_base
            self._token = token
            self._display_url = label
            self._kernel_id = None
            self._reconnect_count = 0
            self._remote_ready = False
            self._last_error = None
            self._state = "connecting"
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._supervisor_task = asyncio.create_task(self._supervisor_loop())
        # Give initial handshake a short window so POST /api/bridge/connect reports immediate result if reachable.
        for _ in range(40):
            st = self.status()
            if st["state"] in ("connected", "auth_error", "stopped"):
                break
            await asyncio.sleep(0.2)
        return self.status()

    async def trigger_reconnect(self) -> dict[str, Any]:
        if not self._http_base:
            raise ValueError("No Kaggle Jupyter Server URL configured yet.")
        self._wake_event.set()
        ws = self._ws
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        if self._supervisor_task is None or self._supervisor_task.done():
            self._stop_event = asyncio.Event()
            self._supervisor_task = asyncio.create_task(self._supervisor_loop())
        return self.status()

    async def disconnect(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        task = self._supervisor_task
        self._supervisor_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._fail_all_pending(BridgeDisconnectedError("Bridge disconnected."))
        # Best-effort shutdown of ONLY our lightweight helper kernel (never touches user's launcher kernel!).
        if self._http_base and self._kernel_id:
            try:
                async with httpx.AsyncClient(timeout=6.0) as client:
                    await client.delete(
                        f"{self._http_base}/api/kernels/{self._kernel_id}",
                        headers=self._auth_headers(),
                    )
            except Exception:
                pass
        with self._lock:
            self._kernel_id = None
            self._remote_ready = False
            self._state = "disconnected"
            self._connected_at = None

    def _fail_all_pending(self, exc: BaseException) -> None:
        for rid, fut in list(self._pending.items()):
            self._pending.pop(rid, None)
            self._chunks.pop(rid, None)
            if not fut.done():
                fut.set_exception(exc)

    async def _ensure_kernel(self, client: httpx.AsyncClient) -> str:
        if self._kernel_id:
            r = await client.get(
                f"{self._http_base}/api/kernels/{self._kernel_id}",
                headers=self._auth_headers(),
            )
            if r.status_code == 200:
                return self._kernel_id
            if r.status_code in (401, 403):
                raise PermissionError("Kaggle Jupyter Server rejected the URL token (session expired).")
            self._kernel_id = None
        r = await client.post(
            f"{self._http_base}/api/kernels",
            headers=self._auth_headers(),
            json={"name": "python3"},
        )
        if r.status_code in (401, 403):
            raise PermissionError("Kaggle Jupyter Server rejected the URL token (session expired).")
        r.raise_for_status()
        kid = str(r.json()["id"])
        with self._lock:
            self._kernel_id = kid
        return kid

    async def _send_execute(self, code: str) -> str:
        ws = self._ws
        if ws is None:
            raise BridgeDisconnectedError("Bridge WebSocket is not connected.")
        msg_id = secrets.token_hex(12)
        envelope = {
            "header": {
                "msg_id": msg_id,
                "username": "lab_bridge",
                "session": self._session_id,
                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": False,
            },
            "buffers": [],
            "channel": "shell",
        }
        async with self._send_lock:
            await ws.send(json.dumps(envelope))
        return msg_id

    def _handle_stream_line(self, line: str) -> None:
        if line.startswith("LAB_BOOT_OK:"):
            parts = line.split(":")
            ok = len(parts) > 1 and parts[1] == "1"
            port = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 8000
            with self._lock:
                self._remote_ready = ok
                self._remote_port = port
            self._boot_ok = True
            if self._boot_event is not None:
                self._boot_event.set()
            return
        if line.startswith("LAB_CHUNK:"):
            rest = line[len("LAB_CHUNK:") :]
            rid, _, body = rest.partition(":")
            header, _, part = body.partition(":")
            idx_s, _, _tot_s = header.partition("/")
            if rid and idx_s.isdigit():
                self._chunks.setdefault(rid, {})[int(idx_s)] = part
            return
        if line.startswith("LAB_RPC:"):
            rest = line[len("LAB_RPC:") :]
            rid, _, payload_s = rest.partition(":")
            fut = self._pending.pop(rid, None)
            if fut is None or fut.done():
                self._chunks.pop(rid, None)
                return
            try:
                meta = json.loads(payload_s)
                if "chunks" in meta:
                    n = int(meta["chunks"])
                    parts_map = self._chunks.pop(rid, {})
                    b64 = "".join(parts_map.get(i, "") for i in range(n))
                    raw = base64.b64decode(b64)
                else:
                    raw = base64.b64decode(meta.get("b", ""))
                fut.set_result((int(meta["s"]), str(meta.get("ct", "application/json")), str(meta.get("cd", "")), raw))
            except Exception as exc:
                fut.set_exception(BridgeDisconnectedError(f"Malformed RPC reply: {exc}"))

    async def _reader_loop(self, ws) -> None:
        buf = ""
        async for raw_msg in ws:
            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue
            mtype = msg.get("msg_type") or (msg.get("header") or {}).get("msg_type")
            if mtype == "stream":
                chunk = str((msg.get("content") or {}).get("text") or "")
                buf += chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    if line:
                        self._handle_stream_line(line)
        if buf:
            self._handle_stream_line(buf)

    async def _supervisor_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop_event.is_set():
            started = time.monotonic()
            reader_task: asyncio.Task | None = None
            try:
                self._set_state("connecting" if self._reconnect_count == 0 else "reconnecting", self._last_error)
                async with httpx.AsyncClient(timeout=20.0) as client:
                    kid = await self._ensure_kernel(client)
                ws_url = self._add_token_qs(f"{self._ws_base}/api/kernels/{kid}/channels?session_id={self._session_id}")
                async with websockets.connect(
                    ws_url,
                    additional_headers=self._auth_headers() or None,
                    open_timeout=25,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=64 * 1024 * 1024,
                ) as ws:
                    self._ws = ws
                    self._boot_event = asyncio.Event()
                    self._boot_ok = False
                    reader_task = asyncio.create_task(self._reader_loop(ws))
                    await self._send_execute(_REMOTE_BOOTSTRAP)
                    await asyncio.wait_for(self._boot_event.wait(), timeout=20.0)
                    with self._lock:
                        self._state = "connected"
                        self._connected_at = time.monotonic()
                        self._last_error = None
                    await reader_task
                    raise BridgeDisconnectedError("Kaggle Jupyter WebSocket closed.")
            except PermissionError as exc:
                self._set_state("auth_error", str(exc))
                self._fail_all_pending(exc)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._ws = None
                self._fail_all_pending(BridgeDisconnectedError(_scrub(str(exc), extra=(self._token,))))
                if reader_task is not None and not reader_task.done():
                    reader_task.cancel()
                    try:
                        await reader_task
                    except (asyncio.CancelledError, Exception):
                        pass
                if self._stop_event.is_set():
                    return
                if (time.monotonic() - started) >= 10.0:
                    backoff = 1.0
                with self._lock:
                    self._reconnect_count += 1
                    self._state = "reconnecting"
                    self._connected_at = None
                    self._last_error = f"{type(exc).__name__}: {_scrub(str(exc), extra=(self._token,))} (retrying in {int(backoff)}s)"
                self._wake_event.clear()
                try:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(15.0, backoff * 2.0)

    async def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        content_type: str = "application/json",
        timeout_s: float = 35.0,
    ) -> tuple[int, str, str, bytes]:
        is_get = method.upper() == "GET"
        attempts = 2 if is_get else 1
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            if self._state != "connected" or self._ws is None:
                # Wait briefly for auto-reconnect on transient blip.
                for _ in range(25):
                    if self._state == "connected" and self._ws is not None:
                        break
                    if self._state in ("auth_error", "disconnected"):
                        break
                    await asyncio.sleep(0.2)
            if self._state != "connected" or self._ws is None:
                raise BridgeDisconnectedError(self._last_error or "Not connected to Kaggle Jupyter Server.")
            rid = secrets.token_hex(8)
            loop = asyncio.get_running_loop()
            fut: asyncio.Future = loop.create_future()
            self._pending[rid] = fut
            b64_body = base64.b64encode(body).decode("ascii") if body else ""
            code = f"__lab_dispatch({rid!r}, {method.upper()!r}, {path!r}, {b64_body!r}, {content_type!r}, {float(timeout_s)})"
            t0 = time.monotonic()
            try:
                await self._send_execute(code)
                res = await asyncio.wait_for(fut, timeout=timeout_s + 5.0)
                with self._lock:
                    self._latency_ms = int((time.monotonic() - t0) * 1000)
                return res
            except (BridgeDisconnectedError, asyncio.TimeoutError, Exception) as exc:
                self._pending.pop(rid, None)
                self._chunks.pop(rid, None)
                last_exc = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.6)
                    continue
                raise
        assert last_exc is not None
        raise last_exc


_BRIDGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Image Training Lab — Local Kaggle Bridge</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font:14px/1.5 Inter,"Segoe UI",system-ui,sans-serif;background:#eef6ff;color:#0b2545;min-height:100vh;display:grid;place-items:center;padding:24px}
.card{max-width:640px;width:100%;background:#fff;border:1px solid #b9d6f3;border-radius:16px;padding:28px;box-shadow:0 12px 32px #1c5a9a18}
h1{font-size:22px;margin-bottom:6px;letter-spacing:-.02em}
p.sub{color:#44638c;font-size:13.5px;margin-bottom:18px}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:700;padding:4px 12px;border-radius:999px;border:1px solid #c5ddfa;background:#f0f7ff;color:#0753c4;margin-bottom:14px}
.pill.ok{background:#e5f7f0;border-color:#a5e0cb;color:#0f6c4f}
.pill.warn{background:#fff5e0;border-color:#f2d292;color:#8a5300}
.pill.bad{background:#fdecef;border-color:#f2bdc7;color:#932935}
label{display:block;font-size:12.5px;font-weight:700;color:#44638c;margin-bottom:6px}
input{width:100%;padding:11px 12px;border:1px solid #b9d6f3;border-radius:9px;font:13px ui-monospace,Consolas,monospace;background:#f7fbff;color:#0b2545;margin-bottom:14px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button,a.btn{background:#0b72e7;color:#fff;border:1px solid transparent;border-radius:9px;padding:10px 18px;font:700 13.5px inherit;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center}
button.ghost,a.btn.ghost{background:#fff;color:#0b2545;border-color:#b9d6f3}
button.danger{background:#fff0f2;color:#932935;border-color:#f1bec8}
button:disabled{opacity:.45;cursor:not-allowed}
.meta{margin-top:16px;padding:12px;border-radius:10px;background:#f4f9ff;border:1px solid #d5e6f8;font-size:12.5px;color:#44638c;line-height:1.7}
.steps{margin-top:16px;font-size:13px;color:#44638c;padding-left:18px;line-height:1.8}
#err{color:#932935;font-weight:600;margin-top:10px;font-size:13px}
</style>
</head>
<body>
<div class="card">
  <h1>Local Kaggle Bridge</h1>
  <p class="sub">Zero Cloudflare · Zero public URL · Direct authenticated link to Kaggle's official Jupyter Server.</p>
  <span class="pill" id="stPill">● Disconnected</span>
  <label for="jUrl">Paste Kaggle Jupyter Server URL (Run → Kaggle Jupyter Server → VS Code Compatible URL)</label>
  <input id="jUrl" type="password" placeholder="https://kkb-production.jupyter-proxy.kaggle.net/k/.../proxy" autocomplete="off">
  <div class="row">
    <button id="connBtn">Connect</button>
    <button id="reconnBtn" class="ghost" disabled>Reconnect</button>
    <button id="discBtn" class="danger" disabled>Disconnect</button>
    <a id="openDash" class="btn ghost" href="/" style="display:none">Open Lab Dashboard →</a>
  </div>
  <div id="err" role="alert"></div>
  <div class="meta" id="metaBox">Status: waiting for URL</div>
  <ol class="steps">
    <li>Run <b>START_KAGGLE.py</b> in your Kaggle notebook (T4 ×2, Internet ON, <b>no Cloudflare tunnel</b>).</li>
    <li>In Kaggle menu: <b>Run → Kaggle Jupyter Server → Start / Copy VS Code Compatible URL</b>.</li>
    <li>Paste it above and click <b>Connect</b>. This bridge stays connected and <b>auto-reconnects</b> on drops.</li>
  </ol>
</div>
<script>
const $=id=>document.getElementById(id);
async function refresh(){
  try{
    const r=await fetch('/api/bridge/status',{cache:'no-store'});
    const s=await r.json();
    const cls=s.connected?'ok':(s.state==='auth_error'?'bad':(s.configured?'warn':''));
    $('stPill').className='pill '+cls;
    $('stPill').textContent='● '+(s.connected?'Connected'+(s.latency_ms!=null?' · '+s.latency_ms+' ms':''):s.state.replace('_',' '));
    $('reconnBtn').disabled=!s.configured;
    $('discBtn').disabled=!s.configured;
    $('openDash').style.display=s.connected?'inline-flex':'none';
    $('metaBox').textContent='State: '+s.state+' | Auto-reconnect: '+(s.auto_reconnect?'ON':'OFF')+' | Reconnects: '+s.reconnect_count+(s.kernel_id?' | Kernel: '+s.kernel_id:'')+(s.remote_ready?' | Lab backend: READY':' | Lab backend: waiting for START_KAGGLE.py')+(s.url_label?' | '+s.url_label:'');
    if(s.last_error&&!s.connected)$('err').textContent=s.last_error;
    else if(s.connected)$('err').textContent='';
  }catch(e){}
}
$('connBtn').onclick=async()=>{
  $('err').textContent='';$('connBtn').disabled=true;
  try{
    const r=await fetch('/api/bridge/connect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:$('jUrl').value.trim()})});
    const d=await r.json();
    if(!r.ok)throw new Error(d.detail||d.error||'Connection failed');
    $('jUrl').value='';
    await refresh();
    if(d.connected&&d.remote_ready)location.href='/';
  }catch(e){$('err').textContent=e.message}
  finally{$('connBtn').disabled=false}
};
$('reconnBtn').onclick=async()=>{await fetch('/api/bridge/reconnect',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});await refresh()};
$('discBtn').onclick=async()=>{await fetch('/api/bridge/disconnect',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});await refresh()};
refresh();setInterval(refresh,2500);
</script>
</body>
</html>"""


class ConnectBody(BaseModel):
    url: str = Field(min_length=1, max_length=4096)


def _check_local_origin(request: Request) -> None:
    if request.method != "POST":
        return
    origin = request.headers.get("origin", "").strip()
    if origin:
        host = (urlparse(origin).hostname or "").lower()
        if host not in _LOCAL_TEST_HOSTS:
            raise HTTPException(403, "Cross-origin POST rejected.")


def create_bridge_app(bridge: KaggleJupyterBridge | None = None, *, initial_url: str | None = None) -> FastAPI:
    br = bridge or KaggleJupyterBridge()

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        if initial_url:
            try:
                await br.configure_and_start(initial_url)
            except Exception:
                pass
        try:
            yield
        finally:
            await br.disconnect()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.bridge = br

    @app.get("/bridge")
    async def bridge_page():
        return HTMLResponse(_BRIDGE_HTML, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.get("/")
    async def home():
        if not br.status()["configured"]:
            return RedirectResponse("/bridge", status_code=303)
        return FileResponse(ROOT / "web/index.html", headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.get("/api/bridge/status")
    async def bridge_status():
        return br.status()

    @app.post("/api/bridge/connect")
    async def bridge_connect(body: ConnectBody, request: Request):
        _check_local_origin(request)
        try:
            return await br.configure_and_start(body.url)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/bridge/reconnect")
    async def bridge_reconnect(request: Request):
        _check_local_origin(request)
        try:
            return await br.trigger_reconnect()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/bridge/disconnect")
    async def bridge_disconnect(request: Request):
        _check_local_origin(request)
        await br.disconnect()
        return br.status()

    @app.api_route("/api/{path:path}", methods=["GET", "POST"])
    async def proxy_api(path: str, request: Request):
        _check_local_origin(request)
        if not br.status()["configured"]:
            return JSONResponse(
                {"error": "Open http://127.0.0.1/bridge and paste your Kaggle Jupyter Server URL.", "detail": "Not connected to Kaggle Jupyter Server."},
                status_code=503,
            )
        target = f"/api/{path}"
        if request.url.query:
            target += f"?{request.url.query}"
        body = await request.body() if request.method == "POST" else b""
        ctype = request.headers.get("content-type", "application/json")
        timeout_s = 120.0 if ("generate" in path or "download" in path) else 35.0
        try:
            status_code, resp_ct, resp_cd, raw = await br.request(
                request.method, target, body=body, content_type=ctype, timeout_s=timeout_s,
            )
        except PermissionError as exc:
            return JSONResponse({"error": str(exc), "detail": str(exc)}, status_code=401)
        except (BridgeDisconnectedError, asyncio.TimeoutError) as exc:
            msg = _scrub(str(exc) or "Kaggle Jupyter bridge reconnecting…")
            return JSONResponse({"error": msg, "detail": msg}, status_code=503)
        hdrs = {"Cache-Control": "no-store", "X-Lab-Bridge": "jupyter-ws"}
        if resp_cd:
            hdrs["Content-Disposition"] = resp_cd
        return Response(content=raw, status_code=status_code, media_type=resp_ct.split(";", 1)[0].strip() or "application/octet-stream", headers=hdrs)

    return app
