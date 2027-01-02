"""Zero-Cloudflare local bridge forwarding browser /api/* traffic to Kaggle's official Jupyter Server.

Architecture:
- Runs strictly on http://127.0.0.1:<port> on the user's own PC (never exposed publicly).
- Connects outbound ONLY to the user's authenticated Kaggle Jupyter Server URL
  (Run -> Kaggle Jupyter Server -> Copy 'VS Code Compatible URL').
- Serializes all connect/reconnect/disconnect lifecycle transitions under an asyncio.Lock
  with per-generation cancellation tokens so stale supervisors can never clobber new state.
- Maintains a persistent, auto-reconnecting WebSocket to a lightweight helper kernel
  (zero GPU VRAM, <25 MB RAM) with periodic heartbeats, kernel error detection,
  automatic re-bootstrap, chunk integrity verification, and dynamic lab_bridge.json reload.
- Never logs, prints, or persists the Kaggle JWT or lab access token in plaintext.
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from src.config import ROOT

_ALLOWED_KAGGLE_SUFFIXES = (".jupyter-proxy.kaggle.net", ".kaggle.net", ".kaggle.com")
_LOCAL_TEST_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Installed inside our dedicated idle helper kernel on Kaggle.
# Uses stdlib only, bypasses any container HTTP proxy for loopback, reloads lab_bridge.json
# on 401/connection errors, verifies live /api/ping when multiple candidates exist,
# and guards every stdout emit with a lock so concurrent RPCs never interleave lines.
_REMOTE_BOOTSTRAP = r'''
import base64, concurrent.futures, glob, json, os, sys, threading, urllib.error, urllib.request
from pathlib import Path

if globals().get("__lab_bridge_ver", 0) < 3:
    __lab_bridge_lock = globals().get("__lab_bridge_lock") or threading.Lock()
    __lab_bridge_cfg_lock = globals().get("__lab_bridge_cfg_lock") or threading.Lock()
    __lab_fast_pool = globals().get("__lab_fast_pool") or concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="lab-rpc-fast")
    __lab_slow_pool = globals().get("__lab_slow_pool") or concurrent.futures.ThreadPoolExecutor(max_workers=6, thread_name_prefix="lab-rpc-slow")
    __lab_bridge_cfg = globals().get("__lab_bridge_cfg") or {"port": 8000, "token": "", "ts": 0.0}
    __lab_opener = globals().get("__lab_opener") or urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __lab_emit(prefix, rid, text):
        with __lab_bridge_lock:
            sys.stdout.write(f"{prefix}:{rid}:{text}\n")
            sys.stdout.flush()

    def __lab_ping_local(port, token, timeout_s=2.0):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{int(port)}/api/ping",
                headers={"Cookie": f"lab_v2_token={token}"},
                method="GET",
            )
            with __lab_opener.open(req, timeout=timeout_s) as resp:
                return 200 <= resp.status < 400
        except Exception:
            return False

    def __lab_load_cfg(probe_live=False):
        cands = []
        env_p = os.getenv("LAB_BRIDGE_FILE", "").strip()
        if env_p:
            cands.append(env_p)
        cands.extend([
            "/kaggle/temp/lab_bridge.json",
            "/kaggle/temp/image-lab-v2/lab_bridge.json",
        ])
        cands.extend(sorted(glob.glob("/kaggle/temp/*/lab_bridge.json")))
        parsed = []
        seen = set()
        for p in cands:
            if p in seen:
                continue
            seen.add(p)
            try:
                fp = Path(p)
                if fp.is_file():
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    tok = str(doc.get("token") or "")
                    if tok:
                        port = int(doc.get("port") or 8000)
                        ts = float(doc.get("ts") or fp.stat().st_mtime)
                        parsed.append((ts, port, tok))
            except Exception:
                continue
        parsed.sort(key=lambda x: x[0], reverse=True)
        chosen = None
        alive = False
        if probe_live and parsed:
            for item in parsed:
                if __lab_ping_local(item[1], item[2], timeout_s=1.5):
                    chosen = item
                    alive = True
                    break
        if chosen is None and parsed:
            chosen = parsed[0]
        if chosen is not None:
            with __lab_bridge_cfg_lock:
                __lab_bridge_cfg["ts"] = chosen[0]
                __lab_bridge_cfg["port"] = chosen[1]
                __lab_bridge_cfg["token"] = chosen[2]
                __lab_bridge_cfg["alive"] = alive
            return True
        with __lab_bridge_cfg_lock:
            __lab_bridge_cfg["alive"] = False
        return False

    def __lab_do_http(rid, method, path, b64_body, ctype, timeout_s, range_hdr=""):
        def _once():
            with __lab_bridge_cfg_lock:
                port = int(__lab_bridge_cfg.get("port") or 8000)
                tok = str(__lab_bridge_cfg.get("token") or "")
            url = f"http://127.0.0.1:{port}{path}"
            headers = {"Cookie": f"lab_v2_token={tok}", "Accept-Encoding": "identity"}
            if range_hdr:
                headers["Range"] = range_hdr
            data = None
            if method.upper() == "POST":
                data = base64.b64decode(b64_body) if b64_body else b"{}"
                headers["Content-Type"] = ctype or "application/json"
            req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
            try:
                with __lab_opener.open(req, timeout=timeout_s) as resp:
                    return resp.status, dict(resp.headers), resp.read()
            except urllib.error.HTTPError as err:
                return err.code, dict(err.headers or {}), err.read()

        try:
            with __lab_bridge_cfg_lock:
                has_tok = bool(__lab_bridge_cfg.get("token"))
            if not has_tok:
                __lab_load_cfg(probe_live=True)
                with __lab_bridge_cfg_lock:
                    has_tok = bool(__lab_bridge_cfg.get("token"))
            if not has_tok:
                payload = json.dumps({"s": 503, "ct": "application/json", "cd": "", "b": base64.b64encode(
                    json.dumps({"error": "Lab server not running yet inside Kaggle. Run START_KAGGLE.py first.", "detail": "Lab server not running yet inside Kaggle. Run START_KAGGLE.py first."}).encode()
                ).decode("ascii")})
                __lab_emit("LAB_RPC", rid, payload)
                return
            is_safe_retry = method.upper() in ("GET", "HEAD")
            try:
                status, hdrs, raw = _once()
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                if is_safe_retry and __lab_load_cfg(probe_live=True):
                    status, hdrs, raw = _once()
                else:
                    raise
            if status == 401 and __lab_load_cfg(probe_live=True):
                if is_safe_retry:
                    status, hdrs, raw = _once()
            low = {k.lower(): v for k, v in hdrs.items()}
            ct = low.get("content-type", "application/json")
            cd = low.get("content-disposition", "")
            cr = low.get("content-range", "")
            cl = low.get("content-length", "")
            ar = low.get("accept-ranges", "")
            if len(raw) <= 262144:
                meta = {"s": int(status), "ct": ct, "cd": cd, "cr": cr, "cl": cl, "ar": ar, "b": base64.b64encode(raw).decode("ascii")}
                __lab_emit("LAB_RPC", rid, json.dumps(meta))
            else:
                b64 = base64.b64encode(raw).decode("ascii")
                chunk_sz = 196608
                total = (len(b64) + chunk_sz - 1) // chunk_sz
                for idx in range(total):
                    part = b64[idx * chunk_sz : (idx + 1) * chunk_sz]
                    __lab_emit("LAB_CHUNK", rid, f"{idx}/{total}:{part}")
                meta = {"s": int(status), "ct": ct, "cd": cd, "cr": cr, "cl": cl, "ar": ar, "chunks": total}
                __lab_emit("LAB_RPC", rid, json.dumps(meta))
        except Exception as exc:
            msg = json.dumps({"error": f"Bridge upstream error: {type(exc).__name__}", "detail": f"Bridge upstream error: {type(exc).__name__}"}).encode()
            __lab_emit("LAB_RPC", rid, json.dumps({"s": 502, "ct": "application/json", "cd": "", "b": base64.b64encode(msg).decode("ascii")}))

    def __lab_dispatch(rid, method, path, b64_body="", ctype="application/json", timeout_s=35.0, range_hdr=""):
        p_base = str(path or "").split("?", 1)[0].rstrip("/")
        is_fast = method.upper() in ("GET", "HEAD") and p_base in (
            "/api/ping", "/api/health", "/api/status", "/api/datasets", "/api/projects",
        )
        pool = __lab_fast_pool if is_fast else __lab_slow_pool
        pool.submit(__lab_do_http, rid, method, path, b64_body, ctype, float(timeout_s), range_hdr)

    def __lab_heartbeat():
        ok = __lab_load_cfg(probe_live=True)
        with __lab_bridge_cfg_lock:
            port = int(__lab_bridge_cfg.get("port") or 8000)
            alive = 1 if (ok and __lab_bridge_cfg.get("alive")) else 0
        __lab_emit("LAB_HB", str(port), f"{int(ok)}:{alive}")

    __lab_bridge_ready = True
    __lab_bridge_ver = 3

__lab_ok = __lab_load_cfg(probe_live=True)
with __lab_bridge_cfg_lock:
    __lab_port = int(__lab_bridge_cfg.get("port") or 8000)
    __lab_alive = 1 if (__lab_ok and __lab_bridge_cfg.get("alive")) else 0
__lab_emit("LAB_BOOT_OK", str(int(__lab_ok)), f"{__lab_port}:{__lab_alive}")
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


def _normalize_jupyter_path(path: str) -> str:
    """Strip UI subpaths (/lab, /tree, /notebooks/...) so REST/WS endpoints always hit the Jupyter root."""
    p = path.rstrip("/")
    p = re.sub(r"/(?:lab|tree|notebooks|edit|terminals|consoles)(?:/.*)?$", "", p, flags=re.I)
    return p.rstrip("/")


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
    path = _normalize_jupyter_path(parsed.path)
    qs = parse_qs(parsed.query)
    token = (qs.get("token") or [""])[0].strip()
    netloc = parsed.netloc
    http_base = f"{parsed.scheme}://{netloc}{path}"
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    ws_base = f"{ws_scheme}://{netloc}{path}"
    safe_path = re.sub(r"/k/[^/]+/[^/]+", "/k/[session]/[token]", path)
    label = f"{parsed.scheme}://{host}{safe_path}"
    return http_base, ws_base, token, label


def _ws_http_status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    if isinstance(code, int):
        return code
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


class BridgeDisconnectedError(RuntimeError):
    """Retryable disconnect error raised when the WebSocket drops mid-flight."""


class KaggleJupyterBridge:
    """Persistent, serialized, auto-reconnecting multiplexed client over Kaggle's Jupyter WebSocket."""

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
        self._gen = 0
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._ws = None
        self._supervisor_task: asyncio.Task | None = None
        self._pending: dict[str, asyncio.Future] = {}
        self._pending_msg_ids: dict[str, str] = {}  # jupyter msg_id -> rid
        self._chunks: dict[str, dict[int, str]] = {}
        self._bg_tasks: set[asyncio.Task] = set()
        self._boot_event: asyncio.Event | None = None
        self._boot_msg_id: str | None = None
        self._boot_ok = False
        self._last_hb_at = 0.0
        self._last_rx_at = 0.0
        self._hb_event: asyncio.Event | None = None
        self._hb_interval_s = 25.0
        self._lock = threading.Lock()
        self._op_lock = asyncio.Lock()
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

    def _set_state(self, state: str, error: str | None = None, *, gen: int | None = None) -> None:
        with self._lock:
            if gen is not None and gen != self._gen:
                return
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

    async def _stop_supervisor_locked(self) -> None:
        self._gen += 1
        self._stop_event.set()
        self._wake_event.set()
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await asyncio.wait_for(ws.close(), timeout=3.0)
            except Exception:
                pass
        task = self._supervisor_task
        self._supervisor_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=4.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        self._fail_all_pending(BridgeDisconnectedError("Bridge disconnected."))

    def _start_supervisor_locked(self) -> int:
        gen = self._gen
        stop_ev = asyncio.Event()
        wake_ev = asyncio.Event()
        self._stop_event = stop_ev
        self._wake_event = wake_ev
        self._supervisor_task = asyncio.create_task(self._supervisor_loop(gen, stop_ev, wake_ev))
        return gen

    async def _wait_handshake(self, timeout_s: float = 12.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = self.status()
            if st["state"] in ("connected", "auth_error", "disconnected"):
                return
            await asyncio.sleep(0.15)

    async def configure_and_start(self, raw_url: str) -> dict[str, Any]:
        http_base, ws_base, token, label = parse_jupyter_url(raw_url)
        async with self._op_lock:
            old_base, old_kid, old_hdrs = self._http_base, self._kernel_id, self._auth_headers()
            await self._stop_supervisor_locked()
            if old_base and old_kid and old_base != http_base:
                await self._delete_kernel_best_effort(old_base, old_kid, old_hdrs)
            with self._lock:
                reuse_kid = old_kid if old_base == http_base else None
                self._http_base = http_base
                self._ws_base = ws_base
                self._token = token
                self._display_url = label
                self._kernel_id = reuse_kid
                self._reconnect_count = 0
                self._remote_ready = False
                self._last_error = None
                self._state = "connecting"
            self._start_supervisor_locked()
        await self._wait_handshake(timeout_s=12.0)
        return self.status()

    async def trigger_reconnect(self) -> dict[str, Any]:
        async with self._op_lock:
            if not self._http_base:
                raise ValueError("No Kaggle Jupyter Server URL configured yet.")
            await self._stop_supervisor_locked()
            with self._lock:
                self._reconnect_count += 1
                self._last_error = None
                self._state = "reconnecting"
                self._remote_ready = False
            self._start_supervisor_locked()
        await self._wait_handshake(timeout_s=8.0)
        return self.status()

    async def disconnect(self) -> None:
        async with self._op_lock:
            base, kid, hdrs = self._http_base, self._kernel_id, self._auth_headers()
            await self._stop_supervisor_locked()
            with self._lock:
                self._kernel_id = None
                self._remote_ready = False
                self._state = "disconnected"
                self._connected_at = None
                self._last_error = None
        # Cleanup helper kernel OUTSIDE _op_lock so slow/dead Kaggle sessions never freeze local state.
        if base and kid:
            t = asyncio.create_task(self._delete_kernel_best_effort(base, kid, hdrs))
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)

    @staticmethod
    async def _delete_kernel_best_effort(http_base: str, kernel_id: str, headers: dict[str, str]) -> None:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                await client.delete(f"{http_base}/api/kernels/{kernel_id}", headers=headers)
        except Exception:
            pass

    def _fail_all_pending(self, exc: BaseException) -> None:
        for rid, fut in list(self._pending.items()):
            self._pending.pop(rid, None)
            self._chunks.pop(rid, None)
            if not fut.done():
                fut.set_exception(exc)
        self._pending_msg_ids.clear()

    async def _ensure_kernel(self, client: httpx.AsyncClient, gen: int) -> str:
        if self._kernel_id:
            r = await client.get(
                f"{self._http_base}/api/kernels/{self._kernel_id}",
                headers=self._auth_headers(),
            )
            if r.status_code == 200:
                return self._kernel_id
            if r.status_code in (401, 403):
                raise PermissionError("Kaggle Jupyter Server rejected the URL token (session expired).")
            with self._lock:
                if gen == self._gen:
                    self._kernel_id = None
        r = await client.post(
            f"{self._http_base}/api/kernels",
            headers=self._auth_headers(),
            json={"name": "python3"},
        )
        if r.status_code in (401, 403):
            raise PermissionError("Kaggle Jupyter Server rejected the URL token (session expired).")
        if r.status_code == 404:
            raise PermissionError("Kaggle Jupyter Server URL was not found or has stopped (copy a fresh URL from Kaggle).")
        r.raise_for_status()
        kid = str(r.json()["id"])
        with self._lock:
            if gen == self._gen:
                self._kernel_id = kid
        return kid

    async def _send_execute(self, ws, code: str, *, msg_id: str | None = None) -> str:
        if ws is None:
            raise BridgeDisconnectedError("Bridge WebSocket is not connected.")
        msg_id = msg_id or secrets.token_hex(12)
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

    def _handle_stream_line(self, line: str, gen: int) -> None:
        if gen != self._gen:
            return
        self._last_rx_at = time.monotonic()
        if line.startswith("LAB_BOOT_OK:") or line.startswith("LAB_HB:"):
            parts = line.split(":")
            if line.startswith("LAB_BOOT_OK:"):
                ok = len(parts) > 1 and parts[1] == "1"
                port = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 8000
                alive = parts[3] == "1" if len(parts) > 3 else ok
                with self._lock:
                    if gen == self._gen:
                        self._remote_ready = bool(ok and alive)
                        self._remote_port = port
                        self._last_hb_at = time.monotonic()
                self._boot_ok = True
                if self._boot_event is not None:
                    self._boot_event.set()
            else:
                port = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 8000
                ok = len(parts) > 2 and parts[2] == "1"
                alive = len(parts) > 3 and parts[3] == "1"
                with self._lock:
                    if gen == self._gen:
                        self._remote_ready = bool(ok and alive)
                        self._remote_port = port
                        self._last_hb_at = time.monotonic()
                if self._hb_event is not None:
                    self._hb_event.set()
            return
        if line.startswith("LAB_CHUNK:"):
            rest = line[len("LAB_CHUNK:") :]
            rid, _, body = rest.partition(":")
            if not rid or rid not in self._pending:
                return
            header, _, part = body.partition(":")
            idx_s, _, _tot_s = header.partition("/")
            if idx_s.isdigit():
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
                    if len(parts_map) != n or any(i not in parts_map for i in range(n)):
                        raise BridgeDisconnectedError(f"Incomplete chunked transfer ({len(parts_map)}/{n}).")
                    b64 = "".join(parts_map[i] for i in range(n))
                    raw = base64.b64decode(b64)
                else:
                    raw = base64.b64decode(meta.get("b", ""))
                code = int(meta["s"])
                with self._lock:
                    if gen == self._gen:
                        if 200 <= code < 500:
                            self._remote_ready = True
                        elif code in (502, 503):
                            self._remote_ready = False
                hdrs = {
                    "ct": str(meta.get("ct", "application/json")),
                    "cd": str(meta.get("cd", "")),
                    "cr": str(meta.get("cr", "")),
                    "cl": str(meta.get("cl", "")),
                    "ar": str(meta.get("ar", "")),
                }
                fut.set_result((code, hdrs, raw))
            except Exception as exc:
                fut.set_exception(BridgeDisconnectedError(f"Malformed RPC reply: {exc}"))

    async def _rebootstrap_if_needed(self, ws, gen: int) -> None:
        if ws is None or gen != self._gen:
            return
        try:
            self._boot_msg_id = await self._send_execute(ws, _REMOTE_BOOTSTRAP)
        except Exception:
            pass

    async def _reader_loop(self, ws, gen: int) -> None:
        buf = ""
        async for raw_msg in ws:
            if gen != self._gen:
                return
            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue
            mtype = msg.get("msg_type") or (msg.get("header") or {}).get("msg_type")
            content = msg.get("content") or {}
            if mtype == "stream":
                # Ignore stderr so warnings never corrupt line-framed LAB_CHUNK / LAB_RPC payloads.
                if content.get("name", "stdout") != "stdout":
                    continue
                chunk = str(content.get("text") or "")
                buf += chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    if line:
                        self._handle_stream_line(line, gen)
            elif mtype == "error":
                parent_id = (msg.get("parent_header") or {}).get("msg_id", "")
                ename = str(content.get("ename", "Error"))
                evalue = _scrub(str(content.get("evalue", "")), extra=(self._token,))
                rid = self._pending_msg_ids.pop(parent_id, None)
                if rid:
                    fut = self._pending.pop(rid, None)
                    self._chunks.pop(rid, None)
                    if fut is not None and not fut.done():
                        fut.set_exception(BridgeDisconnectedError(f"Remote kernel {ename}: {evalue}"))
                if "__lab_dispatch" in evalue or "__lab_heartbeat" in evalue or parent_id == self._boot_msg_id:
                    t = asyncio.create_task(self._rebootstrap_if_needed(ws, gen))
                    self._bg_tasks.add(t)
                    t.add_done_callback(self._bg_tasks.discard)
        if buf and gen == self._gen:
            self._handle_stream_line(buf, gen)

    async def _heartbeat_loop(self, ws, gen: int, stop_ev: asyncio.Event) -> None:
        while not stop_ev.is_set() and gen == self._gen:
            interval = 4.0 if not self._remote_ready else self._hb_interval_s
            try:
                await asyncio.wait_for(stop_ev.wait(), timeout=interval)
                return
            except asyncio.TimeoutError:
                pass
            if stop_ev.is_set() or gen != self._gen:
                return
            # Data chunks actively flowing over the WebSocket already prove liveness;
            # firing __lab_heartbeat() mid-download starves the proxy and drops the socket.
            if self._remote_ready and (time.monotonic() - self._last_rx_at) < 20.0:
                continue
            hb_ev = asyncio.Event()
            self._hb_event = hb_ev
            try:
                await self._send_execute(ws, "__lab_heartbeat()")
                await asyncio.wait_for(hb_ev.wait(), timeout=10.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if gen == self._gen and not stop_ev.is_set():
                    try:
                        await ws.close()
                    except Exception:
                        pass
                    raise BridgeDisconnectedError(f"Heartbeat timeout: {type(exc).__name__}") from exc
                return

    async def _supervisor_loop(self, gen: int, stop_ev: asyncio.Event, wake_ev: asyncio.Event) -> None:
        import websockets

        backoff = 1.0
        while not stop_ev.is_set() and gen == self._gen:
            started = time.monotonic()
            reader_task: asyncio.Task | None = None
            hb_task: asyncio.Task | None = None
            try:
                self._set_state(
                    "connecting" if self._reconnect_count == 0 else "reconnecting",
                    self._last_error,
                    gen=gen,
                )
                async with httpx.AsyncClient(timeout=20.0) as client:
                    kid = await self._ensure_kernel(client, gen)
                if stop_ev.is_set() or gen != self._gen:
                    return
                ws_url = self._add_token_qs(f"{self._ws_base}/api/kernels/{kid}/channels?session_id={self._session_id}")
                async with websockets.connect(
                    ws_url,
                    additional_headers=self._auth_headers() or None,
                    open_timeout=20,
                    close_timeout=5,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=64 * 1024 * 1024,
                ) as ws:
                    if stop_ev.is_set() or gen != self._gen:
                        return
                    self._ws = ws
                    self._boot_event = asyncio.Event()
                    self._boot_ok = False
                    reader_task = asyncio.create_task(self._reader_loop(ws, gen))
                    self._boot_msg_id = await self._send_execute(ws, _REMOTE_BOOTSTRAP)
                    await asyncio.wait_for(self._boot_event.wait(), timeout=20.0)
                    if stop_ev.is_set() or gen != self._gen:
                        return
                    with self._lock:
                        if gen == self._gen:
                            self._state = "connected"
                            self._connected_at = time.monotonic()
                            self._last_error = None
                    hb_task = asyncio.create_task(self._heartbeat_loop(ws, gen, stop_ev))
                    done, pending = await asyncio.wait(
                        {reader_task, hb_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for t in pending:
                        t.cancel()
                        try:
                            await t
                        except (asyncio.CancelledError, Exception):
                            pass
                    for t in done:
                        exc = t.exception()
                        if exc is not None:
                            raise exc
                    raise BridgeDisconnectedError("Kaggle Jupyter WebSocket closed.")
            except PermissionError as exc:
                self._set_state("auth_error", str(exc), gen=gen)
                if gen == self._gen:
                    self._fail_all_pending(exc)
                return
            except asyncio.CancelledError:
                for t in (hb_task, reader_task):
                    if t is not None and not t.done():
                        t.cancel()
                        try:
                            await t
                        except (asyncio.CancelledError, Exception):
                            pass
                raise
            except Exception as exc:
                code = _ws_http_status(exc)
                if code in (401, 403):
                    err = PermissionError("Kaggle Jupyter Server rejected the URL token (copy a fresh URL from Kaggle).")
                    self._set_state("auth_error", str(err), gen=gen)
                    if gen == self._gen:
                        self._fail_all_pending(err)
                    return
                if code in (404, 410):
                    with self._lock:
                        if gen == self._gen:
                            self._kernel_id = None
                if gen != self._gen or stop_ev.is_set():
                    return
                self._ws = None
                self._fail_all_pending(BridgeDisconnectedError(_scrub(str(exc), extra=(self._token,))))
                for t in (hb_task, reader_task):
                    if t is not None and not t.done():
                        t.cancel()
                        try:
                            await t
                        except (asyncio.CancelledError, Exception):
                            pass
                if (time.monotonic() - started) >= 10.0:
                    backoff = 1.0
                with self._lock:
                    if gen != self._gen:
                        return
                    self._reconnect_count += 1
                    self._state = "reconnecting"
                    self._remote_ready = False
                    self._connected_at = None
                    self._last_error = f"{type(exc).__name__}: {_scrub(str(exc), extra=(self._token,))} (retrying in {int(backoff)}s)"
                wake_ev.clear()
                try:
                    await asyncio.wait_for(wake_ev.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(15.0, backoff * 2.0)

    async def request_meta(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        content_type: str = "application/json",
        timeout_s: float = 35.0,
        range_hdr: str = "",
        attempts: int | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        is_get = method.upper() == "GET"
        max_attempts = attempts if attempts is not None else (2 if is_get else 1)
        last_exc: BaseException | None = None
        for attempt in range(max_attempts):
            if self._state != "connected" or self._ws is None:
                for _ in range(35):
                    if self._state == "connected" and self._ws is not None:
                        break
                    if self._state in ("auth_error", "disconnected"):
                        break
                    await asyncio.sleep(0.2)
            if self._state == "auth_error":
                raise PermissionError(self._last_error or "Kaggle Jupyter session expired. Paste a fresh URL at /bridge.")
            if self._state != "connected" or self._ws is None:
                raise BridgeDisconnectedError(self._last_error or "Not connected to Kaggle Jupyter Server.")
            rid = secrets.token_hex(8)
            loop = asyncio.get_running_loop()
            fut: asyncio.Future = loop.create_future()
            self._pending[rid] = fut
            b64_body = base64.b64encode(body).decode("ascii") if body else ""
            code = f"__lab_dispatch({rid!r}, {method.upper()!r}, {path!r}, {b64_body!r}, {content_type!r}, {float(timeout_s)}, {range_hdr!r})"
            t0 = time.monotonic()
            msg_id = secrets.token_hex(12)
            self._pending_msg_ids[msg_id] = rid
            try:
                await self._send_execute(self._ws, code, msg_id=msg_id)
                res = await asyncio.wait_for(fut, timeout=timeout_s + 5.0)
                with self._lock:
                    self._latency_ms = int((time.monotonic() - t0) * 1000)
                return res
            except PermissionError:
                raise
            except (BridgeDisconnectedError, asyncio.TimeoutError, Exception) as exc:
                self._pending.pop(rid, None)
                self._chunks.pop(rid, None)
                self._pending_msg_ids.pop(msg_id, None)
                last_exc = exc
                if self._state in ("auth_error", "disconnected"):
                    raise
                if attempt + 1 < max_attempts:
                    await asyncio.sleep(0.6)
                    continue
                raise
            finally:
                self._pending_msg_ids.pop(msg_id, None)
        assert last_exc is not None
        raise last_exc

    async def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        content_type: str = "application/json",
        timeout_s: float = 35.0,
    ) -> tuple[int, str, str, bytes]:
        code, hdrs, raw = await self.request_meta(
            method, path, body=body, content_type=content_type, timeout_s=timeout_s,
        )
        return code, hdrs.get("ct", "application/json"), hdrs.get("cd", ""), raw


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
let busy=false;
async function postJson(url,body={}){
  const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json().catch(()=>({}));
  if(!r.ok)throw new Error(d.detail||d.error||'Request failed ('+r.status+')');
  return d;
}
function applyStatus(s){
  const cls=s.connected?'ok':(s.state==='auth_error'?'bad':(s.configured&&s.state!=='disconnected'?'warn':''));
  $('stPill').className='pill '+cls;
  $('stPill').textContent='● '+(s.connected?'Connected'+(s.latency_ms!=null?' · '+s.latency_ms+' ms':''):s.state.replace('_',' '));
  $('connBtn').disabled=busy;
  $('reconnBtn').disabled=busy||!s.configured;
  $('discBtn').disabled=busy||(!s.configured||s.state==='disconnected');
  $('openDash').style.display=s.connected?'inline-flex':'none';
  $('metaBox').textContent='State: '+s.state+' | Auto-reconnect: '+(s.auto_reconnect?'ON':'OFF')+' | Reconnects: '+s.reconnect_count+(s.kernel_id?' | Kernel: '+s.kernel_id:'')+(s.remote_ready?' | Lab backend: READY':' | Lab backend: waiting for START_KAGGLE.py')+(s.url_label?' | '+s.url_label:'');
  if(s.last_error&&!s.connected)$('err').textContent=s.last_error;
  else if(s.connected)$('err').textContent='';
}
async function refresh(){
  const ac=new AbortController();const t=setTimeout(()=>ac.abort(),6000);
  try{
    const r=await fetch('/api/bridge/status',{cache:'no-store',signal:ac.signal});
    if(!r.ok)throw new Error('Local bridge status error ('+r.status+')');
    applyStatus(await r.json());
  }catch(e){
    $('stPill').className='pill bad';
    $('stPill').textContent='● local server unreachable';
    $('err').textContent='Local bridge server on 127.0.0.1 is not responding.';
  }finally{clearTimeout(t)}
}
$('connBtn').onclick=async()=>{
  const url=$('jUrl').value.trim();
  if(!url){$('err').textContent='Paste your Kaggle Jupyter Server URL first.';return}
  $('err').textContent='';busy=true;$('connBtn').disabled=true;$('reconnBtn').disabled=true;
  try{
    const d=await postJson('/api/bridge/connect',{url});
    applyStatus(d);
    if(d.connected){$('jUrl').value='';if(d.remote_ready)location.href='/'}
    else if(d.last_error){$('err').textContent=d.last_error}
  }catch(e){$('err').textContent=e.message}
  finally{busy=false;await refresh()}
};
$('reconnBtn').onclick=async()=>{
  $('err').textContent='';busy=true;$('reconnBtn').disabled=true;
  try{const d=await postJson('/api/bridge/reconnect',{});applyStatus(d)}
  catch(e){$('err').textContent=e.message}
  finally{busy=false;await refresh()}
};
$('discBtn').onclick=async()=>{
  $('err').textContent='';busy=true;$('discBtn').disabled=true;
  try{const d=await postJson('/api/bridge/disconnect',{});applyStatus(d)}
  catch(e){$('err').textContent=e.message}
  finally{busy=false;await refresh()}
};
$('jUrl').onkeydown=e=>{if(e.key==='Enter')$('connBtn').click()};
refresh();setInterval(refresh,2000);
</script>
</body>
</html>"""


class ConnectBody(BaseModel):
    url: str = Field(min_length=1, max_length=4096)


def _check_local_host(request: Request) -> None:
    host_hdr = request.headers.get("host", "").strip()
    if not host_hdr:
        raise HTTPException(403, "Missing Host header rejected.")
    client_host = request.client.host if request.client else ""
    if client_host == "testclient" and host_hdr == "testserver":
        return
    try:
        parsed = urlparse(f"http://{host_hdr}")
        port = parsed.port or 80
    except ValueError:
        raise HTTPException(403, "Invalid Host header.") from None
    host = (parsed.hostname or "").lower()
    if host not in _LOCAL_TEST_HOSTS or parsed.username or parsed.password:
        raise HTTPException(403, "Non-local Host header rejected (DNS rebinding protection).")
    server = request.scope.get("server")
    if server and len(server) >= 2 and server[1]:
        expected_port = int(server[1])
        if port != expected_port:
            raise HTTPException(403, "Host header port mismatch rejected.")


def _check_local_origin(request: Request) -> None:
    if request.method != "POST":
        return
    origin = request.headers.get("origin", "").strip()
    if not origin and "origin" not in request.headers and not request.headers.get("sec-fetch-site"):
        return
    try:
        sent = urlparse(origin)
        target = urlparse(f"{request.url.scheme}://{request.headers.get('host', '')}")
        default = 443 if target.scheme == "https" else 80
        valid = (sent.scheme == target.scheme and sent.hostname in _LOCAL_TEST_HOSTS
                 and sent.hostname == target.hostname and (sent.port or default) == (target.port or default)
                 and sent.username is None and sent.password is None
                 and not (sent.path or sent.params or sent.query or sent.fragment))
    except ValueError:
        valid = False
    if not valid:
        raise HTTPException(403, "Cross-origin POST rejected.")


def create_bridge_app(bridge: KaggleJupyterBridge | None = None, *, initial_url: str | None = None) -> FastAPI:
    br = bridge or KaggleJupyterBridge()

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

    @app.middleware("http")
    async def _host_guard(request: Request, call_next):
        try:
            _check_local_host(request)
        except HTTPException as exc:
            return JSONResponse({"error": str(exc.detail), "detail": str(exc.detail)}, status_code=exc.status_code)
        return await call_next(request)

    @app.get("/bridge")
    async def bridge_page():
        return HTMLResponse(_BRIDGE_HTML, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.get("/")
    async def home():
        st = br.status()
        if not st["configured"] or st["state"] in ("disconnected", "auth_error"):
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
        st = br.status()
        if not st["configured"] or st["state"] == "disconnected":
            return JSONResponse(
                {"error": "Disconnected. Open http://127.0.0.1:8080/bridge to reconnect.", "detail": "Not connected to Kaggle Jupyter Server."},
                status_code=503,
            )
        target = f"/api/{path}"
        if request.url.query:
            target += f"?{request.url.query}"
        body = await request.body() if request.method == "POST" else b""
        ctype = request.headers.get("content-type", "application/json")
        if request.method == "GET" and path.rstrip("/").endswith("/download"):
            slice_bytes = 524288  # 512 KiB per HTTP Range slice (gentle on Jupyter WebSocket)
            req_range = request.headers.get("range", "").strip()
            m_req = re.fullmatch(r"bytes=(\d+)-(\d*)", req_range)
            start_pos = int(m_req.group(1)) if m_req else 0
            req_end = int(m_req.group(2)) if (m_req and m_req.group(2)) else None
            first_end = start_pos + slice_bytes - 1 if req_end is None else min(req_end, start_pos + slice_bytes - 1)
            try:
                status_code, resp_hdrs, first_raw = await br.request_meta(
                    "GET", target, timeout_s=45.0, range_hdr=f"bytes={start_pos}-{first_end}", attempts=3,
                )
            except PermissionError as exc:
                return JSONResponse({"error": str(exc), "detail": str(exc)}, status_code=401)
            except (BridgeDisconnectedError, asyncio.TimeoutError) as exc:
                msg = _scrub(str(exc) or "Kaggle Jupyter bridge reconnecting…")
                return JSONResponse({"error": msg, "detail": msg}, status_code=503)

            resp_ct = resp_hdrs.get("ct", "application/octet-stream").split(";", 1)[0].strip() or "application/octet-stream"
            hdrs = {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Accept-Ranges": "bytes",
                "X-Lab-Bridge": "jupyter-ws-stream",
            }
            if resp_hdrs.get("cd"):
                hdrs["Content-Disposition"] = resp_hdrs["cd"]

            cr = resp_hdrs.get("cr", "")
            m_cr = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", cr.strip())
            if status_code == 206 and m_cr:
                got_start, got_end, total = int(m_cr.group(1)), int(m_cr.group(2)), int(m_cr.group(3))
                final_end = total - 1 if req_end is None else min(req_end, total - 1)
                hdrs["Content-Length"] = str(final_end - got_start + 1)
                out_status = 206 if m_req else 200
                if out_status == 206:
                    hdrs["Content-Range"] = f"bytes {got_start}-{final_end}/{total}"

                async def _stream_slices():
                    yield first_raw
                    pos = got_end + 1
                    while pos <= final_end:
                        end_i = min(final_end, pos + slice_bytes - 1)
                        sc, _h, chunk = await br.request_meta(
                            "GET", target, timeout_s=45.0, range_hdr=f"bytes={pos}-{end_i}", attempts=4,
                        )
                        if sc != 206 or not chunk:
                            raise BridgeDisconnectedError(f"Download slice failed (HTTP {sc}) at byte {pos}/{total}.")
                        yield chunk
                        pos += len(chunk)

                return StreamingResponse(_stream_slices(), status_code=out_status, media_type=resp_ct, headers=hdrs)

            hdrs["Content-Length"] = str(len(first_raw))
            return Response(content=first_raw, status_code=status_code, media_type=resp_ct, headers=hdrs)

        slow = any(k in path for k in ("generate", "download", "confirm", "hf", "secrets", "gdrive", "eval", "results", "diagnostics", "prepare/start", "train/start"))
        timeout_s = 120.0 if slow else (15.0 if path == "ping" else 35.0)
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
