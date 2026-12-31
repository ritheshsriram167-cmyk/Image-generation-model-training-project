"""Tests for zero-Cloudflare local <-> Kaggle Jupyter Server bridge and compliance defaults."""
from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from src.control.kaggle_guard import KaggleGuard
from src.server.bridge import KaggleJupyterBridge, create_bridge_app, parse_jupyter_url


def test_parse_jupyter_url_validation_and_redaction():
    http_b, ws_b, tok, label = parse_jupyter_url(
        "https://kkb-production.jupyter-proxy.kaggle.net/k/123456/secret_jwt_abc/proxy/?token=tok999"
    )
    assert http_b == "https://kkb-production.jupyter-proxy.kaggle.net/k/123456/secret_jwt_abc/proxy"
    assert ws_b == "wss://kkb-production.jupyter-proxy.kaggle.net/k/123456/secret_jwt_abc/proxy"
    assert tok == "tok999"
    assert "secret_jwt_abc" not in label
    assert "tok999" not in label

    with pytest.raises(ValueError):
        parse_jupyter_url("https://evil.example.com/k/1/2/proxy")
    with pytest.raises(ValueError):
        parse_jupyter_url("http://kkb-production.jupyter-proxy.kaggle.net/k/1/2/proxy")
    with pytest.raises(ValueError):
        parse_jupyter_url("")


def test_kaggle_guard_auto_resume_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("LAB_AUTO_RESUME_ON_SHUTDOWN", raising=False)
    monkeypatch.setenv("KAGGLE_KERNEL_SLUG", "alice/my-lab")
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_dummy_key")
    guard = KaggleGuard(tmp_path, use_kaggle_secrets=False)
    assert guard.public_status()["auto_resume_enabled"] is False
    res = guard.trigger_official_kernel_resume(resume_count=0)
    assert res["triggered"] is False
    assert "disabled" in res["reason"].lower()


def test_bridge_connects_forwards_chunks_and_auto_reconnects(tmp_path, monkeypatch):
    # 1. Start a tiny upstream "Kaggle lab backend" on a free localhost port.
    up_app = FastAPI()
    big_blob = os.urandom(1_200_000)

    @up_app.get("/api/ping")
    async def up_ping():
        return {"ok": True, "server": "mock-kaggle-lab"}

    @up_app.post("/api/echo")
    async def up_echo(body: dict):
        return {"echo": body}

    @up_app.get("/api/big")
    async def up_big():
        from fastapi.responses import Response
        return Response(content=big_blob, media_type="application/octet-stream", headers={"Content-Disposition": 'attachment; filename="big.bin"'})

    up_cfg = uvicorn.Config(up_app, host="127.0.0.1", port=0, log_level="error")
    up_srv = uvicorn.Server(up_cfg)
    up_t = threading.Thread(target=up_srv.run, daemon=True)
    up_t.start()
    for _ in range(100):
        if up_srv.started:
            break
        time.sleep(0.05)
    up_port = up_srv.servers[0].sockets[0].getsockname()[1]

    bridge_file = tmp_path / "lab_bridge.json"
    bridge_file.write_text(json.dumps({"port": up_port, "token": "test-lab-tok", "ts": time.time()}), encoding="utf-8")
    monkeypatch.setenv("LAB_BRIDGE_FILE", str(bridge_file))

    # 2. Start a mock official Jupyter Server (REST + WebSocket kernel channels) that executes the real bootstrap code.
    j_app = FastAPI()
    j_ns: dict = {}
    ws_hits = [0]
    active_ws: list[WebSocket] = []

    @j_app.post("/api/kernels")
    async def create_kernel():
        return {"id": "kern-test-123456"}

    @j_app.get("/api/kernels/{kid}")
    async def get_kernel(kid: str):
        return {"id": kid, "execution_state": "idle"}

    @j_app.delete("/api/kernels/{kid}")
    async def del_kernel(kid: str):
        return {"deleted": kid}

    @j_app.websocket("/api/kernels/{kid}/channels")
    async def channels(ws: WebSocket, kid: str):
        await ws.accept()
        ws_hits[0] += 1
        active_ws.append(ws)
        loop = asyncio.get_running_loop()
        orig_stdout = sys.stdout

        class _PipeOut(io.TextIOBase):
            def write(self, s):
                asyncio.run_coroutine_threadsafe(
                    ws.send_text(json.dumps({"msg_type": "stream", "content": {"name": "stdout", "text": s}})),
                    loop,
                )
                return len(s)

        sys.stdout = _PipeOut()
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                if msg.get("header", {}).get("msg_type") == "execute_request":
                    code = msg["content"]["code"]
                    exec(code, j_ns)
        except Exception:
            pass
        finally:
            sys.stdout = orig_stdout
            if ws in active_ws:
                active_ws.remove(ws)

    j_cfg = uvicorn.Config(j_app, host="127.0.0.1", port=0, log_level="error")
    j_srv = uvicorn.Server(j_cfg)
    j_t = threading.Thread(target=j_srv.run, daemon=True)
    j_t.start()
    for _ in range(100):
        if j_srv.started:
            break
        time.sleep(0.05)
    j_port = j_srv.servers[0].sockets[0].getsockname()[1]

    try:
        br = KaggleJupyterBridge()
        app = create_bridge_app(br)
        with TestClient(app) as client:
            # Unconfigured root redirects to /bridge setup page.
            r0 = client.get("/", follow_redirects=False)
            assert r0.status_code == 303 and r0.headers["location"] == "/bridge"

            # Connect to mock Jupyter Server.
            rc = client.post("/api/bridge/connect", json={"url": f"http://127.0.0.1:{j_port}/?token=abc"})
            assert rc.status_code == 200
            st = rc.json()
            assert st["connected"] is True and st["remote_ready"] is True

            # GET /api/ping forwarded end-to-end.
            rp = client.get("/api/ping")
            assert rp.status_code == 200 and rp.json()["server"] == "mock-kaggle-lab"

            # POST JSON forwarded end-to-end.
            recho = client.post("/api/echo", json={"hello": "kaggle"})
            assert recho.status_code == 200 and recho.json()["echo"] == {"hello": "kaggle"}

            # Large >1 MiB binary chunked transfer forwarded losslessly.
            rbig = client.get("/api/big")
            assert rbig.status_code == 200 and rbig.content == big_blob

            # Force WebSocket drop -> verify automatic reconnect restores link cleanly!
            prev_hits = ws_hits[0]
            r_rec = client.post("/api/bridge/reconnect")
            assert r_rec.status_code == 200
            reconnected = False
            for _ in range(40):
                st2 = client.get("/api/bridge/status").json()
                if st2["connected"] and ws_hits[0] > prev_hits and st2["reconnect_count"] >= 1:
                    reconnected = True
                    break
                time.sleep(0.15)
            assert reconnected, f"Bridge did not auto-reconnect: {client.get('/api/bridge/status').json()}"
            assert client.get("/api/ping").status_code == 200
    finally:
        j_srv.should_exit = True
        up_srv.should_exit = True
        j_t.join(timeout=3)
        up_t.join(timeout=3)


def test_parse_jupyter_url_strips_ui_subpaths():
    for suffix in ("/lab", "/lab/tree/work.ipynb", "/tree", "/notebooks/demo.ipynb"):
        http_b, ws_b, tok, _ = parse_jupyter_url(
            f"https://kkb-production.jupyter-proxy.kaggle.net/k/12/jwt/proxy{suffix}?token=abc"
        )
        assert http_b == "https://kkb-production.jupyter-proxy.kaggle.net/k/12/jwt/proxy"
        assert ws_b == "wss://kkb-production.jupyter-proxy.kaggle.net/k/12/jwt/proxy"
        assert tok == "abc"


def test_bridge_disconnect_redirect_auth_error_stderr_and_reboot(tmp_path, monkeypatch):
    # 1. Start mock upstream server A, later restart on a new port B (new lab_bridge.json token/port).
    def _start_upstream(label: str):
        up = FastAPI()

        @up.get("/api/ping")
        async def _ping():
            return {"ok": True, "label": label}

        cfg = uvicorn.Config(up, host="127.0.0.1", port=0, log_level="error")
        srv = uvicorn.Server(cfg)
        th = threading.Thread(target=srv.run, daemon=True)
        th.start()
        for _ in range(100):
            if srv.started:
                break
            time.sleep(0.05)
        return srv, th, srv.servers[0].sockets[0].getsockname()[1]

    up1, up1_t, up1_port = _start_upstream("server-A")
    bridge_file = tmp_path / "lab_bridge.json"
    monkeypatch.setenv("LAB_BRIDGE_FILE", str(bridge_file))

    j_app = FastAPI()
    j_ns: dict = {}
    auth_fail = [False]
    wipe_once = [True]

    @j_app.post("/api/kernels")
    async def create_kernel():
        if auth_fail[0]:
            from fastapi.responses import JSONResponse
            return JSONResponse({"message": "Forbidden"}, status_code=403)
        return {"id": "kern-diag-1"}

    @j_app.get("/api/kernels/{kid}")
    async def get_kernel(kid: str):
        if auth_fail[0]:
            from fastapi.responses import JSONResponse
            return JSONResponse({"message": "Forbidden"}, status_code=403)
        return {"id": kid, "execution_state": "idle"}

    @j_app.delete("/api/kernels/{kid}")
    async def del_kernel(kid: str):
        return {"deleted": kid}

    @j_app.websocket("/api/kernels/{kid}/channels")
    async def channels(ws: WebSocket, kid: str):
        await ws.accept()
        loop = asyncio.get_running_loop()
        orig_stdout = sys.stdout

        class _PipeOut(io.TextIOBase):
            def write(self, s):
                asyncio.run_coroutine_threadsafe(
                    ws.send_text(json.dumps({"msg_type": "stream", "content": {"name": "stdout", "text": s}})),
                    loop,
                )
                return len(s)

        sys.stdout = _PipeOut()
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                if msg.get("header", {}).get("msg_type") == "execute_request":
                    code = msg["content"]["code"]
                    parent_id = msg["header"]["msg_id"]
                    # Emit noise on stderr to ensure it never corrupts stdout framing.
                    await ws.send_text(json.dumps({"msg_type": "stream", "content": {"name": "stderr", "text": "WARNING: noisy stderr line\n"}}))
                    if wipe_once[0] and "__lab_dispatch(" in code:
                        wipe_once[0] = False
                        j_ns.clear()  # Simulate kernel restart wiping globals!
                    try:
                        exec(code, j_ns)
                    except Exception as exc:
                        await ws.send_text(json.dumps({
                            "msg_type": "error",
                            "parent_header": {"msg_id": parent_id},
                            "content": {"ename": type(exc).__name__, "evalue": str(exc)},
                        }))
        except Exception:
            pass
        finally:
            sys.stdout = orig_stdout

    j_cfg = uvicorn.Config(j_app, host="127.0.0.1", port=0, log_level="error")
    j_srv = uvicorn.Server(j_cfg)
    j_t = threading.Thread(target=j_srv.run, daemon=True)
    j_t.start()
    for _ in range(100):
        if j_srv.started:
            break
        time.sleep(0.05)
    j_port = j_srv.servers[0].sockets[0].getsockname()[1]

    up2 = up2_t = None
    try:
        br = KaggleJupyterBridge()
        app = create_bridge_app(br)
        with TestClient(app) as client:
            # Connect BEFORE lab_bridge.json exists -> connected=True, remote_ready=False.
            rc = client.post("/api/bridge/connect", json={"url": f"http://127.0.0.1:{j_port}/lab?token=abc"})
            assert rc.status_code == 200
            assert rc.json()["connected"] is True and rc.json()["remote_ready"] is False

            # Write lab_bridge.json pointing to server-A -> auto re-bootstrap on NameError & retry GET succeeds!
            bridge_file.write_text(json.dumps({"port": up1_port, "token": "tok-a", "ts": time.time()}), encoding="utf-8")
            rp = client.get("/api/ping")
            assert rp.status_code == 200 and rp.json()["label"] == "server-A"
            assert client.get("/api/bridge/status").json()["remote_ready"] is True

            # Restart upstream on server-B with a new port -> bridge reloads lab_bridge.json automatically!
            up1.should_exit = True
            up1_t.join(timeout=3)
            up2, up2_t, up2_port = _start_upstream("server-B")
            bridge_file.write_text(json.dumps({"port": up2_port, "token": "tok-b", "ts": time.time() + 10}), encoding="utf-8")
            rp2 = client.get("/api/ping")
            assert rp2.status_code == 200 and rp2.json()["label"] == "server-B"

            # Disconnect -> GET / must redirect to /bridge (never leave user trapped on a dead dashboard!).
            rd = client.post("/api/bridge/disconnect")
            assert rd.status_code == 200 and rd.json()["state"] == "disconnected"
            r_home = client.get("/", follow_redirects=False)
            assert r_home.status_code == 303 and r_home.headers["location"] == "/bridge"
            assert client.get("/api/ping").status_code == 503

            # Explicit Reconnect recovers cleanly!
            rr = client.post("/api/bridge/reconnect")
            assert rr.status_code == 200 and rr.json()["connected"] is True
            assert client.get("/api/ping").status_code == 200

            # Auth 403 -> state immediately becomes auth_error (no infinite reconnect loop!).
            auth_fail[0] = True
            client.post("/api/bridge/disconnect")
            ra = client.post("/api/bridge/connect", json={"url": f"http://127.0.0.1:{j_port}/?token=expired"})
            assert ra.status_code == 200 and ra.json()["state"] == "auth_error"
            assert client.get("/", follow_redirects=False).status_code == 303

            # Direct unit check of incomplete LAB_CHUNK detection.
            br._gen += 1
            gen = br._gen
            loop = asyncio.new_event_loop()
            try:
                f = loop.create_future()
                br._pending["r1"] = f
                br._handle_stream_line("LAB_CHUNK:r1:0/2:AAAA", gen)
                br._handle_stream_line('LAB_RPC:r1:{"s":200,"ct":"application/octet-stream","cd":"","chunks":2}', gen)
                assert f.done()
                with pytest.raises(Exception, match="Incomplete chunked transfer"):
                    f.result()
            finally:
                loop.close()
    finally:
        j_srv.should_exit = True
        up1.should_exit = True
        if up2 is not None:
            up2.should_exit = True
        j_t.join(timeout=3)
        up1_t.join(timeout=3)
        if up2_t is not None:
            up2_t.join(timeout=3)
