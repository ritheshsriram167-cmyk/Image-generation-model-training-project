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
