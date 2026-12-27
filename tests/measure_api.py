"""Measure authenticated loopback requests and stop responsiveness without a training job."""
import json
import socket
import statistics
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, write_json
from src.server.api import create_app


def measure(root):
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(root), "backup": "none"}})
    app = create_app(c, "loopback-only")
    ctrl = app.state.controller
    ctrl.state.update(stage="ready",data_run_id="ready")
    ctrl.state.update_prep(stage="ready")
    path = root/"runs/ready"
    write_json(path/"manifest.json", {"train_items":[{"id":f"{i:029d}","shard":f"unit-{i//1000:06d}.safetensors",
        "row":i%1000,"flip_ok":False} for i in range(100000)]})
    write_json(path/"summary.json", {"counts":{"train":100000}})
    ctrl.log_file.write_bytes((b"x"*100+b"\r\n")*100000)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app,access_log=False,ws="none",log_level="error"))
        thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            assert server.started
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",trust_env=False,timeout=8) as client:
                assert client.get("/?token=loopback-only").status_code==303
                for trial in range(3):
                    client.get("/api/status").raise_for_status()
                    samples = []
                    for _ in range(20):
                        start = time.perf_counter()
                        data = client.get("/api/status").raise_for_status().json()
                        assert data["prep"]["counts"]["train"] == 100000
                        samples.append(1000*(time.perf_counter()-start))
                    print(json.dumps(dict(trial=trial,p50_ms=statistics.median(samples),p95_ms=sorted(samples)[18])))
                signal = threading.Event()
                release = threading.Event()
                original = ctrl.monitor.snapshot
                def delay():
                    signal.set()
                    if not release.wait(5):
                        raise TimeoutError("Blocked status prevented stop")
                    return original()
                ctrl._active_kind = "prepare"
                try:
                    with patch.object(ctrl.monitor,"snapshot",delay), ThreadPoolExecutor(1) as pool:
                        future = pool.submit(client.get,"/api/status")
                        try:
                            assert signal.wait(3)
                            start = time.perf_counter()
                            client.post("/api/prepare/stop",json={}).raise_for_status()
                            assert (path/"user_stop").is_file()
                            print(json.dumps(dict(stop_ms=1000*(time.perf_counter()-start))))
                        finally:
                            release.set()
                        future.result(timeout=6).raise_for_status()
                finally:
                    ctrl._active_kind = None
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        measure(Path(tmp))
