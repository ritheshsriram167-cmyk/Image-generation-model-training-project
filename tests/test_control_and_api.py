"""Phase 5-6 tests: state machine, dual backup (HF + Kaggle), every §10 API endpoint, and Chrome UI check."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.config import load_config
from src.control.backup import BackupManager, HFBackup, KaggleBackup, scrub
from src.control.state import StateStore
from src.server.api import create_app


def test_state_machine_and_dual_backup(tmp_path, monkeypatch):
    st = StateStore(tmp_path / "state.json")
    assert st.get()["stage"] == "not_started"
    st.update(stage="processing", datasets=["a"])
    assert st.get()["stage"] == "processing"
    st.invalidate_selection(["b"], "sub-1")
    assert st.get()["stage"] == "not_started" and st.get()["datasets"] == ["b"]

    assert "hf_secret" not in scrub("token hf_secret1234567890 https://x/?token=abc")
    assert "KGAT_abc" not in scrub("Bearer KGAT_abc12345")

    # Local working backup works without network.
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch"), "backup": "working", "output_dir": str(tmp_path / "out")}
    })
    src = tmp_path / "sample.bin"
    src.write_bytes(b"checkpoint-bytes")
    bm = BackupManager(c, "run1", tmp_path / "bk.json")
    bm.queue_file(src, "checkpoints/step-1.pt", kind="model")
    bm.close(wait=True)
    assert (tmp_path / "out" / "backup" / "run1" / "checkpoints" / "step-1.pt").read_bytes() == b"checkpoint-bytes"
    assert bm.restore(tmp_path / "restored") == 1

    # Mocked KaggleBackup handles obfuscated 403 safely.
    class Fake403(Exception):
        response = SimpleNamespace(status_code=403)
    class FakeReq:
        owner_slug = ""
        dataset_slug = ""
    monkeypatch.setitem(sys.modules, "kagglesdk", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types.dataset_api_service", SimpleNamespace(ApiGetDatasetRequest=FakeReq))
    class FakeCtx:
        def __enter__(self):
            def get_ds(_req): raise Fake403("403")
            return SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=SimpleNamespace(get_dataset=get_ds)))
        def __exit__(self, *a): return False
    fake_api = SimpleNamespace(
        build_kaggle_client=lambda: FakeCtx(),
        dataset_list=lambda **kw: [SimpleNamespace(ref="alice/other")],
    )
    kb = KaggleBackup("abc123")
    assert kb._exists(fake_api, "alice/lab-v2-data-abc123") is False


def test_all_api_endpoints_tiny_end_to_end(tmp_path):
    in_root = tmp_path / "inputs" / "photos"
    in_root.mkdir(parents=True)
    for i in range(12):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :, 0] = (i * 21) % 256
        arr[:16, :, 2] = (i * 45) % 256
        Image.fromarray(arr).save(in_root / f"p_{i:02d}.png")

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
        "train": {"total_steps": 10, "checkpoint_every": 10, "eval_every": 10, "score_every": 10, "kid_every": 0},
    })
    with TestClient(create_app(c, "secret-token")) as client:
        assert client.get("/api/status").status_code == 401
        assert "error" in client.get("/api/status").json()
        assert client.get("/?token=secret-token", follow_redirects=False).status_code == 303

        # Scan datasets
        for _ in range(100):
            rows = client.get("/api/datasets").json()
            if rows and rows[0]["state"] == "ready":
                break
            time.sleep(0.02)
        ds_id = rows[0]["id"]
        assert client.post("/api/datasets", json={"id": "/etc"}).status_code == 400
        assert "error" in client.post("/api/datasets", json={"id": "/etc"}).json()

        # Train must be 409 before prepare.
        assert client.post("/api/train/start", json={"datasets": [ds_id]}).status_code == 409

        # Confirm subset & prepare
        plan = client.post("/api/datasets/confirm", json={
            "datasets": [ds_id], "mode": "count", "value": 10, "versions": {ds_id: rows[0]["version"]},
        }).json()
        assert plan["count"] == 10
        assert client.post("/api/prepare/start", json={"datasets": [ds_id], "selection": plan["id"]}).status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if st["stage"] in ("ready", "failed"):
                break
            time.sleep(0.05)
        assert st["stage"] == "ready"
        assert st["prep"]["counts"]["kept"] >= 2

        pairs = client.get("/api/pairs").json()
        assert len(pairs) >= 2
        assert client.get(f"/api/pairs/{pairs[0][0]}").status_code == 200

        # Train & generate
        assert client.post("/api/train/start", json={"datasets": [ds_id]}).status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if st["stage"] in ("finished", "failed"):
                break
            time.sleep(0.05)
        assert st["stage"] == "finished"
        assert st["checkpoint"] is not None
        hist = client.get("/api/history").json()
        assert hist["step"] and hist["loss"]

        gen = client.post("/api/generate", json={"prompt": "red sky", "steps": 2, "cfg": 2.0, "seed": 7})
        assert gen.status_code == 200 and gen.json()["image"].startswith("data:image/png;base64,")
        assert client.post("/api/prepare/stop", json={}).json() == {}
        assert client.post("/api/train/stop", json={}).json() == {}


def test_web_ui_renders_in_headless_chrome(tmp_path):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or (
        "C:/Program Files/Google/Chrome/Application/chrome.exe" if os.name == "nt" else ""
    )
    if not chrome or not Path(chrome).exists():
        pytest.skip("Chrome not installed")
    html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf8")
    check_js = """
    <script>
    setTimeout(()=>{
      const ok = document.getElementById("start").disabled
        && document.body.textContent.includes("SigLIP score")
        && document.getElementById("confirm") !== null
        && document.getElementById("prepare") !== null
        && document.getElementById("backupPanel") !== null;
      if(ok) document.body.dataset.uiOk = "yes";
    }, 150);
    </script>
    """
    page = tmp_path / "index.html"
    page.write_text(html.replace("</body>", check_js + "</body>"), encoding="utf8")
    res = subprocess.run(
        [chrome, "--headless", "--disable-gpu", "--no-first-run", "--virtual-time-budget=1000",
         "--user-data-dir=" + str(tmp_path / "prof"), "--dump-dom", page.as_uri()],
        capture_output=True, timeout=30,
    )
    assert b'data-ui-ok="yes"' in res.stdout
