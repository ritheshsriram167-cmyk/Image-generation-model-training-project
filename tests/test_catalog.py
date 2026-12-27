import sqlite3
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import run
from src.core import read, temp, workspace
from src.data.catalog import chosen, make_plan, scan
from src.server.app import create_app


def test_seeded_global_subset(lab):
    c, ids = lab
    root = Path(ids[0]).parent
    second = root / "other.zip"
    with zipfile.ZipFile(second, "w", compression=zipfile.ZIP_DEFLATED) as f:
        for i in range(91):
            f.writestr(f"folder/{i}.png", b"a"*(i+1))
        f.writestr("not-images.txt", b"ignore")
    rows = [scan(c, name) for name in [*ids, str(second)]]
    assert rows[1]["images"] == 91 and rows[1]["bytes"] == sum(range(92))
    assert rows[0]["images"] == 9
    for pct in (10, 20, 90, 100):
        plan = make_plan(c, rows, "percent", pct)
        got = list(chosen(c, plan))
        assert len(got) == len(set(got)) == pct
        assert plan["bytes"] == sum(r[3] for r in got)
        assert list(chosen(c, make_plan(c, rows[::-1], "count", pct))) == got
    assert len({r[0] for r in chosen(c, make_plan(c, rows, "count", 50))}) == 2
    with pytest.raises(ValueError):
        make_plan(c, rows, "count", 101)
    with pytest.raises(ValueError):
        make_plan(c, [rows[0], scan(c, str(root))], "all", 100)
    (Path(ids[0]) / "added.png").write_bytes(b"test")
    assert scan(c, ids[0])["version"] != rows[0]["version"]


def test_web_selection_roundtrip(lab, monkeypatch):
    c, ids = lab
    temp(c).mkdir()
    c["server"]["inputs"] = ids
    launched = []
    monkeypatch.setattr("src.server.app.Jobs.usage", lambda self: None)
    def fake_process(command, **kwargs):
        launched.append(command)
        return SimpleNamespace(poll=lambda: 0, returncode=0, wait=lambda: 0)
    monkeypatch.setattr("src.server.jobs.subprocess.Popen", fake_process)

    with TestClient(create_app(c, "secret")) as client:
        assert client.get("/?token=secret").status_code == 200
        assert client.get("/api/status").json()["presets"] == ids
        for _ in range(100):
            row = client.get("/api/datasets").json()[0]
            if row["state"] == "ready":
                break
            time.sleep(.01)
        args = dict(datasets=ids, mode="count", value=7, versions={ids[0]: row["version"]})
        post = lambda p, b: client.post("/api/"+p, json=b)
        assert post("prepare/start", dict(datasets=ids)).status_code == 409
        assert post("datasets/confirm", dict(args, value=999)).status_code == 400
        assert post("datasets/confirm", dict(args, versions={})).status_code == 409
        plan = post("datasets/confirm", args).json()
        assert plan["count"] == 7 and not launched
        body = dict(datasets=ids, selection=plan["id"])
        assert post("train/start", body).status_code == 409
        assert post("prepare/start", body).status_code == 200
        assert len(launched) == 1
        run.worker(c, "prepare")
        folder = workspace(c, ids)
        assert read(folder / "manifest.json")["loaded"] == 7
        db = sqlite3.connect(folder / "index.sqlite")
        assert db.execute("SELECT path,member FROM items ORDER BY id").fetchall() == [
            (path, idx) for _, path, idx, _ in chosen(c, plan)]
        db.close()
        assert client.get("/api/status").json()["prep"]["stage"] == "ready"
        assert post("train/start", body).status_code == 200
        assert "torch.distributed.run" in launched[-1]
        assert read(temp(c) / "worker-selection.json")["subset"] == plan
        new = post("datasets/confirm", dict(args, value=8)).json()
        assert new["id"] != plan["id"]
        assert client.get("/api/status").json()["prep"]["stage"] == "not_started"
        assert post("train/start", body).status_code == 409
        assert post("prepare/start", body).status_code == 409


def test_launcher_poll_is_lightweight_and_defers_scan(lab, monkeypatch):
    c, ids = lab
    c["server"]["inputs"] = ids
    temp(c).mkdir()
    def unexpected(*args, **kwargs):
        raise AssertionError("Reading unrelated mounts, sample images, logs or GPU data")
    monkeypatch.setattr("src.server.app.discover", unexpected)
    monkeypatch.setattr("src.server.app.Jobs.logs", unexpected)
    monkeypatch.setattr("src.server.app.Jobs.usage", unexpected)
    with TestClient(create_app(c, "secret")) as client:
        assert client.get("/api/status?compact=true").status_code == 401
        assert client.get("/?token=secret").status_code == 200
        response = client.get("/api/status?compact=true").json()
        assert response["job"] is None and not response["busy"]
        assert not {"samples","history","logs","gpu"}.intersection(response)
        assert not (temp(c)/"catalog").exists()
        assert [r["id"] for r in client.get("/api/datasets").json()] == ids
        for _ in range(100):
            row = client.get("/api/datasets").json()[0]
            if row["state"] == "ready":
                break
            time.sleep(.01)
        assert row["images"] == 9 and row["state"] == "ready"
