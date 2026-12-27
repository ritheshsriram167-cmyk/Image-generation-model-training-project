from fastapi.testclient import TestClient

from src.core import run_dir, temp, write
from src.data.prepare import prepare
from src.server.app import create_app


def test_api(lab, monkeypatch):
    c, ids = lab
    monkeypatch.setattr("src.server.app.Jobs.usage", lambda self: None)
    temp(c).mkdir()
    write(temp(c) / "selection.json", ids)
    client = TestClient(create_app(c, "token"))
    assert client.get("/api/status").status_code == 401
    assert client.get("/?token=token", follow_redirects=False).status_code == 303
    assert client.get("/api/datasets").json()[0]["id"] == ids[0]
    assert client.post("/api/train/start", json=dict(datasets=ids)).status_code == 409
    assert client.post("/api/datasets", json={"id": "/etc"}).status_code == 400
    prepare(c, ids)
    assert client.post("/api/train/start", json=dict(datasets=["owner/other"])).status_code == 409
    (temp(c) / "lab.log").write_bytes(b"first\n")
    write(run_dir(c, ids) / "samples.json", dict(samples=["image"]))
    a = client.get("/api/status").json()
    assert a["prep"]["stage"] == "ready" and a["logs"] == ["first"] and a["samples"] == ["image"]
    b = client.get("/api/status", params=dict(cursor=a["cursor"], seen=a["seen"])).json()
    assert b["samples"] is None and b["logs"] == []
    assert len(client.get("/api/preview").json()) == 5
    assert client.get("/api/preview/3").status_code == 200
