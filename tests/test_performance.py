"""Performance path contracts. No real GPU, weights, remote services or input data."""
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src import core
from src.data import prepare as prep
from src.data.encoding import Captioner, Encoder
from src.server.app import create_app
from src.train.batches import Batches
from src.train.engine import EMAUpdate


def test_container_cpu_budget(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    monkeypatch.setattr(Path, "read_text", lambda self: "400000 100000")
    assert core.cpu_count() == 4
    monkeypatch.setattr(Path, "read_text", lambda self: "max 100000")
    assert core.cpu_count() == 8


def test_ordered_cleaning(lab, monkeypatch, tmp_path):
    c, ids = lab
    monkeypatch.setattr(prep, "cpu_count", lambda: 4)
    original = prep.clean
    complete = threading.Event()

    def skew(file, member, settings):
        if file.endswith("0.png"):
            assert complete.wait(5)
        result = original(file, member, settings)
        if file.endswith("1.png"):
            complete.set()
        return result

    monkeypatch.setattr(prep, "clean", skew)
    db = sqlite3.connect(":memory:")
    p = prep.Progress(tmp_path, ids)
    core.temp(c).mkdir()
    n = prep.index(db, c, p)
    prep.cleaning(db, c, p, n)
    assert p.state["stages"]["cleaning"]["workers"] == 4
    assert db.execute("SELECT id FROM items WHERE reason='duplicate'").fetchall() == [(2,)]
    monkeypatch.setattr(prep, "clean", lambda *_: pytest.fail("Reprocessed committed image"))
    prep.cleaning(db, c, p, n)
    db.close()


@pytest.mark.parametrize("stride", [2, 256])
def test_dual_device_order_and_resume(lab, monkeypatch, stride):
    c, ids = lab
    c["data"].update(shard=stride, caption_batch=2)
    current = threading.local()
    seen = {"caption": set(), "vae": set()}
    barriers = {k: threading.Barrier(2, timeout=5) for k in seen}

    @contextmanager
    def device(i):
        current.i = i
        yield
        del current.i

    class Replica:
        def __init__(self, c):
            self.i = current.i
            self.first = True

        def check(self, kind):
            assert current.i == self.i
            if self.first:
                self.first = False
                seen[kind].add(self.i)
                barriers[kind].wait()

    class Captions(Replica):
        def __call__(self, paths):
            self.check("caption")
            return [f"test image number {p.stem}" for p in paths]

    class Encoder(Replica):
        def __call__(self, paths, captions):
            self.check("vae")
            ids = [int(p.stem) for p in paths]
            assert captions == [f"test image number {i}" for i in ids]
            tokens = torch.tensor(ids, dtype=torch.int32)[:, None].repeat(1, 77)
            return dict(latent=torch.zeros(len(ids), 4, 4, 4).half(), ids=tokens,
                        short=tokens.clone(), flip=torch.zeros(len(ids)).bool())

    monkeypatch.setattr(prep, "gpu_count", lambda c: 2)
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(prep, "Captioner", Captions)
    monkeypatch.setattr(prep, "Encoder", Encoder)
    prep.prepare(c, ids)
    folder = core.workspace(c, ids)
    m = core.read(folder / "manifest.json")
    assert seen == {"caption": {0, 1}, "vae": {0, 1}}
    assert list(m["shards"]) == sorted(m["shards"])
    got = [i for f in m["shards"] for i in prep.load_file(folder / f)["ids"][:, 0].tolist()]
    assert got == [i for i, _ in core.read(folder / "pairs.json")] == [1, 3, 4, 5, 6, 7]
    pairs = core.read(folder / "pairs.json")
    picks = [5, 0, 4, 0, 1]
    assert Batches(c, folder).pairs(picks) == [pairs[i] for i in picks]
    db = sqlite3.connect(folder / "index.sqlite")
    rows = db.execute("SELECT id,caption,hash FROM items WHERE reason IS NULL ORDER BY id").fetchall()
    assert m["fingerprint"] == core.digest(rows)
    db.close()
    monkeypatch.setattr(prep, "Encoder", lambda _: pytest.fail("Cache miss"))
    monkeypatch.setattr(prep, "Captioner", lambda _: pytest.fail("Unexpected caption"))
    prep.prepare(c, ids)


def test_prefetch_matches_direct_after_restart(lab):
    c, ids = lab
    prep.prepare(c, ids)
    data = Batches(c, core.workspace(c, ids))

    class Text:
        device = torch.device("cpu")
        empty = torch.zeros(77, dtype=torch.int32)
        def __call__(self, tokens):
            return (tokens,)

    text = Text()
    for depth in (0, 2):
        data.depth = depth
        with data.prefetch(1, text) as take:
            for i in range(41, 55):
                expected = data.get(data.indices(i, 1), text, data.seed + i*2 + 1)
                assert all(torch.equal(a, b) for a, b in zip(take(i), expected, strict=True))


def test_caption_retry_oom_preserves_alignment():
    model = Captioner.__new__(Captioner)
    model.retry, model.batch, model.recovered = True, 4, 0
    def generate(files, task):
        if task == "<DETAILED_CAPTION>":
            return ["", "orange kitten sleeping", "", ""]
        if len(files) > 1:
            raise torch.cuda.OutOfMemoryError()
        return [f"recovered test {files[0]}"]
    model.generate = generate
    assert model(list(range(4))) == ["recovered test 0", "orange kitten sleeping",
                                    "recovered test 2", "recovered test 3"]
    assert model.recovered == 3 and model.batch == 1


def test_vae_prefetch_and_backoff(tmp_path, monkeypatch):
    paths = [tmp_path / f"{i}.png" for i in range(11)]
    for i, path in enumerate(paths):
        Image.new("RGB", (16, 16), (i, 0, 0)).save(path)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    model = Encoder.__new__(Encoder)
    model.tok = lambda texts, **kw: SimpleNamespace(input_ids=torch.zeros(len(texts), 77))
    model.d, model.batch = {"tokens": 77}, 4
    def encode(images):
        if len(images) > 2:
            raise torch.cuda.OutOfMemoryError()
        return images[:, 0, 0, 0]
    model.encode = encode
    out = model(paths, ["green sunny hill"] * len(paths))
    assert out["latent"].tolist() == list(range(11))
    assert model.batch == 2


def test_chart_poll_version(lab, monkeypatch):
    c, _ = lab
    run = core.run_dir(c, [])
    f = run / "history.json"
    core.write(f, [{"step": 1, "loss": 7.0}])
    monkeypatch.setattr("src.server.app.Jobs.usage", lambda self: None)
    with TestClient(create_app(c, "secret")) as client:
        client.get("/?token=secret")
        first = client.get("/api/status").json()
        assert first["history"][0]["loss"] == 7.0
        url = "/api/status?charts=" + first["charts"]
        assert client.get(url).json()["history"] is None
        core.write(f, [{"step": 2, "loss": 5.0}])
        assert client.get(url).json()["history"][0]["loss"] == 5.0


def test_async_ema_snapshot(monkeypatch):
    net = torch.nn.Linear(3, 3)
    ema = torch.nn.Linear(3, 3).requires_grad_(False)
    update = EMAUpdate(net, ema, None)
    update.stage = [torch.empty_like(p) for p in net.parameters()]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: type("Dummy", (), {"synchronize": lambda self: None})())
    with ThreadPoolExecutor(1) as pool:
        update(0., pool)
        update(0.5, pool)
        update.finish()
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), ema.parameters()))
