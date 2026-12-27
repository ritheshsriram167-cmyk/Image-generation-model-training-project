import io
import zipfile
from pathlib import Path

import pytest
import torch
from PIL import Image

import src.data.prepare as prep
from src.core import config, read, workspace
from src.data.encoding import caption_ok, flippable
from src.data.sources import discover, source


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "gpu_count", lambda c: 0)
    c = config("smoke")
    root = tmp_path / "input"
    root.mkdir()
    c["paths"] = dict(input=str(root), temp=str(tmp_path / "tmp"), output=str(tmp_path / "out"))
    c["data"].update(size=32, shard=2, reserve_gib=0)
    c["network"].update(latent=4, width=32, depth=2, heads=4)
    folder = root / "photos"
    folder.mkdir()
    for n, color in enumerate(["red", "red", "green", "yellow", "purple", "cyan"]):
        Image.new("RGB", (32, 40), color).save(folder / f"{n}.png")
    (folder / "broken.jpg").write_bytes(b"bad")
    Image.new("L", (12, 12)).save(folder / "tiny.png")
    buf = io.BytesIO()
    Image.new("L", (32, 32)).save(buf, format="PNG")
    with zipfile.ZipFile(folder / "archive.zip", "w") as z:
        z.writestr("../outside.png", buf.getvalue())

    class Captions:
        calls = 0

        def __init__(self, c):
            type(self).calls += 1

        def __call__(self, files):
            return ["a test image" if x.stem != "1" else "" for x in files]

    class Latents:
        calls = 0

        def __init__(self, c):
            pass

        def __call__(self, files, texts):
            type(self).calls += 1
            n = len(files)
            return dict(latent=torch.randn(n, 4, 4, 4).half(), ids=torch.ones(n, 77).int(),
                        short=torch.zeros(n, 77).int(), flip=torch.ones(n).bool())
    monkeypatch.setattr(prep, "Captioner", Captions)
    monkeypatch.setattr(prep, "Encoder", Latents)
    return c, [str(folder)]


def test_pipeline(lab):
    c, ids = lab
    assert discover(Path(c["paths"]["input"])) == ids
    with pytest.raises(ValueError):
        source(".", Path(c["paths"]["input"]))
    assert prep.status(c, ids)["stage"] == "not_started"
    prep.prepare(c, ids)
    folder = workspace(c, ids)
    m = read(folder / "manifest.json")
    assert m["kept"] == m["captioned"] == m["encoded"] == 5
    assert m["reasons"] == dict(tiny=1, corrupt=1, duplicate=1, bad_caption=1)
    assert prep.status(c, ids)["stage"] == "ready"
    assert not (Path(ids[0]).parent / "outside.png").exists()
    next(folder.glob("*.safetensors")).unlink()
    assert prep.status(c, ids)["stage"] == "failed"
    prep.prepare(c, ids)
    assert prep.Encoder.calls == 4 and prep.Captioner.calls == 1
    assert not Path(c["paths"]["output"]).exists()


def test_caption_rules():
    assert not caption_ok("the cat sits " * 8)
    assert not flippable("a sign with letters")
    assert flippable("sunny park")


def test_interrupt(lab, monkeypatch):
    c, ids = lab
    c["data"]["caption_batch"] = 2
    calls = []
    original = prep.Captioner.__call__

    def crash_once(self, files):
        calls.append(files)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return original(self, files)

    monkeypatch.setattr(prep.Captioner, "__call__", crash_once)
    with pytest.raises(RuntimeError, match="interrupted"):
        prep.prepare(c, ids)
    assert prep.status(c, ids)["stage"] == "failed"
    prep.prepare(c, ids)
    assert prep.status(c, ids)["stage"] == "ready"
    assert calls[1] == calls[2] and calls[0] not in calls[1:]
