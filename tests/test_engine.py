from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

import src.train.engine as engine
from src.core import read, run_dir, workspace
from src.data.prepare import prepare
from src.model.flow import integrate
from src.train.evaluate import Evaluation, kid, png
from src.train.storage import checkpoints, load_export


class TinyText:
    def __init__(self, c, device):
        self.device, self.empty = device, torch.zeros(77).int()

    def __call__(self, ids):
        return ids[:, :4, None].float().expand(-1, -1, 512), torch.ones(len(ids), 4)

    def ids(self, texts):
        return torch.ones(len(texts), 77)


class TinyDecoder(torch.nn.Module):
    config = SimpleNamespace(scaling_factor=1.0)

    def decode(self, z):
        return SimpleNamespace(sample=z[:, :3])


class TinyEval:
    def __init__(self, c, text):
        self.text = text
        self.evaluation = Evaluation(c, text)
        self.evaluation.vae = TinyDecoder()

    def report(self, net, data, run, step):
        z, h, m = data.get([0, 1], self.text)
        out = integrate(net, z[:1], h, m, 2, 1)
        assert torch.isfinite(out).all()
        image = self.evaluation.generate(net, ["image"], 42, 2, 1)[0]
        assert png(image).startswith("data:image/png")
        return {}

    def serve(self, *args):
        pass


def test_restart(lab, monkeypatch):
    torch.set_num_threads(2)
    c, ids = lab
    c["train"].update(gpus=1, batch=2, steps=50, save_every=10)
    monkeypatch.setattr(engine, "Text", TinyText)
    monkeypatch.setattr(engine, "Evaluation", TinyEval)
    for i in range(191):
        color = (30 * (i % 8), 30 * (i // 8 % 8), 30 * (i // 64))
        Image.new("RGB", (32, 32), color).save(Path(ids[0]) / f"extra-{i:03}.png")
    c["data"]["shard"] = 32
    prepare(c, ids)
    assert read(workspace(c, ids) / "manifest.json")["loaded"] == 200
    run = run_dir(c, ids)
    run.mkdir(parents=True, exist_ok=True)
    (run / "stop").touch()
    engine.train(c, ids, torch.device("cpu"), 0)
    assert read(run / "stats.json")["step"] == 1
    (run / "stop").unlink()
    engine.train(c, ids, torch.device("cpu"), 0)
    assert read(run / "stats.json")["step"] == 50
    assert len(checkpoints(run)) == 3
    output = list(Path(c["paths"]["output"]).iterdir())
    assert len(output) == 1
    net = load_export(c, output[0])
    state = torch.load(checkpoints(run)[0], weights_only=True)
    assert all(torch.equal(v, state["ema"][k]) for k, v in net.state_dict().items())
    assert kid(torch.ones(3, 10), torch.ones(3, 10)) == 0
    c["train"].update(init_weights=str(output[0]), steps=1)
    engine.train(c, ids, torch.device("cpu"), 0)
    assert read(run_dir(c, ids) / "stats.json")["step"] == 1


def worker(rank, c, ids, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        engine.Text, engine.Evaluation = TinyText, TinyEval
        engine.train(c, ids, torch.device("cpu"), rank)
    finally:
        dist.destroy_process_group()


def test_two_process(lab, tmp_path):
    c, ids = lab
    c["train"].update(steps=3, accumulate=2, batch=1, optimizer_cpu=True)
    prepare(c, ids)
    mp.spawn(worker, args=(c, ids, (tmp_path / "rendezvous").as_uri()), nprocs=2)
    assert read(run_dir(c, ids) / "stats.json")["step"] == 3
