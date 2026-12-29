"""Phase 4 tests: LR schedule, checkpointing/mismatch guard, stop & resume, two-process Gloo DDP."""
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from src.config import load_config, read_json
from src.data.coordinator import coordinate
from src.data.verify import verify_run
from src.data.worker import run_worker
from src.model.dit import DiT
from src.train.checkpoint import list_checkpoints, load_checkpoint, snapshot_checkpoint, write_checkpoint
from src.train.train import lr_at_step, train_loop


def _prep_tiny_dataset(tmp_path, count=20):
    in_root = tmp_path / "inputs" / "ds"
    in_root.mkdir(parents=True)
    for i in range(count):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :, 0] = (i * 19) % 256
        arr[:16, :, 1] = (i * 53) % 256
        arr[:, :16, 2] = (i * 97) % 256
        Image.fromarray(arr).save(in_root / f"{i:03d}.png")
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    data_dir = tmp_path / "scratch" / "data_run"
    coordinate(c, [str(in_root)], data_dir)
    run_worker(c, data_dir)
    manifest = verify_run(c, data_dir)
    return c, data_dir, manifest


def test_lr_schedule_warmup_hold_cosine():
    t = {"total_steps": 1000, "warmup_steps": 100, "lr": 1e-4, "final_lr": 1e-5}
    assert lr_at_step(t, 50) == pytest.approx(5e-5)
    assert lr_at_step(t, 100) == pytest.approx(1e-4)
    assert lr_at_step(t, 500) == pytest.approx(1e-4)
    assert lr_at_step(t, 800) == pytest.approx(1e-4)
    assert lr_at_step(t, 1000) == pytest.approx(1e-5)


def test_checkpoint_manifest_guard_and_stop_resume(tmp_path):
    c, data_dir, manifest = _prep_tiny_dataset(tmp_path, 20)
    train_dir = tmp_path / "scratch" / "train_run"
    c["train"].update(total_steps=20, checkpoint_every=10, eval_every=10, score_every=20, kid_every=20, log_every=5)

    (train_dir / "stop").parent.mkdir(parents=True, exist_ok=True)
    def _stop_at_10(step, _net, _opt, _loss):
        if step == 9:
            (train_dir / "stop").touch()
    res1 = train_loop(c, data_dir, train_dir, rank=0, world=1, device=torch.device("cpu"), _step_hook=_stop_at_10)
    assert res1["status"] == "stopped" and res1["step"] == 10
    assert len(list_checkpoints(train_dir)) == 1

    # Refuse resume on mismatched manifest unless force=True.
    m = c["model"]
    net = DiT(m["width"], m["depth"], m["heads"], m["patch"], m["text_dim"], m["latent"])
    with pytest.raises(ValueError, match="manifest changed"):
        load_checkpoint(c, train_dir, net, net, None, None, "wrong-hash")

    (train_dir / "stop").unlink()
    res2 = train_loop(c, data_dir, train_dir, rank=0, world=1, device=torch.device("cpu"))
    assert res2["status"] == "finished" and res2["step"] == 20
    assert (train_dir / "eval" / "samples.json").is_file()
    hist = read_json(train_dir / "eval" / "history.json")
    assert hist["step"][-1] == 20 and len(hist["loss"]) == len(hist["step"])


def _ddp_worker(rank, c, data_dir, train_dir, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        train_loop(c, data_dir, train_dir, rank=rank, world=2, device=torch.device("cpu"))
    finally:
        dist.destroy_process_group()


def test_two_process_gloo_training(tmp_path):
    c, data_dir, _ = _prep_tiny_dataset(tmp_path, 20)
    train_dir = tmp_path / "scratch" / "ddp_run"
    c["train"].update(total_steps=10, checkpoint_every=10, eval_every=10, score_every=10, kid_every=0, log_every=5)
    mp.spawn(_ddp_worker, args=(c, data_dir, train_dir, (tmp_path / "rdv").as_uri()), nprocs=2)
    assert read_json(train_dir / "stats.json")["step"] == 10
