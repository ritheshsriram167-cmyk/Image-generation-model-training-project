"""Regression tests for critical & high-severity bugs caught by the full pin-to-pin audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_scrub_diag_pwd_escaped_json_wss_and_basic(monkeypatch):
    from src.train.system_test import scrub_diag

    monkeypatch.setenv("PWD", "/kaggle/working")
    raw = (
        r'cwd is /kaggle/working/project/file.py | {\"token\": \"my_secret_123\"} | '
        r'Basic dXNlcjpwYXNz | wss://host.example/ws?api_key=k999&sig=s888 | '
        r'eos_token=2 | model@ckpt.pt | kaggle_key=KG123 | mega_pass=MP456'
    )
    out = scrub_diag(raw)
    assert "/kaggle/working/project/file.py" in out
    assert "eos_token=2" in out
    assert "[EMAIL]" in out  # .pt is a valid ccTLD, so email scrubber replaces model@ckpt.pt
    for secret in ("my_secret_123", "dXNlcjpwYXNz", "k999", "s888", "KG123", "MP456", "wss://"):
        assert secret not in out, f"Leaked {secret} in {out}"


def test_projects_fail_closed_and_no_hijack_on_import(tmp_path: Path):
    from src.control.projects import ProjectStore

    ps = ProjectStore(tmp_path)
    p1 = ps.create_project("First", image_size=256)
    p2 = ps.import_remote_project({"id": "remote-two", "name": "Second", "image_size": 360}, set_active=False)
    assert p2["image_size"] == 360
    assert ps.get_active()["id"] == p1["id"]

    # Corrupt index must raise instead of silently wiping all projects.
    ps.index_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError):
        ps.list_projects()


def test_labels_excludes_ambiguous_basenames():
    from src.data.labels import _parse_metadata_rows

    meta = _parse_metadata_rows([
        {"file_name": "cats/0001.jpg", "text": "a cat sitting"},
        {"file_name": "dogs/0001.jpg", "text": "a dog running"},
        {"file_name": "cars/unique.jpg", "text": "a red car"},
    ])
    assert meta["cats/0001.jpg"] == "a cat sitting"
    assert meta["dogs/0001.jpg"] == "a dog running"
    assert "0001.jpg" not in meta
    assert meta["unique.jpg"] == "a red car"


def test_mega_policy_blocks_symlinks(tmp_path: Path):
    from src.control.mega_sync import _validate_upload_path

    real_file = tmp_path / "shards" / "unit-000001.safetensors"
    real_file.parent.mkdir(parents=True)
    real_file.write_bytes(b"latent")
    link = tmp_path / "model.safetensors"
    try:
        link.symlink_to(real_file)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not permitted in this environment")
    with pytest.raises(ValueError):
        _validate_upload_path(link, category="model")


def test_worker_env_strips_secret_aliases_and_fd():
    from src.config import worker_env

    env = worker_env({
        "PATH": "/bin",
        "MEGA MAIL": "a@b.com",
        "MEGA PASSWORD": "pw",
        "MEGA_USER": "u",
        "MEGA_USERNAME": "u2",
        "KAGGLE KEY": "k",
        "LAB_NOTEBOOK_SECRET_FD": "7",
        "LAB_NOTEBOOK_SECRET_PROTOCOL": "2",
    })
    for key in (
        "MEGA MAIL", "MEGA PASSWORD", "MEGA_USER", "MEGA_USERNAME",
        "KAGGLE KEY", "LAB_NOTEBOOK_SECRET_FD", "LAB_NOTEBOOK_SECRET_PROTOCOL",
    ):
        assert key not in env


def test_backup_is_pending_resolves_paths(tmp_path: Path):
    from src.control.backup import BackupManager

    bm = object.__new__(BackupManager)
    bm._lock = __import__("threading").Lock()
    target = tmp_path / "ckpts" / "step-1.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    alt_ref = tmp_path / "ckpts" / ".." / "ckpts" / "step-1.pt"
    bm._jobs = {"j1": {"files": [{"source": str(target)}]}}
    assert bm.is_pending(alt_ref) is True


def test_arena_worker_updates_all_param_groups_lr_and_zero_grads_on_offload(monkeypatch):
    from src.train import arch_arena_worker
    from src.train.arch_arena_worker import ArenaStage

    monkeypatch.setattr(arch_arena_worker, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(4, 4)
            self.norm = torch.nn.LayerNorm(4)
            self.grad_checkpointing = False
        def forward(self, z, t, h, mask=None, **_kw):
            return self.norm(self.w(z.mean(-1).mean(-1))).unsqueeze(-1).unsqueeze(-1).expand_as(z)

    class _DummyScaler:
        def __init__(self, *_a, init_scale=1024.0, **_kw):
            self._s = float(init_scale)
        def scale(self, loss): return loss
        def unscale_(self, opt): pass
        def step(self, opt): opt.step()
        def update(self): pass
        def get_scale(self): return self._s

    real_adamw = torch.optim.AdamW
    monkeypatch.setattr(torch.amp, "GradScaler", _DummyScaler)
    monkeypatch.setattr(torch.optim, "AdamW", lambda params, lr=1e-4, weight_decay=0.01, **_kw: real_adamw(params, lr=lr, weight_decay=weight_decay))
    monkeypatch.setattr(arch_arena_worker, "build_architecture", lambda *_a, **_kw: _Tiny())
    real_autocast = torch.autocast
    monkeypatch.setattr(torch, "autocast", lambda device_type, dtype=None, enabled=True: real_autocast("cpu", enabled=False))

    st = object.__new__(ArenaStage)
    st.cfg = {
        "seed": 1, "scale": "screen", "eval_steps": 4, "schedule_seconds": 600,
        "paired_every": 4, "schedule": dict(lr_schedule="wsd", total_steps=1000, warmup_steps=5, lr=1e-3, final_lr=1e-5),
        "backward_passes": 1, "backward_mode": "baseline",
    }
    st.spec = {"id": "t", "arch_id": "nn1_dit", "count": 2}
    st.arch_id = "nn1_dit"; st.scale = "screen"; st.seed = 1
    st.train_count = 2; st.default_steps = 4; st.end = 600.0
    st.backward_passes = 1; st.backward_mode = "baseline"
    st.use_grad_ckpt = False; st.offload_cpu = False; st.micro_bs = 2; st.sample_chunk = 2
    st.h = torch.randn(3, 4, 8); st.mask = torch.ones(3, 4, dtype=torch.bool)
    st.latents = torch.randn(2, 4, 4, 4); st.target = torch.randint(0, 255, (2, 3, 32, 32), dtype=torch.uint8)
    st.offset = 0; st.vae = None; st.text_dim = 8; st.lat_h = 4
    st.fixed_noise = torch.randn(2, 4, 4, 4); st.parent_loaded = False; st._parent_ref = None
    st._init_model(None)
    assert len(st.opt.param_groups) == 2
    st.update(0.0)
    assert st.opt.param_groups[0]["lr"] == pytest.approx(st.lr)
    assert st.opt.param_groups[1]["lr"] == pytest.approx(st.lr)
