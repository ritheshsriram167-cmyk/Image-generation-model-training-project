"""Focused regression tests for Phases 1–4 master fixes."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from src.config import load_config, train_run_id, worker_env
from src.model.dit import build_dit
from src.model.flow import (
    L6Balance,
    SCHFRCalibration,
    _gaussian_blur_2d,
    flow_losses,
    inverse_shift_time,
    sd3_time_shift,
)
from src.train.optim import _split_muon_params


def test_schfr_exact_true_velocity_zero_loss_and_grad():
    for alpha in (0.0, 0.5, 1.0):
        for t_val in (1e-3, 0.25, 0.5, 0.999):
            z = torch.randn(2, 4, 8, 8, dtype=torch.float32)
            noise = torch.randn_like(z)
            t = torch.full((2,), t_val, dtype=torch.float32)
            # Encode sample index in h[:, 0, 0] so oracle_net always resolves the exact z_tgt[idx] even when self_correct permutes pick!
            h = torch.randn(2, 6, 16)
            h[0, 0, 0] = 0.0
            h[1, 0, 0] = 1.0
            m = torch.ones(2, 6, dtype=torch.bool)
            z_tgt = z if alpha >= 0.995 else torch.lerp(_gaussian_blur_2d(z, 1.0 * (1.0 - alpha)), z, alpha)
            v_true = noise - z_tgt
            delta = torch.zeros_like(v_true, requires_grad=True)

            def oracle_net(x, tt, hh, _mm):
                idxs = hh[:, 0, 0].long()
                tv = tt[:, None, None, None]
                return (x - z_tgt[idxs]) / tv.clamp_min(1e-6) + delta[idxs]

            cal = SCHFRCalibration(z.device)
            loss, parts = flow_losses(
                oracle_net, z, h, m,
                t=t, noise=noise, loss_type="sc_hfr_latent",
                curriculum_alpha=alpha, progress=0.5, min_snr_gamma=5.0,
                schfr_cal=cal, self_correct=True, direction_weight=0.1,
            )
            assert loss.item() < 1e-5, f"Expected ~0 loss at true velocity (alpha={alpha}, t={t_val}), got {loss.item()}"
            assert parts["mse"].item() < 1e-6
            loss.backward()
            assert delta.grad is not None and delta.grad.abs().max().item() < 5e-4


def test_schfr_self_correct_skips_high_noise_and_per_sample_sgate():
    calls = []

    class SpyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, t, h, m):
            calls.append(x.shape[0])
            return x * 0.0 + self.w

    net = SpyNet()
    z = torch.randn(2, 4, 8, 8)
    h = torch.randn(2, 4, 8)
    m = torch.ones(2, 4, dtype=torch.bool)
    # All rows high noise (t > 0.65): self_correct MUST NOT fire.
    loss_hi, parts_hi = flow_losses(
        net, z, h, m, t=torch.tensor([0.95, 0.99]), loss_type="sc_hfr_latent",
        self_correct=True, defer_self_correct=True,
    )
    assert len(calls) == 1 and "sc_batch" not in parts_hi and torch.isfinite(loss_hi)

    # One low-noise row eligible: deferred sc_batch has strictly 1 sample.
    calls.clear()
    _loss_mix, parts_mix = flow_losses(
        net, z, h, m, t=torch.tensor([0.20, 0.99]), loss_type="sc_hfr_latent",
        self_correct=True, defer_self_correct=True,
    )
    assert len(calls) == 1 and "sc_batch" in parts_mix
    assert parts_mix["sc_batch"][0].shape[0] == 1


def test_schfr_calibration_inverse_shift_warmup_iw_and_snapshot():
    raw_t = torch.tensor([0.05, 0.25, 0.5, 0.85, 0.95])
    shifted = sd3_time_shift(raw_t, 3.0)
    recovered = inverse_shift_time(shifted, 3.0)
    assert torch.allclose(raw_t, recovered, atol=1e-5)

    cal = SCHFRCalibration(torch.device("cpu"))
    # Uniform warm-up at updates=0.
    p0 = cal.bin_probs(warmup_updates=50)
    assert torch.allclose(p0, torch.full((16,), 1.0 / 16.0), atol=1e-6)

    # Deferred reduce accumulates locally and commits cleanly without calling dist.all_reduce.
    err = torch.tensor([0.5, 2.0, 1.0, 0.2])
    ts = torch.tensor([0.1, 0.3, 0.6, 0.9])
    w = cal.weights(err, ts, shift=2.0, defer_reduce=True)
    assert w.shape == (4,) and torch.isfinite(w).all()
    iw = cal.importance_weight(ts, shift=2.0, warmup_updates=50)
    assert iw.shape == (4,) and ((iw >= 0.5) & (iw <= 2.0)).all()
    cal.commit(curriculum_alpha=0.42, sync=False)
    assert cal.updates == 1 and cal.curriculum_alpha == pytest.approx(0.42)
    # Monotonic alpha floor: passing smaller alpha never rolls curriculum backward.
    cal.commit(curriculum_alpha=0.10, sync=False)
    assert cal.curriculum_alpha == pytest.approx(0.42)
    assert cal.updates == 2

    snap = cal.snapshot_tensor()
    assert snap.shape == (20,)
    cal2 = SCHFRCalibration(torch.device("cpu"), saved=snap)
    assert cal2.updates == 2 and cal2.curriculum_alpha == pytest.approx(0.42)
    assert torch.allclose(cal2.bin_errors, cal.bin_errors, atol=1e-6)
    assert torch.allclose(cal2._w_mean, cal._w_mean, atol=1e-6)

    # L6Balance deferred reduce + discard_pending.
    l6 = L6Balance(torch.device("cpu"))
    wl, off = l6.weights(err, ts, shift=2.0, defer_reduce=True)
    assert wl.shape == (4,) and off.shape == (4,)
    l6.discard_pending()
    assert l6.pending.abs().sum().item() == 0.0


def test_split_muon_excludes_adaln_table_and_non_hidden_tensors():
    net = build_dit({
        "width": 64, "depth": 2, "heads": 4, "patch": 2, "text_dim": 32, "latent": 8,
        "swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True,
        "adaln_single": True, "fused_qkv": True, "registers": 4, "pad_text_mult": 8,
    })
    muon_p, adam_p = _split_muon_params(net)
    muon_ids = {id(p) for p in muon_p}
    adam_ids = {id(p) for p in adam_p}
    named = dict(net.named_parameters())
    assert "blocks.0.adaln_table" in named
    assert id(named["blocks.0.adaln_table"]) in adam_ids
    assert id(named["blocks.0.adaln_table"]) not in muon_ids
    assert id(named["final_table"]) in adam_ids
    assert id(named["reg_tokens"]) in adam_ids
    for name, p in named.items():
        if any(tok in name.lower() for tok in ("adaln", "modulate", "final_mod", "norm", "embed", "reg_tokens", "table")):
            assert id(p) not in muon_ids, f"{name} must stay in AdamW, not Muon!"
    assert len(muon_p) > 0 and len(adam_p) > 0


def test_dit_stays_reduced_precision_and_aligns_dual_stream():
    for dual in (False, True):
        net = build_dit({
            "width": 64, "depth": 2, "heads": 4, "patch": 2, "text_dim": 32, "latent": 8,
            "swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True,
            "adaln_single": True, "fused_qkv": not dual, "dual_stream": dual,
            "registers": 4, "pad_text_mult": 8,
        })
        seen_norm_dtypes = []
        hook = net.blocks[0].norm.register_forward_hook(lambda _m, inp, out: seen_norm_dtypes.append((inp[0].dtype, out.dtype)))
        try:
            z = torch.randn(2, 4, 8, 8, dtype=torch.float32)
            t = torch.tensor([0.2, 0.7])
            # Odd text length 5 + 4 registers + 16 patches: verify dual_stream aligns cleanly.
            h = torch.randn(2, 5, 32, dtype=torch.float32)
            m = torch.ones(2, 5, dtype=torch.bool)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = net(z, t, h, m)
            assert torch.isfinite(out).all()
            assert seen_norm_dtypes and all(d == torch.bfloat16 for pair in seen_norm_dtypes for d in pair), (
                f"dual={dual}: expected bfloat16 at blocks[0].norm, got {seen_norm_dtypes}"
            )
        finally:
            hook.remove()


def test_train_run_id_covers_topology_and_worker_env_scrubs_secrets(monkeypatch):
    c1 = load_config(tiny=True)
    base_id = train_run_id(c1, "data-abc")
    for key, val in (
        ("batch_per_gpu", 3),
        ("grad_accum", 2),
        ("ema_decay_fast", 0.995),
        ("ema_cpu", True),
        ("optimizer_cpu", True),
        ("muon_lr", 5e-4),
        ("muon_momentum", 0.90),
        ("repa_off_after", 0.5),
        ("autoguidance_frac", 0.2),
    ):
        c2 = load_config(tiny=True)
        c2["train"][key] = val
        assert train_run_id(c2, "data-abc") != base_id, f"train_run_id must change when {key} changes"

    for k in ("MEGA_MAIL", "MEGA_PASSWORD", "KAGGLE_KEY", "NTFY_TOPIC", "DISCORD_WEBHOOK_URL", "WEBHOOK_URL"):
        monkeypatch.setenv(k, "dummy-secret-value")
    env = worker_env(world=2)
    for k in ("MEGA_MAIL", "MEGA_PASSWORD", "KAGGLE_KEY", "NTFY_TOPIC", "DISCORD_WEBHOOK_URL", "WEBHOOK_URL"):
        assert k not in env
    assert int(env["OPENBLAS_NUM_THREADS"]) >= 1
    assert int(env["NUMEXPR_NUM_THREADS"]) >= 1


def test_prelabeled_dataset_ingestion_skips_florence(tmp_path, monkeypatch):
    from PIL import Image
    from src.data import worker as worker_mod
    from src.data.coordinator import coordinate
    from src.data.verify import verify_run

    ds = tmp_path / "inputs" / "prelabeled"
    sub_cat = ds / "red_fox"
    sub_cat.mkdir(parents=True)
    # 1. Sidecar .txt
    Image.new("RGB", (48, 48), (120, 40, 20)).save(ds / "a_sidecar.png")
    (ds / "a_sidecar.txt").write_text("A glossy red sports car parked under warm evening lights.", encoding="utf-8")
    # 2. metadata.jsonl
    Image.new("RGB", (48, 48), (20, 140, 60)).save(ds / "b_jsonl.png")
    (ds / "metadata.jsonl").write_text(
        json.dumps({"file_name": "b_jsonl.png", "text": "Green pine trees overlooking a calm mountain lake."}) + "\n",
        encoding="utf-8",
    )
    # 3. COCO captions JSON
    Image.new("RGB", (48, 48), (30, 50, 180)).save(ds / "c_coco.png")
    (ds / "annotations").mkdir()
    (ds / "annotations" / "captions_train.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "c_coco.png"}],
        "annotations": [{"image_id": 1, "caption": "Blue sailboat gliding across bright ocean waves."}],
    }), encoding="utf-8")
    # 4. ImageFolder class directory label
    Image.new("RGB", (48, 48), (200, 100, 30)).save(sub_cat / "d_folder.png")

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs"), "use_folder_labels": True},
        "caption": {"mode": "auto"},
    })
    data_dir = tmp_path / "run_data"
    data_dir.mkdir()
    coordinate(c, [str(ds)], data_dir)

    # Ensure Florence-2 / TinyCaptioner is NEVER invoked when every image has an external caption/label.
    def _forbid_captioner(*_a, **_kw):
        raise AssertionError("Florence-2/TinyCaptioner must be skipped when all images are pre-labeled!")

    monkeypatch.setattr(worker_mod, "TinyCaptioner", _forbid_captioner)
    res = worker_mod.run_worker(c, data_dir)
    assert res["kept"] == 4 and res["rejected"] == 0
    manifest = verify_run(c, data_dir)
    assert manifest["counts"]["kept"] == 4
    caps = []
    for p in (data_dir / "shards").glob("*.meta.json"):
        for row in json.loads(p.read_text(encoding="utf-8")):
            if row.get("kept"):
                caps.append(row["caption"])
    assert any("sports car" in x.lower() for x in caps)
    assert any("mountain lake" in x.lower() for x in caps)
    assert any("sailboat" in x.lower() for x in caps)
    assert any("red fox" in x.lower() for x in caps)


def test_prelabeled_zip_and_hf_caption_column_detection(tmp_path):
    import io
    import zipfile
    from PIL import Image
    from src.data.labels import detect_hf_caption_column, index_zip_captions, lookup_caption

    zp = tmp_path / "pack.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
        zf.writestr("cats/tabby.png", buf.getvalue())
        zf.writestr("cats/tabby.txt", "A sleeping tabby cat curled on a wool blanket.")
    with zipfile.ZipFile(zp) as zf:
        zmap = index_zip_captions(zf)
        cap = lookup_caption(root=None, image_path=str(zp), member=0, meta_map=zmap, member_name="cats/tabby.png")
    assert cap and "sleeping tabby cat" in cap.lower()

    assert detect_hf_caption_column(["image", "caption"]) == "caption"
    assert detect_hf_caption_column(["image", "my_desc"], preferred="my_desc") == "my_desc"
    assert detect_hf_caption_column(["image", "label"]) == "label"
    assert detect_hf_caption_column(["image", "id"]) is None


def test_balanced_multi_dataset_sampling_and_relative_validate_source(tmp_path):
    from PIL import Image
    from src.data.catalog import make_plan, sampled_rows, scan_source, validate_source

    in_root = tmp_path / "inputs"
    big = in_root / "big_ds"
    small = in_root / "small_ds"
    rel_pair = in_root / "foo" / "bar"
    big.mkdir(parents=True)
    small.mkdir(parents=True)
    rel_pair.mkdir(parents=True)
    for i in range(60):
        Image.new("RGB", (32, 32), (i * 3 % 256, 80, 120)).save(big / f"b_{i:02d}.png")
    for i in range(10):
        Image.new("RGB", (32, 32), (200, i * 20 % 256, 40)).save(small / f"s_{i:02d}.png")

    # Relative path matching foo/bar inside allowed_roots must resolve locally instead of Hugging Face Hub.
    assert validate_source("foo/bar", [in_root]) == rel_pair.resolve()
    assert validate_source("owner/remote-hf-ds", [in_root]) is None

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(in_root), "subset_balance": "balanced"},
    })
    r_big = scan_source(c, str(big))
    r_small = scan_source(c, str(small))
    plan = make_plan(c, [r_big, r_small], "count", 20, seed=7, balance="balanced")
    counts: dict[str, int] = {}
    for sid, *_rest in sampled_rows(c, plan):
        counts[sid] = counts.get(sid, 0) + 1
    assert counts[str(small)] == 10 and counts[str(big)] == 10


def test_eval_watchdog_settings_null_roundtrip_and_readonly_datasets_get(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.control.projects import ProjectStore
    from src.server.api import create_app

    # 1. ProjectStore persists full ADJUSTABLE_TRAIN_KEYS.
    ps = ProjectStore(tmp_path / "ps")
    proj = ps.create_project("FullKeys")
    upd = ps.update_project(proj["id"], lr=2e-4, warmup_steps=123, time_shift=1.5, direction_loss_weight=0.25)
    assert upd["lr"] == 2e-4 and upd["warmup_steps"] == 123 and upd["time_shift"] == 1.5 and upd["direction_loss_weight"] == 0.25

    # 2. POST /api/settings preserves explicit cycles=null and grad_clip=null (exclude_unset=True).
    # 3. GET /api/datasets never triggers catalog.schedule().
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path / "api"), "backup": "none"}})
    with TestClient(create_app(c, "tok-p4")) as client:
        client.get("/?token=tok-p4")
        rs = client.post("/api/settings", json={"train": {"cycles": None, "grad_clip": None}})
        assert rs.status_code == 200
        assert rs.json()["train"]["cycles"] is None
        assert rs.json()["train"]["grad_clip"] is None

        # Ensure GET /api/datasets does not invoke catalog.schedule()
        ctrl = client.app.state.controller
        called = {"n": 0}
        def _boom(*_a, **_kw):
            called["n"] += 1
            raise AssertionError("GET /api/datasets must not trigger scanning!")
        monkeypatch.setattr(ctrl.catalog, "schedule", _boom)
        assert client.get("/api/datasets").status_code == 200
        assert called["n"] == 0

        # Ensure watchdog treats kind == "eval" as exempt (does not kill eval job or increment restarts).
        ctrl._active_kind = "eval"
        assert ctrl.is_busy() is True
        ctrl._active_kind = None


def test_mega_pending_marker_error_kind_chain_and_e0_isolation(tmp_path):
    from src.control.secret_reader import error_kind
    from src.train.checkpoint import write_checkpoint
    from experiments import EXPERIMENTS

    # Nested __cause__ 429 must be classified as rate_limited.
    inner = type("HTTPError", (Exception,), {"code": 429})("too many requests")
    outer = ConnectionError("wrapped error")
    outer.__cause__ = inner
    assert error_kind(outer) == "rate_limited"

    # write_checkpoint must NOT unlink a checkpoint held inside mega_pending.json.
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path / "ckpt")}, "train": {"keep_checkpoints": 1}})
    td = tmp_path / "train"
    ckpt_dir = td / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    held = ckpt_dir / "step-000000001.pt"
    torch.save({"step": 1, "model": {}}, held)
    (td / "mega_pending.json").write_text(json.dumps({"paths": [str(held)]}), encoding="utf-8")
    snap = {"step": 2, "data_pos": 2, "model": {"w": torch.zeros(1)}, "ema": {"w": torch.zeros(1)},
            "optimizer": {}, "scaler": {}, "rng": {}, "manifest_hash": "abc", "scheduler": {}}
    write_checkpoint(c, td, snap)
    assert held.is_file(), "Held checkpoint in mega_pending.json must not be pruned!"

    # E0 baseline is isolated from default.yaml research settings.
    e0 = EXPERIMENTS["E0"]["overrides"]
    assert e0["train"]["loss_type"] == "mse"
    assert e0["train"]["lr_schedule"] == "hold_cosine"
    assert e0["model"]["adaln_single"] is False
    assert e0["model"]["registers"] == 0
