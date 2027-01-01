"""Regression tests for QUALITY_PROMPT.md features (offline tiny/CPU verification)."""
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from experiments import run_experiment
from src.config import legacy_model, load_config, read_json
from src.data.coordinator import coordinate
from src.data.verify import verify_run
from src.data.worker import run_worker
from src.model.dino import laplacian_variance
from src.model.dit import DiT, build_dit, count_parameters
from src.model.flow import flow_losses
from src.model.sample import euler_sample, generate_images, heun_sample
from src.server.api import create_app
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import load_checkpoint
from src.train.diagnose import format_table, run_diagnosis
from src.train.optim import CombinedOptimizer, build_optimizer
from src.train.train import train_loop


def _make_dataset(tmp_path, n=12, size=32):
    in_root = tmp_path / "inputs" / "photos"
    in_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    for i in range(n):
        arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        # Make color stripes so sharpness & captions differ cleanly.
        arr[:, : size // 2, i % 3] = 240
        Image.fromarray(arr).save(in_root / f"img_{i:02d}.png")
    return in_root


def test_dit_all_quality_arch_flags_and_repa_projector():
    # Explicit legacy baseline keeps exact 39,818,000 params; default config is T4-DiT-v2 (29,790,224 params).
    c_base = load_config()
    base_m = dict(legacy_model(c_base["model"]), latent=32)
    legacy_m = dict(base_m, swiglu=False, rmsnorm=False, rope_2d=False, qk_norm=False,
                    adaln_single=False, fused_qkv=False, registers=0, pad_text_mult=0)
    with torch.device("meta"):
        legacy_net = build_dit(legacy_m)
        base_net = build_dit(base_m)
    assert count_parameters(legacy_net) == 39_818_000
    assert count_parameters(base_net) == 29_790_224

    z = torch.randn(2, 4, 4, 4)
    t = torch.tensor([0.2, 0.8])
    h = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)

    for extra in (
        {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True},
        {"text_adapter_layers": 2, "long_skip": True},
        {"dual_stream": True, "rope_2d": True, "qk_norm": True},
        {"repa": True, "repa_block": 1, "repa_dim": 24},
    ):
        net = DiT(width=32, depth=2, heads=4, patch=2, text_dim=16, latent=4, **extra)
        net.grad_checkpointing = True
        if extra.get("repa"):
            vel, proj = net(z, t, h, mask, return_proj=True)
            assert vel.shape == z.shape and proj.shape == (2, 4, 24)
            assert torch.isfinite(vel).all() and torch.isfinite(proj).all()
        else:
            out = net(z, t, h, mask)
            assert out.shape == z.shape and torch.isfinite(out).all()


def test_flow_direction_loss_and_repa_zero_weight_keeps_grad_path():
    torch.manual_seed(0)
    net = DiT(width=32, depth=2, heads=4, patch=2, text_dim=16, latent=4, repa=True, repa_block=1, repa_dim=12)
    z = torch.randn(2, 4, 4, 4)
    h = torch.randn(2, 3, 16)
    mask = torch.ones(2, 3, dtype=torch.bool)
    dino = torch.randn(2, 4, 12)
    total_on, parts_on = flow_losses(net, z, h, mask, dino_feats=dino, direction_weight=1.0, repa_weight=0.5, use_repa=True)
    assert torch.isfinite(total_on) and parts_on["direction"].item() >= 0.0
    total_on.backward()
    assert net.repa_proj.net[0].weight.grad is not None

    net.zero_grad(set_to_none=True)
    total_off, _ = flow_losses(net, z, h, mask, dino_feats=dino, direction_weight=1.0, repa_weight=0.5, use_repa=False)
    total_off.backward()
    # Even with repa weight 0, projector stays inside the autograd graph (zero unused-parameter risk in DDP).
    assert net.repa_proj.net[0].weight.grad is not None


def test_heun_limited_interval_cfg_autoguidance_and_best_of_4():
    torch.manual_seed(1)
    net = DiT(width=32, depth=2, heads=4, patch=2, text_dim=16, latent=4).eval()
    guide = DiT(width=32, depth=2, heads=4, patch=2, text_dim=16, latent=4).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    noise = torch.randn(2, 4, 4, 4)
    he = torch.zeros(2, 2, 16)
    me = torch.ones(2, 2, dtype=torch.bool)
    ht = torch.randn(2, 3, 16)
    mt = torch.ones(2, 3, dtype=torch.bool)
    z_e = euler_sample(net, noise, he, me, ht, mt, steps=4, guidance=5.0)
    z_h1 = heun_sample(net, noise, he, me, ht, mt, steps=4, guidance=5.0)
    z_h2 = heun_sample(net, noise, he, me, ht, mt, steps=4, guidance=5.0)
    assert torch.equal(z_h1, z_h2)
    z_mid = heun_sample(net, noise, he, me, ht, mt, steps=4, guidance=5.0, guidance_interval=(0.2, 0.8))
    z_ag = heun_sample(net, noise, he, me, ht, mt, steps=4, guide_net=guide, autoguidance_weight=2.0)
    assert not torch.allclose(z_e, z_h1)
    assert not torch.allclose(z_h1, z_mid)
    assert not torch.allclose(z_e, z_ag)

    c = load_config(tiny=True)
    c["model"]["text_dim"] = 16
    te = TinyTextEncoder(c)
    vae = TinyVAE(c)
    seen_counts = []
    imgs = generate_images(
        c, net, te, vae, ["a red box"], seed=7, steps=2, guidance=2.0,
        best_of=4, rank_fn=lambda ps, group: (seen_counts.append(len(group)), [0.1, 0.9, 0.2, 0.3])[1],
    )
    assert len(imgs) == 1 and seen_counts == [4]


def test_muon_combined_optimizer_and_checkpoint_roundtrip(tmp_path):
    inputs = _make_dataset(tmp_path, n=8)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    c["train"].update(optimizer="muon", muon_lr=1e-3, total_steps=6, eval_every=6, checkpoint_every=3, score_every=6, kid_every=0, grad_clip=0)
    net = build_dit(c["model"])
    opt = build_optimizer(net, c["train"], 1e-3, amp=False)
    if hasattr(torch.optim, "Muon"):
        assert isinstance(opt, CombinedOptimizer)
    data_dir = tmp_path / "s" / "data"
    train_dir = tmp_path / "s" / "train"
    coordinate(c, [str(inputs)], data_dir)
    run_worker(c, data_dir)
    m = verify_run(c, data_dir)
    res = train_loop(c, data_dir, train_dir)
    assert res["status"] == "finished" and res["step"] == 6
    net2 = build_dit(c["model"])
    opt2 = build_optimizer(net2, c["train"], 1e-3, amp=False)
    loaded = load_checkpoint(c, train_dir, net2, net2, opt2, None, m["manifest_hash"])
    assert loaded["step"] == 6


def test_cycles_dual_ema_repa_dino_results_and_diagnose(tmp_path):
    inputs = _make_dataset(tmp_path, n=12)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs"), "min_sharpness": 1.0},
        "dino": {"cache_features": True},
        "model": {"repa": True, "repa_block": 1, "repa_dim": 32},
    })
    c["train"].update(
        cycles=2, eval_every_cycles=1, patience=1, dual_ema=True,
        direction_loss_weight=1.0, repa_weight=0.5, repa_off_after=0.8,
        kid_every=0, checkpoint_every=100, eval_every=100, score_every=100, log_every=2,
    )
    assert laplacian_variance(np.zeros((16, 16, 3), dtype=np.uint8)) == 0.0
    data_dir = tmp_path / "s" / "data"
    train_dir = tmp_path / "s" / "train"
    coordinate(c, [str(inputs)], data_dir)
    run_worker(c, data_dir)
    m = verify_run(c, data_dir)
    assert m["has_dino"] is True and m["sharpness"] is not None

    res1 = train_loop(c, data_dir, train_dir)
    assert res1["status"] == "finished" and res1["cycle"] == 2 and res1["total_cycles"] == 2
    assert (train_dir / "checkpoints" / "last.pt").is_file()
    assert (train_dir / "checkpoints" / "best.pt").is_file()
    assert (train_dir / "checkpoints" / "autoguidance.pt").is_file()
    results = read_json(train_dir / "eval" / "results.json")
    assert results["best_of_disabled"] is True
    assert results["prompt_top1_pct"] is not None and results["real_top1_pct"] is not None
    assert results["sharpness_pct"] is not None and results["copy_check"] is not None

    # Extend ("Add more cycles") seamlessly from last.pt.
    c["train"]["cycles"] = 3
    res2 = train_loop(c, data_dir, train_dir)
    assert res2["status"] == "finished" and res2["cycle"] == 3 and res2["step"] > res1["step"]

    # Diagnose runs all 9 §1 checks and saves PNG grids; redesigned web/index.html displays native pixel size with fit toggle -> PASS.
    diag = run_diagnosis(c, data_dir, train_dir, tmp_path / "diag", overfit_steps=10, overfit_limit=8)
    assert len(diag["checks"]) == 9
    assert any(ch["name"] == "Test page display" and ch["status"] == "PASS" for ch in diag["checks"])
    assert {"vae_roundtrip.png", "training_sharpness_50.png", "raw_vs_ema.png", "sampler_steps.png", "cfg_sweep.png"} <= set(diag["images"])
    assert "| Test | Status | Detail |" in format_table(diag)


def test_v1_cpu_adamw_and_ema_offload(tmp_path):
    from src.train.optim import CPUAdamW, EMAUpdater
    inputs = _make_dataset(tmp_path, n=8)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    c["train"].update(optimizer_cpu=True, ema_cpu=True, total_steps=4, eval_every=4, checkpoint_every=4, score_every=4, kid_every=0)
    net = build_dit(c["model"])
    opt = build_optimizer(net, c["train"], 1e-3, amp=False)
    assert isinstance(opt, CPUAdamW)
    ema = build_dit(c["model"]).eval()
    EMAUpdater(net, ema, opt)(0.9)
    data_dir = tmp_path / "s" / "data"
    train_dir = tmp_path / "s" / "train"
    coordinate(c, [str(inputs)], data_dir)
    run_worker(c, data_dir)
    m = verify_run(c, data_dir)
    res = train_loop(c, data_dir, train_dir)
    assert res["status"] == "finished" and res["step"] == 4
    net2 = build_dit(c["model"])
    opt2 = build_optimizer(net2, c["train"], 1e-3, amp=False)
    assert load_checkpoint(c, train_dir, net2, net2, opt2, None, m["manifest_hash"])["step"] == 4


def test_max_cycles_patience_converges_cleanly(tmp_path):
    inputs = _make_dataset(tmp_path, n=12)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    c["train"].update(
        cycles="max", eval_every_cycles=1, patience=1,
        checkpoint_every=100, eval_every=100, score_every=100, kid_every=0, log_every=2,
    )
    data_dir = tmp_path / "s" / "data"
    train_dir = tmp_path / "s" / "train"
    coordinate(c, [str(inputs)], data_dir)
    run_worker(c, data_dir)
    verify_run(c, data_dir)
    res = train_loop(c, data_dir, train_dir)
    assert res["status"] == "finished" and res["total_cycles"] is None
    stats = read_json(train_dir / "stats.json")
    assert stats["lr_scale"] <= 0.25


def test_experiments_runner_tiny_suite(tmp_path):
    inputs = _make_dataset(tmp_path, n=10)
    base = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    data_dir = tmp_path / "s" / "base_data"
    coordinate(base, [str(inputs)], data_dir)
    run_worker(base, data_dir)
    verify_run(base, data_dir)
    out_root = tmp_path / "exp"
    for name in ("E0", "E1", "E2", "E3", "E4", "E5", "E7"):
        row = run_experiment(name, base, data_dir, out_root, steps=4)
        assert row["run"] == name


def test_api_cycles_results_and_generate_options(tmp_path):
    in_root = _make_dataset(tmp_path, n=12)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
        "train": {"cycles": 1, "eval_every_cycles": 1, "kid_every": 0, "checkpoint_every": 50, "eval_every": 50, "score_every": 50},
    })
    with TestClient(create_app(c, "tok")) as client:
        client.get("/?token=tok", follow_redirects=False)
        import time
        for _ in range(100):
            rows = client.get("/api/datasets").json()
            if rows and rows[0]["state"] == "ready":
                break
            time.sleep(0.02)
        ds = rows[0]["id"]
        plan = client.post("/api/datasets/confirm", json={"datasets": [ds], "mode": "count", "value": 10, "versions": {ds: rows[0]["version"]}}).json()
        assert client.post("/api/prepare/start", json={"datasets": [ds], "selection": plan["id"]}).status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if st["stage"] in ("ready", "failed"):
                break
            time.sleep(0.05)
        assert st["stage"] == "ready"
        assert client.post("/api/train/start", json={"datasets": [ds], "cycles": 2}).status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if st["stage"] in ("finished", "failed"):
                break
            time.sleep(0.05)
        assert st["stage"] == "finished" and st["cycle"] == 2 and st["total_cycles"] == 2
        assert st["checkpoints"]["last"] and st["checkpoints"]["best"] and st["checkpoints"]["autoguidance"]
        res = client.get("/api/results").json()
        assert res["prompt_top1_pct"] is not None
        assert client.post("/api/train/start", json={"datasets": [ds], "add_cycles": 1}).status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if st["stage"] in ("finished", "failed"):
                break
            time.sleep(0.05)
        assert st["stage"] == "finished" and st["cycle"] == 3
        gen = client.post("/api/generate", json={
            "prompt": "red box", "steps": 2, "cfg": 2.0, "seed": 3,
            "sampler": "heun", "guidance_interval": [0.2, 0.8], "best_of": 4,
        })
        assert gen.status_code == 200 and gen.json()["image"].startswith("data:image/png;base64,")


def _ddp_dual_ema_worker(rank, world, c, data_dir, train_dir, rdv_uri):
    import torch.distributed as dist
    from datetime import timedelta
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rdv_uri, rank=rank, world_size=world, timeout=timedelta(seconds=45))
    try:
        res = train_loop(c, data_dir, train_dir, rank=rank, world=world, device=torch.device("cpu"))
        assert res["status"] == "finished" and res["step"] == 4
    finally:
        dist.destroy_process_group()


def test_ddp_dual_ema_no_deadlock(tmp_path):
    import torch.multiprocessing as mp
    inputs = _make_dataset(tmp_path, n=12)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    c["train"].update(dual_ema=True, total_steps=4, eval_every=2, checkpoint_every=2, score_every=4, kid_every=0, log_every=2)
    data_dir = tmp_path / "s" / "data"
    coordinate(c, [str(inputs)], data_dir)
    run_worker(c, data_dir)
    verify_run(c, data_dir)
    mp.spawn(_ddp_dual_ema_worker, args=(2, c, data_dir, tmp_path / "s" / "train", (tmp_path / "rdv").as_uri()), nprocs=2)


def test_dual_stream_and_repa_without_dino_have_no_unused_params_and_resume(tmp_path):
    from src.model.flow import flow_losses
    from src.train.checkpoint import snapshot_checkpoint, write_checkpoint
    for extra, opt_kind in (({"dual_stream": True}, "adamw"), ({"repa": True, "repa_block": 1, "repa_dim": 16}, "muon")):
        c = load_config(tiny=True)
        c["model"].update(text_dim=16, **extra)
        c["train"].update(optimizer=opt_kind, total_steps=2, keep_checkpoints=2)
        net = build_dit(c["model"], repa=bool(extra.get("repa")))
        opt = build_optimizer(net, c["train"], 1e-3, amp=False)
        z = torch.randn(2, 4, 4, 4)
        h = torch.randn(2, 3, 16)
        mask = torch.ones(2, 3, dtype=torch.bool)
        loss, _ = flow_losses(net, z, h, mask)
        loss.backward()
        unused = [n for n, p in net.named_parameters() if p.grad is None]
        assert unused == [], f"{extra} had unused params: {unused}"
        opt.step()
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        snap = snapshot_checkpoint(c, net, net, opt, scaler, {"attempts": 1, "noise_schema": 1, "horizon": 2}, step=1, data_pos=2, manifest_hash="mh")
        tdir = tmp_path / f"ckpt_{opt_kind}"
        write_checkpoint(c, tdir, snap)
        net2 = build_dit(c["model"], repa=bool(extra.get("repa")))
        opt2 = build_optimizer(net2, c["train"], 1e-3, amp=False)
        assert load_checkpoint(c, tdir, net2, net2, opt2, scaler, "mh")["step"] == 1


def test_dino_uint8_auth_detail_and_config_guards(tmp_path):
    from src.config import validate_config
    from src.model.dino import TinyDINOv2
    c = load_config(tiny=True)
    dino = TinyDINOv2(c)
    x_u8 = torch.ones((1, 3, 32, 32), dtype=torch.uint8)
    patches, _ = dino.extract(x_u8)
    assert patches.max().item() < 0.02

    with pytest.raises(ValueError, match="optimizer_cpu"):
        bad = load_config(tiny=True)
        bad["train"].update(optimizer="muon", optimizer_cpu=True)
        validate_config(bad)
    with pytest.raises(ValueError, match="repa_block"):
        bad = load_config(tiny=True)
        bad["model"]["repa_block"] = 99
        validate_config(bad)
    with pytest.raises(ValueError, match="dino.dim"):
        bad = load_config(tiny=True)
        bad["train"]["repa_weight"] = 0.5
        bad["dino"]["dim"] = 999
        validate_config(bad)
    with pytest.raises(ValueError, match="weight_decay"):
        bad = load_config(tiny=True)
        bad["train"]["weight_decay"] = -0.1
        validate_config(bad)

    with TestClient(create_app(load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path / "s")}}), "tok")) as cl:
        r = cl.get("/api/status")
        assert r.status_code == 401 and "detail" in r.json() and "error" in r.json()


def test_nan_reload_with_cycles_extended_horizon_and_ema_fast(tmp_path):
    inputs = _make_dataset(tmp_path, n=12)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    # Force total_steps < cycles * steps_per_cycle so horizon exceeds train.total_steps.
    c["train"].update(
        cycles=3, total_steps=2, eval_every_cycles=1, dual_ema=True,
        checkpoint_every=2, eval_every=100, score_every=100, kid_every=0, log_every=2,
    )
    data_dir = tmp_path / "s" / "data"
    train_dir = tmp_path / "s" / "train"
    coordinate(c, [str(inputs)], data_dir)
    run_worker(c, data_dir)
    verify_run(c, data_dir)
    injected = [0]

    def inject(step, _net, _opt, loss):
        if step >= 2 and injected[0] < 10:
            injected[0] += 1
            loss.fill_(float("nan"))

    res = train_loop(c, data_dir, train_dir, _step_hook=inject)
    assert res["status"] == "finished" and res["cycle"] == 3 and injected[0] == 10
    assert read_json(train_dir / "stats.json")["lr"] > 0


def test_nn4_production_geometry_and_weight_count():
    from src.config import image_wh, latent_hw, legacy_model, load_config
    from src.model.architectures import UMemDiT
    from src.model.dit import build_dit, count_parameters

    cfg = load_config()
    assert cfg["train"]["cycles"] == 150 and cfg["train"]["grad_accum"] == 1
    assert image_wh(cfg) == (640, 360)
    assert latent_hw(cfg["model"]) == (45, 80)
    with torch.device("meta"):
        net = build_dit(cfg["model"])
    assert isinstance(net, UMemDiT)
    assert count_parameters(net) == 200_482_630
    legacy = legacy_model(cfg["model"])
    assert latent_hw(legacy) == (45, 45)
    assert "architecture" not in legacy


def test_paired_training_uses_shared_noise_and_one_gradient():
    from src.model.flow import flow_losses

    captured = []
    class SingleForward(torch.nn.Module):
        def forward(self, x, t, hidden, mask):
            captured.append((x.detach(), t.detach()))
            return x * weight

    weight = torch.tensor(0.25, requires_grad=True)
    hidden = torch.tensor([[[1., 0.], [0., 0.]], [[1., 0.3], [0., 0.]], [[0., 0.], [0., 0.]]])
    mask = torch.tensor([[True, True], [True, True], [True, False]])
    z = torch.randn(3, 4, 8, 8)
    noise = torch.randn_like(z)
    loss, parts = flow_losses(SingleForward(), z, hidden, mask, t=torch.tensor([0.5, 0.6, 0.7]),
                              noise=noise, caption_delta_weight=0.05)
    assert len(captured) == 1 and parts["paired_images"].item() == 2
    x, t = captured[0]
    assert t.tolist()[:2] == [0.5, 0.5]
    torch.testing.assert_close(x[1], (z[1] + noise[0]) / 2)
    torch.testing.assert_close(x[2], 0.3 * z[2] + 0.7 * noise[2])
    loss.backward()
    assert torch.isfinite(weight.grad)
