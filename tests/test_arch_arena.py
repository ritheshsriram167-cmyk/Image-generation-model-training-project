"""CPU/meta verification tests for the 360p Neural Network Arena (NN1-NN4, <= 5.0 GB cap)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.config import load_config
from src.model.arch_sim import run_tiny_cpu_smoke, simulate_blueprints
from src.model.architectures import (
    ARCH_ORDER,
    FIVE_GB_BYTES,
    SCALE_ORDER,
    build_architecture,
    model_size_report,
)
from src.model.flow import flow_losses
from src.server.api import create_app
from src.server.auth import COOKIE_NAME
from src.train.arch_arena import (
    _build_contact_sheets,
    _plot_progress,
    _rank_rows,
    arena_summary,
    build_arena_cases,
    generate_scaling_chart,
)
from src.train.system_test import PRESETS, options_from_preset


def test_all_blueprints_fit_under_5gb_fp32_and_stay_balanced():
    rows = simulate_blueprints(SCALE_ORDER, ARCH_ORDER)
    assert len(rows) == 16
    for r in rows:
        assert r["passes_5gb_fp32"] is True, f"{r['scale']} {r['arch_id']} exceeded 5.0 GB FP32: {r['fp32_gb']} GB"
        assert r["fp32_gb"] * 1e9 <= FIVE_GB_BYTES
        assert r["fp16_gb"] < r["fp32_gb"]
        assert r["gflops_360p"] > 0 and r["gflops_480p"] > r["gflops_360p"] and r["gflops_720p"] > r["gflops_480p"]
    # Verify Sana linear attention scales dramatically better than quadratic attention from 360p -> 720p.
    for scale in SCALE_ORDER:
        sub = {r["arch_id"]: r for r in rows if r["scale"] == scale}
        assert sub["nn3_sana"]["scaling_720_vs_360"] < sub["nn1_dit"]["scaling_720_vs_360"]
        params = [sub[a]["params_m"] for a in ARCH_ORDER]
        assert max(params) / min(params) < 1.12, f"Tier {scale} param mismatch: {params}"


def test_tiny_cpu_smoke_sc_hfr_am2_pc_and_odd_360p_shapes():
    res = run_tiny_cpu_smoke()
    assert len(res) == 4
    for row in res:
        assert row["status"] == "PASS"
        assert row["odd_latent_in_out"] == "15x24 -> (15, 24)"
        assert all(math.isfinite(x) for x in row["losses"])


def test_architecture_unique_components_receive_gradients():
    overrides = {
        "nn2_ddt": dict(width=64, enc_depth=3, dec_depth=2, heads=4, patch=2, registers=2),
        "nn3_sana": dict(width=64, depth=3, heads=4, patch=2, registers=2, mlp_ratio=2.0),
        "nn4_umem": dict(width=64, depth=4, heads=4, patch=2, registers=2, mem_slots=8, conv_ch=16, mlp_ratio=2.0),
    }
    g = torch.Generator().manual_seed(7)
    z = torch.randn((2, 4, 15, 24), generator=g)
    h = torch.randn((2, 12, 32), generator=g)
    m = torch.ones((2, 12), dtype=torch.bool)

    # DDT encoder + fresh-latent decoder + cond_gate must all get nonzero gradients (wait: out is zero_init so take 2 steps).
    for aid, ov in overrides.items():
        net = build_architecture(aid, "screen", text_dim=32, latent=15, overrides=ov).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss, _ = flow_losses(net, z, h, m, loss_type="sc_hfr_latent", rng=g)
            loss.backward()
            if _ == 0:
                opt.step()
        if aid == "nn2_ddt":
            assert net.encoder[0].self_attn.qkv.weight.grad is not None
            assert net.cond_gate.grad is not None
            assert net.dec_patches.weight.grad is not None
        elif aid == "nn3_sana":
            assert net.blocks[0].self_attn.qkv.weight.grad is not None
            assert net.blocks[0].ffn.dwconv.weight.grad is not None
        elif aid == "nn4_umem":
            assert net.memory_bank.grad is not None
            assert net.skip_gates[0].grad is not None
            assert net.blocks[1].self_attn.v_res_logit.grad is not None
            assert net.conv_stem[-1].weight.grad is not None
            assert net.conv_head[-1].weight.grad is not None
        sz = model_size_report(net)
        assert sz["passes_5gb_fp32"] is True


def test_arena_charts_ranking_summary_and_contact_sheets(tmp_path: Path):
    blueprints = simulate_blueprints(("screen", "large"), ARCH_ORDER)
    chart_fp = tmp_path / "arena_scaling_5gb.png"
    generate_scaling_chart(blueprints, chart_fp)
    assert chart_fp.is_file() and chart_fp.stat().st_size > 1000

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    for p in (1, 2):
        Image.new("RGB", (64, 36), (30 * p, 90, 150)).save(work / f"arena_target_{p}.png")
    rows = []
    trace = tmp_path / "arena_trace.jsonl"
    with trace.open("w", encoding="utf8") as fh:
        for idx, aid in enumerate(ARCH_ORDER):
            for cnt in (1, 2):
                score = 60.0 + idx * 7.0 - (10.0 if cnt == 2 else 0.0)
                for cyc, ts in ((0, 0.0), (50, 5.0), (100, 10.0)):
                    fh.write(json.dumps({
                        "arch_id": aid, "count": cnt, "train_s": ts, "minimum": min(score, score * (cyc + 10) / 110.0)
                    }) + "\n")
                for p in range(1, cnt + 1):
                    Image.new("RGB", (64, 36), (50 + idx * 40, 100, 120)).save(out_dir / f"arena_{aid}_{cnt}x360_{p}.png")
                rows.append({
                    "id": f"{aid}_{cnt}x360", "arch_id": aid, "code": f"NN{idx+1}", "label": aid,
                    "count": cnt, "stop": "limit", "params_m": 30.0, "fp16_mb": 60.0, "fp32_mb": 120.0,
                    "fp32_gb": 0.12, "cycles": 100, "train_s": 10.0, "mean_cycle_ms": 100.0, "cycles_per_s": 10.0,
                    "peak_gib": 2.5, "gpu_pct": 85.0,
                    "best": {"minimum": score, "mean": score + 2.0, "cqi": [score] * cnt, "sharpness_pct": [95.0] * cnt, "cycles": 100},
                    "sweep": [{"steps": 8, "minimum": score}],
                    "alternate_seed": {"minimum": score - 1.5},
                })
    runner = SimpleNamespace(out_dir=out_dir, charts_saved=[])
    _plot_progress(runner, trace)
    _build_contact_sheets(runner, work, rows, [1, 2], list(ARCH_ORDER))
    assert "arena_progress.png" in runner.charts_saved
    assert "arena_paired_1x360.png" in runner.charts_saved
    assert "arena_paired_2x360.png" in runner.charts_saved

    ranking = _rank_rows(rows, [1, 2])
    assert ranking["winner"]["arch_id"] == "nn4_umem"
    md = "\n".join(arena_summary({
        "gpu": "Tesla T4", "scale": "screen", "resolution": "640x360", "eval_steps": 8,
        "every": 50, "limit_s": 240, "continue": True, "rows": rows, "ranking": ranking, "simulation": blueprints,
    }))
    assert "Overall Winner Leaderboard" in md
    assert "5.0 GB Cap" in md


def test_arena_4_5_6_10_progression_and_plateau_past_90():
    from src.train.arch_arena import photo_counts_for
    from src.train.arch_arena_worker import eval_arena_stop

    assert photo_counts_for(2) == [1, 2]
    assert photo_counts_for(4) == [1, 2, 4]
    assert photo_counts_for(10) == [4, 5, 6, 10]
    cases = build_arena_cases(("nn1_dit", "nn4_umem"), photo_counts_for(10))
    assert [c["count"] for c in cases] == [4, 5, 6, 10, 4, 5, 6, 10]
    assert [c["id"] for c in cases[:4]] == ["nn1_dit_4x360", "nn1_dit_5x360", "nn1_dit_6x360", "nn1_dit_10x360"]

    # In until_plateau=True mode, crossing 90% MUST NOT stop early — keeps climbing until 5 stale checks!
    stale, stop = eval_arena_stop(90.5, 89.0, 4, step=100, min_cycles=0, timed_out=False, until_plateau=True)
    assert (stale, stop) == (0, None)
    stale, stop = eval_arena_stop(92.15, 90.5, stale, step=200, min_cycles=0, timed_out=False, until_plateau=True)
    assert (stale, stop) == (0, None)
    for n, val in enumerate([92.15, 92.00, 92.154, 91.90, 92.15], 1):
        stale, stop = eval_arena_stop(val, 92.15, stale, step=200 + n * 100, min_cycles=0, timed_out=False, until_plateau=True)
        assert (stale, stop) == (n, "plateau" if n == 5 else None)
    # In until_plateau=False mode, 90% stops immediately.
    assert eval_arena_stop(90.0, 88.0, 0, step=100, min_cycles=0, timed_out=False, until_plateau=False) == (0, "target")

    # Ranking must handle [4, 5, 6, 10] cleanly (using 4 as first stage, 10 as max stage).
    rows = [
        {"id": "nn1_dit_4x360", "arch_id": "nn1_dit", "code": "NN1", "label": "T4-DiT", "count": 4, "stop": "plateau",
         "params_m": 29.8, "fp32_gb": 0.12, "cycles_per_s": 5.0, "peak_gib": 3.0,
         "best": {"minimum": 70.0, "mean": 75.0, "cqi": [70.0] * 4}},
        {"id": "nn1_dit_10x360", "arch_id": "nn1_dit", "code": "NN1", "label": "T4-DiT", "count": 10, "stop": "plateau",
         "params_m": 29.8, "fp32_gb": 0.12, "cycles_per_s": 2.5, "peak_gib": 5.0,
         "best": {"minimum": 55.0, "mean": 62.0, "cqi": [55.0] * 10}, "alternate_seed": {"minimum": 52.0}},
    ]
    rk = _rank_rows(rows, [4, 5, 6, 10])
    w = rk["winner"]
    assert w["first_count"] == 4 and w["max_count"] == 10
    assert w["composite_score"] == round(0.50 * 55.0 + 0.25 * 52.0 + 0.25 * 70.0, 2)


def test_arena_run_stage_end_to_end_no_duplicate_keys_and_grad_ckpt(tmp_path: Path, monkeypatch):
    """Regression test for TypeError: dict() got multiple values for keyword argument 'code',
    plus grad_checkpointing=True forward/backward verification across NN1-NN4."""
    from src.train import arch_arena_worker
    from src.train.arch_arena_worker import _run_stage

    for name in ("reset_peak_memory_stats", "synchronize", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(arch_arena_worker, "DEVICE", torch.device("cpu"))

    # 1. Run real _run_stage() with real spec from build_arena_cases() (which contains 'code' & 'label'!).
    cases = build_arena_cases(("nn1_dit", "nn4_umem"), [4])
    spec = cases[0]
    assert "code" in spec and "label" in spec
    statuses = []
    tiny_net = torch.nn.Linear(2, 2)

    class _FakeStage:
        def __init__(self):
            self.cfg = {"every": 2, "limit_s": 0, "min_cycles": 0, "until_plateau": True}
            self.arch_id = spec["arch_id"]
            self.scale = "screen"
            self.seed = 42
            self.train_count = spec["count"]
            self.default_steps = 8
            self.use_grad_ckpt = False
            self.offload_cpu = False
            self.micro_bs = 4
            self.parent_loaded = False
            self.size_info = model_size_report(tiny_net)
            self.ema = tiny_net
            self.step = 0
            self.elapsed = 0.0
            self.skipped = 0
            self.last_loss = torch.tensor(0.5)
            self.fixed_noise = torch.zeros((4, 4, 8, 8))
            self._scores = [10.0, 45.0, 91.0, 91.0, 91.0, 91.0, 91.0, 91.0]
            self._i = 0

        def update(self, _elapsed):
            self.step += 1
            self.elapsed += 0.1

        def score(self, steps=None):
            st = int(steps or self.default_steps)
            val = self._scores[min(self._i, len(self._scores) - 1)]
            if steps is None:
                self._i += 1
            rec = {
                "steps": st, "cqi": [val] * self.train_count, "minimum": val,
                "mean": val, "sharpness_pct": [95.0] * self.train_count, "ms_image": 5.0,
            }
            return rec, [Image.new("RGB", (32, 18)) for _ in range(self.train_count)]

    stage = _FakeStage()
    out_state = _run_stage(stage, spec, tmp_path, lambda phase, **fields: statuses.append({"phase": phase, **fields}))
    assert out_state is not None
    row = json.loads((tmp_path / f"row_{spec['id']}.json").read_text(encoding="utf8"))
    assert row["code"] == "NN1"
    assert row["label"] == "Standard T4-DiT"
    assert row["stop"] == "plateau"
    assert row["best"]["minimum"] == 91.0
    assert "90" in row["milestones"]
    assert [s["steps"] for s in row["sweep"]] == [4, 8, 16]
    assert row["alternate_seed"]["seed"] == 42 + 1702
    assert (tmp_path / f"arena_{spec['id']}_4.png").is_file()
    assert (tmp_path / "arena_trace.jsonl").is_file()

    # 2. Verify all 4 architectures run forward+backward cleanly with grad_checkpointing=True.
    overrides = {
        "nn1_dit": dict(width=64, depth=4, heads=4, patch=2, registers=2),
        "nn2_ddt": dict(width=64, enc_depth=3, dec_depth=2, heads=4, patch=2, registers=2),
        "nn3_sana": dict(width=64, depth=4, heads=4, patch=2, registers=2, mlp_ratio=2.0),
        "nn4_umem": dict(width=64, depth=4, heads=4, patch=2, registers=2, mem_slots=8, conv_ch=16, mlp_ratio=2.0),
    }
    g = torch.Generator().manual_seed(11)
    z = torch.randn((2, 4, 15, 24), generator=g)
    h = torch.randn((2, 12, 32), generator=g)
    m = torch.ones((2, 12), dtype=torch.bool)
    for aid, ov in overrides.items():
        net = build_architecture(aid, "screen", text_dim=32, latent=15, overrides=ov).train()
        net.grad_checkpointing = True
        loss, _ = flow_losses(net, z, h, m, loss_type="sc_hfr_latent", rng=g)
        assert torch.isfinite(loss), f"{aid} grad_ckpt loss non-finite"
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()), f"{aid} grad_ckpt non-finite grad"


def test_max_cycles_force_stop_and_advance_in_arena_and_fidelity(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from src.train import arch_arena_worker
    from src.train.arch_arena_worker import DEFAULT_MAX_CYCLES, _run_stage, eval_arena_stop
    from src.train.fidelity_trial import MAX_CYCLES, _CheckpointLog, _cases, check_progress

    assert DEFAULT_MAX_CYCLES == 10_000
    assert MAX_CYCLES == 10_000
    # Even if accuracy is still improving, hitting 10,000 cycles force-stops cleanly.
    assert eval_arena_stop(85.0, 80.0, 0, step=9999, min_cycles=0, timed_out=False, until_plateau=True) == (0, None)
    assert eval_arena_stop(85.5, 85.0, 0, step=10_000, min_cycles=0, timed_out=False, until_plateau=True) == (0, "max_cycles")
    assert check_progress(85.0, 80.0, 0, timed_out=False, cycles=9999) == (0, None)
    assert check_progress(85.5, 85.0, 0, timed_out=False, cycles=10_000) == (0, "max_cycles")

    # Fidelity supervisor _CheckpointLog independently writes max_cycles marker if a worker passes 10,000.
    f_cases = _cases(False)
    logger = _CheckpointLog(f_cases)
    trace = tmp_path / "fidelity_trace.jsonl"
    trace.write_text(json.dumps({**f_cases[0], "cycles": 10_050, "minimum": 82.0}) + "\n", encoding="utf8")
    logger.collect(SimpleNamespace(log=lambda _m: None), tmp_path, {})
    marker = tmp_path / f"advance_{f_cases[0]['id']}.json"
    assert json.loads(marker.read_text(encoding="utf8")) == {"reason": "max_cycles", "cycles": 10_050}

    # Arena _run_stage inner loop stops strictly at max_cycles and returns best_state for next stage.
    for name in ("reset_peak_memory_stats", "synchronize", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(arch_arena_worker, "DEVICE", torch.device("cpu"))
    spec = build_arena_cases(("nn1_dit",), [2])[0]
    tiny_net = torch.nn.Linear(2, 2)

    class _ClimbingStage:
        def __init__(self):
            self.cfg = {"every": 4, "limit_s": 0, "min_cycles": 0, "max_cycles": 5, "until_plateau": True}
            self.arch_id = spec["arch_id"]
            self.scale = "screen"
            self.seed = 42
            self.train_count = 2
            self.default_steps = 8
            self.use_grad_ckpt = False
            self.offload_cpu = False
            self.micro_bs = 2
            self.parent_loaded = False
            self.size_info = model_size_report(tiny_net)
            self.ema = tiny_net
            self.step = 0
            self.elapsed = 0.0
            self.skipped = 0
            self.last_loss = torch.tensor(0.2)
            self.fixed_noise = torch.zeros((2, 4, 8, 8))

        def update(self, _elapsed):
            self.step += 1
            self.elapsed += 0.05

        def score(self, steps=None):
            val = min(99.0, 20.0 + self.step * 5.0)
            return (
                {"steps": int(steps or 8), "cqi": [val, val], "minimum": val, "mean": val, "sharpness_pct": [90.0, 90.0], "ms_image": 1.0},
                [Image.new("RGB", (16, 16)), Image.new("RGB", (16, 16))],
            )

    out_dir = tmp_path / "arena_cap"
    out_dir.mkdir()
    st = _ClimbingStage()
    parent_state = _run_stage(st, spec, out_dir, lambda *_a, **_k: None)
    assert parent_state is not None
    assert st.step == 5
    row = json.loads((out_dir / f"row_{spec['id']}.json").read_text(encoding="utf8"))
    assert row["stop"] == "max_cycles" and row["cycles"] == 5 and row["best"]["minimum"] == 45.0


def test_arena_preset_api_and_ui(tmp_path: Path):
    assert "arch_arena" in PRESETS
    opts = options_from_preset("arch_arena", {"arena_scale": "medium", "arena_minutes": 0, "arena_photos": 10, "arena_every": 100, "arena_steps": 8, "arena_until_plateau": True})
    assert opts.arena_scale == "medium" and opts.arena_minutes == 0 and opts.arena_photos == 10 and opts.arena_until_plateau is True
    assert len(build_arena_cases(opts.arena_archs, [4, 5, 6, 10])) == 16

    cfg = load_config(tiny=True)
    cfg["storage"].update(scratch_dir=str(tmp_path / "scratch"), output_dir=str(tmp_path / "out"), backup="none")
    tok = "test-arena-tok"
    app = create_app(cfg, tok)
    with TestClient(app) as client:
        client.cookies.set(COOKIE_NAME, tok)
        home = client.get("/")
        assert home.status_code == 200
        assert 'data-preset="arch_arena"' in home.text
        assert 'id="arenaOptions"' in home.text
        assert 'id="arenaResult"' in home.text
        assert 'id="arenaUntilPlateau"' in home.text
        assert "4 → 5 → 6 → 10" in home.text
        assert "NN4 U-MemDiT" in home.text
        # Requires a real dataset + CUDA GPU
        assert client.post("/api/diagnostics/start", json={"preset": "arch_arena", "arena_photos": 10, "arena_minutes": 0}).status_code == 409
        assert client.post("/api/diagnostics/start", json={"preset": "arch_arena", "arena_scale": "huge"}).status_code == 422
        assert client.post("/api/diagnostics/start", json={"preset": "arch_arena", "arena_photos": 7}).status_code == 422
        assert client.post("/api/diagnostics/start", json={"preset": "arch_arena", "arena_archs": []}).status_code == 422


def test_backward_pass_test_preset_modes_and_stop_rule(tmp_path: Path, monkeypatch):
    import torch
    from src.train import arch_arena_worker
    from src.train.arch_arena import arena_summary, build_backward_cases, _rank_backward_rows
    from src.train.arch_arena_worker import ArenaStage, eval_arena_stop
    from src.train.system_test import PRESETS, options_from_preset

    assert "backward_test" in PRESETS
    assert options_from_preset("backward_test").bw_mode == "repeat_graph"
    opts = options_from_preset("backward_test", {"bw_passes": 10, "bw_mode": "accum_fresh_noise", "bw_target_cqi": 70})
    assert opts.bw_passes == 10 and opts.bw_mode == "accum_fresh_noise" and opts.bw_target_cqi == 70.0 and opts.bw_photos == 10
    cases = build_backward_cases("nn1_dit", 10, "accum_fresh_noise", photos=10)
    assert [c["backward_passes"] for c in cases] == [1, 10]
    assert [c["code"] for c in cases] == ["B1", "B10"]

    # target_cqi=70 stops immediately at 70%, or falls back to plateau when SD-VAE caps < 70%
    assert eval_arena_stop(70.0, 68.5, 0, step=100, min_cycles=0, timed_out=False, until_plateau=False, target_cqi=70.0) == (0, "target")
    assert eval_arena_stop(68.98, 68.98, 4, step=500, min_cycles=0, timed_out=False, until_plateau=False, target_cqi=70.0) == (5, "plateau")
    assert eval_arena_stop(65.0, 64.0, 0, step=5000, min_cycles=0, timed_out=False, until_plateau=False, target_cqi=70.0, max_cycles=5000) == (0, "max_cycles")

    # CPU micro-verify ArenaStage update counters & math across baseline (1x), repeat_same_noise (3x), accum_fresh_noise (3x), inner_steps (3x)
    monkeypatch.setattr(arch_arena_worker, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _DummyScaler:
        def __init__(self, _device="cuda", init_scale=1024.0, *_a, **_kw):
            self._s = float(init_scale)
        def scale(self, loss):
            return loss
        def unscale_(self, opt):
            pass
        def step(self, opt):
            opt.step()
        def update(self):
            pass
        def get_scale(self):
            return self._s

    class _TinyFlowNet(torch.nn.Module):
        def __init__(self, text_dim):
            super().__init__()
            self.conv = torch.nn.Conv2d(4, 4, 1)
            self.t_proj = torch.nn.Linear(1, 4)
            self.c_proj = torch.nn.Linear(text_dim, 4)
            self.grad_checkpointing = False
        def forward(self, z, t, h, mask=None, **_kw):
            return self.conv(z) + self.t_proj(t[:, None])[:, :, None, None] + self.c_proj(h.mean(1))[:, :, None, None]

    real_adamw = torch.optim.AdamW
    monkeypatch.setattr(torch.amp, "GradScaler", _DummyScaler)
    monkeypatch.setattr(torch.optim, "AdamW", lambda params, lr=1e-4, weight_decay=0.01, **_kw: real_adamw(params, lr=lr, weight_decay=weight_decay))
    monkeypatch.setattr(arch_arena_worker, "build_architecture", lambda arch_id, scale, text_dim, latent: _TinyFlowNet(text_dim))

    real_autocast = torch.autocast
    monkeypatch.setattr(torch, "autocast", lambda device_type, dtype=None, enabled=True: real_autocast("cpu", enabled=False))

    def _make_stage(k_passes, mode):
        cfg = {
            "seed": 42, "scale": "screen", "eval_steps": 4, "schedule_seconds": 600,
            "paired_every": 4, "schedule": dict(lr_schedule="wsd", total_steps=1000, warmup_steps=5, lr=1e-3, final_lr=1e-5),
            "backward_passes": k_passes, "backward_mode": mode,
        }
        cache = {
            "h": torch.randn(3, 4, 8),
            "mask": torch.ones(3, 4, dtype=torch.bool),
            "latents": torch.randn(2, 4, 4, 4),
            "target": torch.randint(0, 255, (2, 3, 32, 32), dtype=torch.uint8),
            "offset": 0,
            "vae": None,
        }
        spec = {"id": f"t_{k_passes}_{mode}", "arch_id": "nn1_dit", "count": 2, "backward_passes": k_passes, "backward_mode": mode}
        st = object.__new__(ArenaStage)
        st.cfg = cfg; st.spec = spec; st.arch_id = "nn1_dit"; st.scale = "screen"; st.seed = 42
        st.train_count = 2; st.default_steps = 4; st.end = 600.0
        st.backward_passes = k_passes; st.backward_mode = "baseline" if k_passes == 1 else mode
        st.use_grad_ckpt = False; st.offload_cpu = False; st.micro_bs = 2; st.sample_chunk = 2
        st.h = cache["h"]; st.mask = cache["mask"]; st.latents = cache["latents"]; st.target = cache["target"]
        st.offset = 0; st.vae = None; st.text_dim = 8; st.lat_h = 4
        st.fixed_noise = torch.randn(2, 4, 4, 4); st.parent_loaded = False; st._parent_ref = None
        st._init_model(None)
        return st

    s1 = _make_stage(1, "baseline")
    s1.update(0.0)
    assert s1.step == 1 and s1.opt_steps == 1 and s1.total_backward_passes == 1 and s1.img_passes == 2

    assert (s1.loss_evaluations, s1.backward_calls, s1.counter_error()) == (1, 1, None)

    # Count real tensor gradients and forward calls independently of the report.
    sg = _make_stage(10, "repeat_graph")
    forwards, gradients = [], []
    sg.net.register_forward_hook(lambda *_: forwards.append(1))
    sg.net.conv.weight.register_hook(lambda grad: gradients.append(grad.detach().clone()))
    sg.update(0.0)
    assert (len(forwards), len(gradients), sg.opt_steps) == (1, 10, 1)
    assert sg.loss_evaluations == 1 and sg.backward_calls == sg.accepted_passes == 10
    assert sg.counter_error() is None
    sg.backward_calls -= 1
    assert "backward_calls" in sg.counter_error()

    # The correction term shares each graph even on a microbatched correction cycle.
    split = _make_stage(3, "repeat_graph")
    split.micro_bs = 1
    split.opt_steps = 17
    split.update(0.0)
    assert (split.loss_evaluations, split.backward_calls, split.opt_steps) == (2, 6, 18)

    sr = _make_stage(3, "repeat_same_noise")
    sr.update(0.0)
    assert sr.step == 1 and sr.opt_steps == 1 and sr.total_backward_passes == 3 and sr.img_passes == 6

    sa = _make_stage(3, "accum_fresh_noise")
    sa.update(0.0)
    assert sa.step == 1 and sa.opt_steps == 1 and sa.total_backward_passes == 3 and sa.img_passes == 6

    si = _make_stage(3, "inner_steps")
    si.update(0.0)
    assert si.step == 1 and si.opt_steps == 3 and si.total_backward_passes == 3 and si.img_passes == 6

    for st in (sr, sa, si):
        assert st.loss_evaluations == st.backward_calls == 3 and st.counter_error() is None
    assert si._schedule_progress(0.0, 300) == s1._schedule_progress(0.0, 100)

    # A skipped second update retries that update, preserving the first one.
    retry = _make_stage(3, "inner_steps")
    finish = retry._finish_opt_step
    def skip_once(alpha, **kwargs):
        if retry.opt_steps == 1 and not retry.skipped:
            retry.cal.discard_pending()
            retry.skipped += 1
            return False
        return finish(alpha, **kwargs)
    monkeypatch.setattr(retry, "_finish_opt_step", skip_once)
    retry.update(0.0)
    assert (retry.step, retry.opt_steps, retry.backward_calls, retry.skipped) == (1, 3, 4, 1)
    assert retry.accepted_passes == 3 and retry.counter_error() is None

    # Check repeat_same_noise produces the exact same gradient as 1x on the same noise!
    sa1 = _make_stage(1, "baseline")
    sa3 = _make_stage(3, "repeat_same_noise")
    sa3.net.load_state_dict(sa1.net.state_dict())
    z_a, h_a, m_a, d_a = sa1._batch(pass_idx=0, force_noise=True)
    sa1.opt.zero_grad(set_to_none=True)
    sa1._single_backward(z_a, h_a, m_a, d_a, scale_div=1.0, progress=0.0, alpha=0.0, do_sc=False)
    g1 = sa1.net.conv.weight.grad.detach().clone()
    sa3.opt.zero_grad(set_to_none=True)
    for _ in range(3):
        sa3._single_backward(z_a, h_a, m_a, d_a, scale_div=3.0, progress=0.0, alpha=0.0, do_sc=False)
    g3 = sa3.net.conv.weight.grad.detach().clone()
    assert torch.allclose(g1, g3, atol=1e-5, rtol=1e-4)
    sa1.opt.zero_grad(set_to_none=True)
    sa1._single_backward(z_a, h_a, m_a, d_a, scale_div=3.0, progress=0.0, alpha=0.0, do_sc=False, repeats=3)
    assert torch.allclose(g1, sa1.net.conv.weight.grad, atol=1e-5, rtol=1e-4)

    # Verify summary Markdown & ranking
    rows = [
        {"id": "nn1_dit_b1_10x360", "arch_id": "nn1_dit", "code": "B1", "label": "1x Baseline", "count": 10,
         "backward_passes": 1, "backward_mode": "baseline", "stop": "target", "cycles": 400, "total_backward_passes": 400,
         "opt_steps": 400, "train_s": 120.0, "mean_cycle_ms": 300.0, "mean_pass_ms": 300.0,
         "params_m": 29.79, "fp32_gb": 0.119, "peak_gib": 4.2, "gpu_pct": 96.0, "cycles_per_s": 3.33,
         "best": {"minimum": 70.1, "mean": 82.0}, "milestones": {"70_min": {"cycles": 400, "train_s": 120.0}}},
        {"id": "nn1_dit_b10_10x360", "arch_id": "nn1_dit", "code": "B10", "label": "10x Accum", "count": 10,
         "backward_passes": 10, "backward_mode": "accum_fresh_noise", "stop": "target", "cycles": 300, "total_backward_passes": 3000,
         "opt_steps": 300, "train_s": 900.0, "mean_cycle_ms": 3000.0, "mean_pass_ms": 300.0,
         "params_m": 29.79, "fp32_gb": 0.119, "peak_gib": 4.2, "gpu_pct": 98.0, "cycles_per_s": 0.33,
         "best": {"minimum": 70.3, "mean": 82.5}, "milestones": {"70_min": {"cycles": 300, "train_s": 900.0}}},
    ]
    rk = _rank_backward_rows(rows, 70.0)
    assert rk["winner"]["code"] == "B1"
    assert _rank_backward_rows(rows[:1], 70.0)["winner"] is None
    assert _rank_backward_rows([rows[0], dict(rows[1], counter_error="bad counts")], 70.0)["winner"] is None
    assert _rank_backward_rows([rows[0], dict(rows[1], stop="manual")], 70.0)["winner"] is None
    md = "\n".join(arena_summary({
        "mode": "backward_test", "gpu": "Tesla T4", "archs": ["nn1_dit"], "scale": "screen",
        "resolution": "640x360", "photo_counts": [10], "backward_passes": 10, "backward_mode": "accum_fresh_noise",
        "target_cqi": 70.0, "every": 50, "max_cycles": 5000, "rows": rows, "inputs": {"vae_cqi": [65.0], "fitted_cqi": [68.98]},
    }))
    assert "SD-VAE Ceiling Note" in md
    assert "Total Bwd Passes" in md and "Backward calls" in md
    assert "B1" in md and "B10" in md


def test_ddt_fixes_muon_routing_and_sana_dhead():
    from src.model.arch_sim import estimate_gflops
    from src.model.architectures import DDTModel
    from src.train.optim import _split_muon_params

    net = DDTModel(width=32, enc_depth=2, dec_depth=2, heads=4, patch=2, text_dim=16, latent=4, registers=4)
    assert torch.allclose(net.cond_gate, torch.ones_like(net.cond_gate))
    assert torch.count_nonzero(net.dec_time_gate[-1].weight).item() == 0
    assert torch.count_nonzero(net.dec_time_gate[-1].bias).item() == 0

    muon_params, adam_params = _split_muon_params(net)
    assert len(muon_params) > 0, "NN2 encoder/decoder matrices must route to Muon"
    assert len(adam_params) > 0

    # Verify odd-latent forward pass works cleanly with replicate padding and registers preserved.
    z = torch.randn(2, 4, 5, 7)
    t = torch.tensor([0.2, 0.7])
    h = torch.randn(2, 4, 16)
    m = torch.ones(2, 4, dtype=torch.bool)
    out = net(z, t, h, m)
    assert out.shape == z.shape and torch.isfinite(out).all()

    g4 = estimate_gflops("nn3_sana", {"width": 384, "depth": 8, "heads": 4, "patch": 2}, (45, 80))
    g8 = estimate_gflops("nn3_sana", {"width": 384, "depth": 8, "heads": 8, "patch": 2}, (45, 80))
    assert g4 > g8, f"Expected NN3 GFLOPs with heads=4 ({g4}) > heads=8 ({g8}) when d_head=width/heads"


def test_dual_t4_ranking_chains_and_fidelity_trace_slots(tmp_path: Path):
    from types import SimpleNamespace
    from src.train.arch_arena import _group_chains, _rank_backward_rows, _rank_rows, build_arena_cases, build_backward_cases
    from src.train.fidelity_trial import _CheckpointLog, _cases

    # 1. Incomplete NN2 (missing 10x360) must NOT disguise 4x360 as 10x360.
    rows = [
        {
            "id": "nn1_dit_4x360", "arch_id": "nn1_dit", "count": 4, "params_m": 29.8, "fp32_gb": 0.12,
            "peak_gib": 4.0, "cycles_per_s": 4.0, "best": {"minimum": 60.0, "mean": 70.0},
            "alternate_seed": {"minimum": 58.0},
        },
        {
            "id": "nn1_dit_10x360", "arch_id": "nn1_dit", "count": 10, "params_m": 29.8, "fp32_gb": 0.12,
            "peak_gib": 4.2, "cycles_per_s": 3.0, "best": {"minimum": 55.0, "mean": 68.0},
            "alternate_seed": {"minimum": 53.0},
        },
        {
            "id": "nn2_ddt_4x360", "arch_id": "nn2_ddt", "count": 4, "params_m": 30.0, "fp32_gb": 0.12,
            "peak_gib": 4.0, "cycles_per_s": 2.0, "best": {"minimum": 88.0, "mean": 92.0},
        },
    ]
    rk = _rank_rows(rows, [4, 10])
    by_id = {x["arch_id"]: x for x in rk["leaderboard"]}
    assert by_id["nn1_dit"]["incomplete"] is False
    assert by_id["nn2_ddt"]["incomplete"] is True
    assert by_id["nn2_ddt"]["cqi_multi_min"] is None
    assert rk["winner"]["arch_id"] == "nn1_dit"

    # 2. _rank_backward_rows must NOT fall back to 70_min when target_cqi=80.0.
    bw_rows = [
        {
            "id": "nn1_dit_b1_10x360", "arch_id": "nn1_dit", "code": "B1", "label": "1x",
            "count": 10, "backward_passes": 1, "backward_mode": "baseline", "stop": "plateau",
            "cycles": 400, "train_s": 100.0, "best": {"minimum": 74.0, "mean": 82.0},
            "milestones": {"70_min": {"cycles": 250, "train_s": 60.0}},
        },
    ]
    brk = _rank_backward_rows(bw_rows, 80.0)
    assert brk["leaderboard"][0]["hit_target"] is False
    assert brk["leaderboard"][0]["target_train_s"] is None

    # 3. _group_chains splits backward_test into independent single-case chains for dual-T4.
    bw_cases = build_backward_cases("nn1_dit", 10, "accum_fresh_noise", photos=10)
    bw_chains = _group_chains(bw_cases, mode="backward_test", continue_weights=True)
    assert len(bw_chains) == 2 and all(len(ch) == 1 for ch in bw_chains)
    ar_cases = build_arena_cases(("nn1_dit", "nn2_ddt"), [4, 10])
    ar_chains = _group_chains(ar_cases, mode="arch_arena", continue_weights=True)
    assert len(ar_chains) == 2 and all(len(ch) == 2 for ch in ar_chains)

    # 4. _CheckpointLog tails fidelity_trace_0.jsonl & fidelity_trace_1.jsonl independently.
    f_cases = _cases(False)
    c0, c1 = f_cases[0], f_cases[1]
    (tmp_path / "fidelity_trace_0.jsonl").write_text(
        json.dumps({**c0, "cycles": 50, "minimum": 42.0}) + "\n", encoding="utf8"
    )
    (tmp_path / "fidelity_trace_1.jsonl").write_text(
        json.dumps({**c1, "cycles": 40, "minimum": 51.0}) + "\n", encoding="utf8"
    )
    logger = _CheckpointLog(f_cases)
    rep: dict = {}
    logger.collect(SimpleNamespace(log=lambda _m: None), tmp_path, rep)
    assert rep["recent_checks_by_id"][c0["id"]][-1]["cycles"] == 50
    assert rep["recent_checks_by_id"][c1["id"]][-1]["cycles"] == 40
