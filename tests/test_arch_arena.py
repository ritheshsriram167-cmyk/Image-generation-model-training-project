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


def test_arena_preset_api_and_ui(tmp_path: Path):
    assert "arch_arena" in PRESETS
    opts = options_from_preset("arch_arena", {"arena_scale": "medium", "arena_minutes": 6, "arena_photos": 4, "arena_steps": 8})
    assert opts.arena_scale == "medium" and opts.arena_photos == 4 and opts.arena_steps == 8
    assert len(build_arena_cases(opts.arena_archs, [1, 2, 4])) == 12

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
        assert "NN4 U-MemDiT" in home.text
        # Requires a real dataset + CUDA GPU
        assert client.post("/api/diagnostics/start", json={"preset": "arch_arena"}).status_code == 409
        assert client.post("/api/diagnostics/start", json={"preset": "arch_arena", "arena_scale": "huge"}).status_code == 422
        assert client.post("/api/diagnostics/start", json={"preset": "arch_arena", "arena_archs": []}).status_code == 422
