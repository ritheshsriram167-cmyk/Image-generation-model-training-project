"""Supervisor, dual-T4 parallel scheduler, charts, contact sheets, and 5 GB blueprint report."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.config import ROOT, read_json, session_budget, worker_env, write_json
from src.data.catalog import allowed_roots, sampled_rows, validate_source
from src.model.arch_sim import format_blueprint_markdown, simulate_blueprints
from src.model.architectures import ARCH_META, ARCH_ORDER, FIVE_GB_BYTES, SCALE_ORDER, TARGET_360P_SIZE
from src.train.diagnostic_pool import (
    ARENA_PROTOCOL, BW_MODES, DEFAULT_MAX_CYCLES, PATIENCE, _discover_gpus, _monitor_all, _write_helper_pid, plan_groups,
)
from src.train.system_test import _kill_proc_quiet, _read_ram_info, scrub_diag

STOP_LABELS = {
    "target": "90% reached",
    "plateau": "No improvement",
    "max_cycles": "Max cycles",
    "limit": "Time budget",
    "manual": "Stopped manually",
    "oom": "VRAM OOM",
}

BACKWARD_MODES = BW_MODES
BACKWARD_MODE_LABELS = {
    "baseline": "1× Baseline",
    "repeat_graph": "One loss, repeated backward",
    "accum_fresh_noise": "Fresh-noise accum",
    "inner_steps": "Separate opt steps",
    "repeat_same_noise": "Repeat same noise",
}


def build_backward_cases(arch_id: str, passes: int, mode: str, photos: int = 10) -> list[dict[str, Any]]:
    if arch_id not in ARCH_META or mode not in BACKWARD_MODES:
        raise ValueError("Unknown architecture or backward comparison mode.")
    if type(passes) is not int or not 2 <= passes <= 32 or type(photos) is not int or not 1 <= photos <= 20:
        raise ValueError("Use 2–32 backward passes and 1–20 photos.")
    aid, k, m = arch_id, passes, mode
    short = ARCH_META[aid]["short"]
    return [
        {
            "id": f"{aid}_b1_{int(photos)}x360",
            "arch_id": aid,
            "code": "B1",
            "label": f"1× Backward ({short} baseline)",
            "short": "1× bwd",
            "color": "#0360c4",
            "count": int(photos),
            "height": 360,
            "backward_passes": 1,
            "backward_mode": "baseline",
        },
        {
            "id": f"{aid}_b{k}_{int(photos)}x360",
            "arch_id": aid,
            "code": f"B{k}",
            "label": f"{k}× Backward ({BACKWARD_MODE_LABELS[m]}, {short})",
            "short": f"{k}× bwd",
            "color": "#d95f02",
            "count": int(photos),
            "height": 360,
            "backward_passes": k,
            "backward_mode": m,
        },
    ]


def _stop_label(stop: str | None, target_cqi: float = 90.0, max_cycles: int | None = None) -> str:
    if stop == "target":
        return f"{float(target_cqi):g}% min reached"
    if stop == "max_cycles" and max_cycles:
        return f"Max cycles ({int(max_cycles):,})"
    return STOP_LABELS.get(stop or "", str(stop or "-"))


def _work_label(row: dict) -> str:
    return (f" · {row.get('loss_evaluations', '-')} losses · {row.get('backward_calls', '-')} backward calls"
            f" · {row.get('opt_steps', '-')} updates · {row.get('skipped', 0)} FP16 retries")


def _rank_backward_rows(rows: list[dict[str, Any]], target_cqi: float) -> dict[str, Any]:
    valid = [r for r in rows if r.get("stop") != "oom"]
    tgt_key = f"{float(target_cqi):g}_min"
    raw_key = f"{float(target_cqi):g}"
    leaderboard = []
    for r in valid:
        ms = r.get("milestones") or {}
        t_rec = ms.get(tgt_key) or ms.get(raw_key)
        t_min = t_rec.get("train_s") if isinstance(t_rec, dict) else None
        hit_target = bool(r.get("stop") == "target" or float((r.get("best") or {}).get("minimum", 0.0)) >= float(target_cqi))
        b = r.get("best") or {}
        alt_obj = r.get("alternate_seed")
        alt_min = round(float(alt_obj["minimum"]), 2) if isinstance(alt_obj, dict) and alt_obj.get("minimum") is not None else None
        leaderboard.append({
            "id": r["id"],
            "arch_id": r["arch_id"],
            "code": r["code"],
            "label": r["label"],
            "backward_passes": int(r.get("backward_passes") or 1),
            "backward_mode": str(r.get("backward_mode") or "baseline"),
            "hit_target": hit_target,
            "target_train_s": round(float(t_min), 2) if t_min is not None else None,
            "cycles": int(r.get("cycles") or 0),
            "total_backward_passes": int(r.get("total_backward_passes") or 0),
            "opt_steps": int(r.get("opt_steps") or 0),
            "loss_evaluations": r.get("loss_evaluations"),
            "backward_calls": r.get("backward_calls"),
            "accepted_passes": r.get("accepted_passes"),
            "train_s": float(r.get("train_s") or 0.0),
            "mean_cycle_ms": r.get("mean_cycle_ms"),
            "mean_pass_ms": r.get("mean_pass_ms"),
            "best_min": float(b.get("minimum") or 0.0),
            "best_mean": float(b.get("mean") or 0.0),
            "peak_gib": float(r.get("peak_gib") or 0.0),
            "params_m": float(r.get("params_m") or 0.0),
            "fp32_gb": float(r.get("fp32_gb") or 0.0),
            "cqi_first": round(float(b.get("minimum") or 0.0), 2),
            "cqi_multi_min": round(float(b.get("minimum") or 0.0), 2),
            "cqi_multi_mean": round(float(b.get("mean") or 0.0), 2),
            "alt_seed_min": alt_min,
            "cycles_per_s": float(r.get("cycles_per_s") or 0.0),
            "composite_score": round(float(b.get("minimum") or 0.0), 2),
        })
    leaderboard.sort(key=lambda x: (
        not x["hit_target"],
        x["target_train_s"] if x["target_train_s"] is not None else float("inf"),
        -x["best_min"],
        x["train_s"],
    ))
    hit_rows = [x for x in leaderboard if x["hit_target"] and x["target_train_s"] is not None]
    hashes = {r.get("initial_hash") for r in valid}
    complete = (len(valid) == 2 and len(hashes) == 1
                and sum(r.get("backward_passes") == 1 for r in valid) == 1
                and not any(r.get("manual_end") or r.get("stop") == "manual" or r.get("counter_error")
                            or r.get("parent_loaded") for r in valid))
    winner = leaderboard[0] if complete else None
    fastest = min(hit_rows, key=lambda x: x["target_train_s"]) if complete and hit_rows else None
    return {"winner": winner, "fastest": fastest, "leaderboard": leaderboard}


def photo_counts_for(arena_photos: int) -> list[int]:
    if int(arena_photos) == 10:
        return [4, 5, 6, 10]
    if int(arena_photos) == 4:
        return [1, 2, 4]
    return [1, 2]


def build_arena_cases(archs: list[str] | tuple[str, ...], photo_counts: list[int] | tuple[int, ...]) -> list[dict[str, Any]]:
    cases = []
    for aid in archs:
        if aid not in ARCH_META:
            continue
        for cnt in photo_counts:
            cases.append({
                "id": f"{aid}_{cnt}x360",
                "arch_id": aid,
                "code": ARCH_META[aid]["code"],
                "label": ARCH_META[aid]["label"],
                "count": int(cnt),
                "height": 360,
            })
    return cases


def _stage_label(spec: dict[str, Any]) -> str:
    return f"{spec.get('code', spec['arch_id'])} {spec.get('label', '')} / {spec['count']}×360p"


def _prepare_candidates(runner, work: Path, seed: int, minimum: int) -> None:
    source = runner.context.get("trial_source")
    if not source:
        raise ValueError("Open Test in the lab and select a scanned dataset.")
    total = int(source["images"])
    if total < minimum:
        raise ValueError(f"Selected dataset needs at least {minimum} images.")
    local_path = validate_source(source["id"], allowed_roots(runner.cfg))
    plan = dict(total=total, count=min(total, 160), sources=[source], seed=seed)
    candidates = [
        [path, member, digest.hex() if digest else None]
        for _, _, path, member, _, digest in sampled_rows(runner.cfg, plan, with_hash=True)
    ]
    random.Random(seed).shuffle(candidates)
    write_json(work / "candidates.json", dict(rows=candidates, root=str(local_path) if local_path is not None else None, hf=None if local_path is not None else source["id"]))


def _launch_worker(
    work: Path,
    gpu: str,
    *,
    slot: int = 0,
    world: int = 1,
    prep_only: bool = False,
    cache_file: Path | None = None,
    task_file: Path | None = None,
    log_path: Path | None = None,
) -> subprocess.Popen:
    env = worker_env(world=max(1, world))
    for key in (
        "KAGGLE_USER_SECRETS_TOKEN", "KAGGLE_IAP_TOKEN", "LAB_SECRET_SNAPSHOT",
        "LAB_NOTEBOOK_SECRET_FD", "RANK", "LOCAL_RANK", "WORLD_SIZE",
    ):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-m", "src.train.arch_arena_worker", str(work), "--slot", str(slot)]
    if prep_only:
        cmd.append("--prep-only")
    if cache_file is not None:
        cmd.extend(["--cache-file", str(cache_file)])
    if task_file is not None:
        cmd.extend(["--task-file", str(task_file)])
    lp = log_path or (work / f"arena_worker_{slot}.log")
    with lp.open("ab") as log:
        return subprocess.Popen(
            cmd, cwd=ROOT, env=env, start_new_session=(os.name == "posix"), stdout=log, stderr=subprocess.STDOUT,
        )


def _rank_rows(rows: list[dict[str, Any]], photo_counts: list[int]) -> dict[str, Any]:
    """Compute transparent winner; never silently substitute a smaller stage into max_count."""
    by_arch: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        if r.get("stop") == "oom":
            continue
        by_arch.setdefault(r["arch_id"], {})[int(r["count"])] = r
    first_cnt = min(photo_counts)
    max_cnt = max(photo_counts)
    leaderboard = []
    for aid, stages in by_arch.items():
        r_first = stages.get(first_cnt)
        r_max = stages.get(max_cnt)
        incomplete = r_max is None or (first_cnt != max_cnt and r_first is None)
        rm = r_max or max(stages.values(), key=lambda x: int(x["count"]))
        c_first = float(r_first["best"]["minimum"]) if r_first else None
        cm = float(r_max["best"]["minimum"]) if r_max else None
        cm_mean = float(r_max["best"]["mean"]) if r_max else None
        alt_obj = rm.get("alternate_seed") if r_max else None
        alt_m = float(alt_obj["minimum"]) if isinstance(alt_obj, dict) and alt_obj.get("minimum") is not None else None
        spd = float(rm.get("cycles_per_s") or 0.0) if r_max else 0.0
        peak = max(float(s.get("peak_gib") or 0.0) for s in stages.values())
        params_m = float(next(iter(stages.values())).get("params_m") or 0.0)
        fp32_gb = float(next(iter(stages.values())).get("fp32_gb") or 0.0)
        if cm is not None:
            a_val = alt_m if alt_m is not None else cm
            if first_cnt == max_cnt or c_first is None:
                composite = 0.70 * cm + 0.30 * a_val
            else:
                composite = 0.50 * cm + 0.25 * a_val + 0.25 * c_first
        else:
            # Penalize/separate incomplete runs cleanly without disguising 4-photo as 10-photo!
            composite = float(rm["best"]["minimum"])
        leaderboard.append({
            "arch_id": aid,
            "code": ARCH_META[aid]["code"],
            "label": ARCH_META[aid]["label"],
            "first_count": first_cnt,
            "max_count": max_cnt,
            "reached_count": int(rm["count"]),
            "incomplete": incomplete,
            "cqi_1x": round(c_first, 2) if c_first is not None else None,
            "cqi_first": round(c_first, 2) if c_first is not None else None,
            "cqi_multi_min": round(cm, 2) if cm is not None else None,
            "cqi_multi_mean": round(cm_mean, 2) if cm_mean is not None else None,
            "alt_seed_min": round(alt_m, 2) if alt_m is not None else None,
            "cycles_per_s": round(spd, 2),
            "peak_gib": round(peak, 3),
            "params_m": params_m,
            "fp32_gb": fp32_gb,
            "composite_score": round(composite, 2),
        })
    leaderboard.sort(key=lambda x: (x["incomplete"], -x["composite_score"], -x["cycles_per_s"]))
    winner = leaderboard[0] if leaderboard else None
    fast_candidates = [x for x in leaderboard if not x["incomplete"] and x["cycles_per_s"] > 0]
    if not fast_candidates:
        fast_candidates = [x for x in leaderboard if x["cycles_per_s"] > 0]
    fastest = max(fast_candidates, key=lambda x: x["cycles_per_s"]) if fast_candidates else None
    return {"winner": winner, "fastest": fastest, "leaderboard": leaderboard}


def generate_scaling_chart(blueprints: list[dict[str, Any]], out_path: Path) -> None:
    """Plot FP32 weight size vs 5.0 GB cap, plus 360p->720p GFLOPs scaling (matplotlib-free PIL chart)."""
    W, H = 1080, 560
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 16), "360p Neural Network Scaling Simulation (Exact Meta-Device Params vs 5.0 GB Cap)", fill="#12365e")

    x0, y0, pw, ph = 60, 74, 460, 390
    draw.text((x0, y0 - 24), "FP32 Model Size (GB) — Dashed Red = 5.0 GB Cap", fill="#12365e")
    cap_gb = 5.0
    max_y = 5.6
    for g in (0, 1, 2, 3, 4, 5):
        yy = y0 + ph - (g / max_y) * ph
        draw.line((x0, yy, x0 + pw, yy), fill="#d9e4ee")
        draw.text((x0 - 38, yy - 6), f"{g}G", fill="#446283")
    y_cap = y0 + ph - (cap_gb / max_y) * ph
    for sx in range(x0, x0 + pw, 14):
        draw.line((sx, y_cap, min(sx + 8, x0 + pw), y_cap), fill="#c92a2a", width=2)

    scales = [s for s in SCALE_ORDER if any(b["scale"] == s for b in blueprints)]
    group_w = pw / max(1, len(scales))
    for si, sc in enumerate(scales):
        sub = [b for b in blueprints if b["scale"] == sc]
        bw = (group_w - 22) / max(1, len(sub))
        gx = x0 + si * group_w + 11
        draw.text((gx + group_w * 0.18, y0 + ph + 10), sc, fill="#12365e")
        for bi, b in enumerate(sub):
            col = ARCH_META[b["arch_id"]]["color"]
            val = min(max_y, float(b["fp32_gb"]))
            bx1 = gx + bi * bw + 2
            bx2 = bx1 + max(6, bw - 4)
            by1 = y0 + ph - (val / max_y) * ph
            draw.rectangle((bx1, by1, bx2, y0 + ph), fill=col)

    rx0, ry0, rpw, rph = 590, 74, 460, 390
    draw.text((rx0, ry0 - 24), "Forward GFLOPs Scaling (large tier: 360p → 480p → 720p)", fill="#12365e")
    large_rows = [b for b in blueprints if b["scale"] == "large"] or blueprints
    max_gf = max(100.0, max(float(b["gflops_720p"]) for b in large_rows) * 1.1)
    for k in range(5):
        val = max_gf * k / 4.0
        yy = ry0 + rph - (val / max_gf) * rph
        draw.line((rx0, yy, rx0 + rpw, yy), fill="#d9e4ee")
        draw.text((rx0 - 48, yy - 6), f"{int(val)}", fill="#446283")
    xs = [rx0 + 40, rx0 + rpw // 2, rx0 + rpw - 40]
    for lx, lbl in zip(xs, ("360p", "480p", "720p")):
        draw.text((lx - 14, ry0 + rph + 10), lbl, fill="#12365e")
    for b in large_rows:
        col = ARCH_META[b["arch_id"]]["color"]
        pts = [
            (xs[0], ry0 + rph - (float(b["gflops_360p"]) / max_gf) * rph),
            (xs[1], ry0 + rph - (float(b["gflops_480p"]) / max_gf) * rph),
            (xs[2], ry0 + rph - (float(b["gflops_720p"]) / max_gf) * rph),
        ]
        draw.line(pts, fill=col, width=3)
        for px, py in pts:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=col)

    lx = 60
    for aid in ARCH_ORDER:
        m = ARCH_META[aid]
        draw.rectangle((lx, H - 50, lx + 16, H - 36), fill=m["color"])
        draw.text((lx + 22, H - 50), f"{m['code']} {m['label']}", fill="#12365e")
        lx += 245
    canvas.save(out_path)


def _plot_progress(runner, trace: Path, *, mode: str = "arch_arena", target_cqi: float = 90.0) -> None:
    if not trace.is_file():
        return
    series: dict[tuple[int, str], list[tuple[float, float]]] = {}
    meta_by_key: dict[str, dict[str, str]] = {}
    with trace.open(encoding="utf8") as fh:
        for line in fh:
            if not line.strip():
                continue
            entry = json.loads(line)
            skey = entry["id"] if mode == "backward_test" else entry["arch_id"]
            if skey not in meta_by_key:
                m = ARCH_META.get(entry["arch_id"], ARCH_META["nn1_dit"])
                meta_by_key[skey] = {
                    "code": str(entry.get("code") or m["code"]),
                    "label": str(entry.get("label") or m["label"]),
                    "color": str(entry.get("color") or m["color"]),
                }
            series.setdefault((int(entry["count"]), skey), []).append(
                (float(entry["train_s"]), float(entry["minimum"]))
            )
    if not series:
        return
    counts = sorted({c for c, _ in series})
    keys_order = list(meta_by_key.keys()) if mode == "backward_test" else [a for a in ARCH_ORDER if a in meta_by_key]
    W, panel_h = 1040, 230
    legend_rows = 2 if (mode == "backward_test" and len(keys_order) > 1) else 1
    header_h = 74 + 22 * legend_rows
    canvas = Image.new("RGB", (W, header_h + panel_h * len(counts)), "white")
    draw = ImageDraw.Draw(canvas)
    title = (
        f"1× vs X× Backward Pass Test (Target {target_cqi:g}% min CQI) — Minimum Pixel CQI (%) vs Training Seconds"
        if mode == "backward_test"
        else "360p Neural Network Arena — Minimum Pixel CQI (%) vs Training Seconds"
    )
    draw.text((18, 14), title, fill="#12365e")
    if mode == "backward_test":
        for li, skey in enumerate(keys_order):
            m = meta_by_key[skey]
            ly = 38 + li * 20
            draw.rectangle((18, ly, 32, ly + 12), fill=m["color"])
            draw.text((38, ly - 1), f"{m['code']} {m['label']}", fill=m["color"])
    else:
        lx = 18
        for skey in keys_order:
            m = meta_by_key[skey]
            draw.rectangle((lx, 40, lx + 14, 52), fill=m["color"])
            draw.text((lx + 20, 39), f"{m['code']} {m['label']}", fill=m["color"])
            lx += 235
    # Deduplicate nearby horizontal ticks so e.g. target=88 never collides with 90.
    base_ticks = [0, 43, 60, int(round(target_cqi)), 90, 100]
    ticks: list[int] = []
    for sc in sorted(set(base_ticks)):
        if not ticks or sc == int(round(target_cqi)) or abs(sc - ticks[-1]) >= 6:
            ticks.append(sc)
        elif ticks[-1] != int(round(target_cqi)):
            ticks[-1] = sc
    for idx, cnt in enumerate(counts):
        y0 = header_h + 16 + idx * panel_h
        sub = {sk: pts for (c, sk), pts in series.items() if c == cnt}
        xmax = max(1.0, max(x for pts in sub.values() for x, _ in pts))
        draw.text((18, y0 - 22), f"{cnt} photo(s) at 640×360", fill="#12365e")
        for sc in ticks:
            yy = y0 + (100 - sc) * 1.55
            col_line = "#229950" if sc == int(round(target_cqi)) else "#dde6ed"
            draw.line((58, yy, W - 26, yy), fill=col_line)
            draw.text((18, yy - 6), str(sc), fill="#446283")
        for t_i in range(6):
            tx = 58 + (W - 84) * t_i / 5
            draw.text((tx - 10, y0 + 162), f"{xmax * t_i / 5:.0f}s", fill="#446283")
        for skey in keys_order:
            pts = sorted(sub.get(skey) or [], key=lambda z: z[0])
            if not pts:
                continue
            col = meta_by_key[skey]["color"]
            curve = [(58 + (x / xmax) * (W - 84), y0 + (100 - y) * 1.55) for x, y in pts]
            if len(curve) > 1:
                draw.line(curve, fill=col, width=3)
            px, py = curve[-1]
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=col)
    name = "arena_progress.png"
    canvas.save(runner.out_dir / name)
    runner.charts_saved.append(name)


def _build_contact_sheets(
    runner, work: Path, rows: list[dict[str, Any]], photo_counts: list[int], archs: list[str], *, mode: str = "arch_arena"
) -> None:
    tw, th = 320, 180
    header_h = 26
    for cnt in photo_counts:
        if mode == "backward_test":
            row_keys = [r["id"] for r in sorted(rows, key=lambda r: r.get("backward_passes", 1)) if r["count"] == cnt]
            cols = ["Target"] + row_keys
        else:
            cols = ["Target"] + [a for a in archs if any(r["arch_id"] == a and r["count"] == cnt for r in rows)]
        if len(cols) < 2:
            continue
        sheet = Image.new("RGB", (tw * len(cols), (th + header_h) * cnt), "#0b192c")
        draw = ImageDraw.Draw(sheet)
        for p_i in range(1, cnt + 1):
            y0 = (p_i - 1) * (th + header_h)
            for c_i, key in enumerate(cols):
                x0 = c_i * tw
                if key == "Target":
                    fp = work / f"arena_target_{p_i}.png"
                    label = f"Target 360p / #{p_i}"
                else:
                    if mode == "backward_test":
                        row = next((r for r in rows if r["id"] == key and r["count"] == cnt), None)
                        fp = runner.out_dir / f"arena_{key}_{p_i}.png"
                        short = f"{row['code']} ({row.get('backward_passes', 1)}×)" if row else key
                    else:
                        row = next((r for r in rows if r["arch_id"] == key and r["count"] == cnt), None)
                        fp = runner.out_dir / f"arena_{key}_{cnt}x360_{p_i}.png"
                        short = f"{row['code']} {ARCH_META[key]['short']}" if row else ARCH_META[key]["code"]
                    if row and row.get("stop") != "oom":
                        cqi_list = (row.get("best") or {}).get("cqi") or []
                        if p_i - 1 < len(cqi_list):
                            label = f"{short} / {cqi_list[p_i - 1]:.1f}% / cyc {row['best']['cycles']}"
                        else:
                            label = f"{short} / missing"
                    else:
                        label = f"{short} / OOM or skipped"
                draw.text((x0 + 8, y0 + 6), label, fill="#e8f1fb")
                if fp.is_file():
                    with Image.open(fp) as im:
                        sheet.paste(im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + header_h))
        name = f"arena_paired_{cnt}x360.png"
        sheet.save(runner.out_dir / name)
        runner.charts_saved.append(name)


def _group_chains(cases: list[dict[str, Any]], *, mode: str, continue_weights: bool) -> list[list[dict[str, Any]]]:
    if mode == "backward_test" or not continue_weights:
        return [[c] for c in cases]
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_arch.setdefault(c["arch_id"], []).append(c)
    return list(by_arch.values())


def _run_arena_cases(
    runner,
    *,
    mode: str,
    cfg: dict[str, Any],
    report: dict[str, Any],
    cases: list[dict[str, Any]],
    photo_counts: list[int],
    archs: list[str],
    devices: list[str],
) -> None:
    max_cycles = int(cfg["max_cycles"])
    target_cqi = float(cfg.get("target_cqi", 90.0))
    chains = _group_chains(cases, mode=mode, continue_weights=bool(cfg.get("continue", True)))
    n_workers = min(2, max(1, len(devices)), len(chains))
    if n_workers > 1 and cfg.get("scale") == "max_5gb":
        # Each offloaded arm keeps Adam moments, EMA, staging, parent, and best state (~30.8 GiB/worker).
        available = _read_ram_info().get("available_gib", 0)
        if available < 68:
            n_workers = 1
            runner.log(f"5 GB model · {available:g} GiB host RAM available. Serializing CPU-offloaded arms to avoid exhausting RAM.")
    cfg["pool_size"] = n_workers
    active_devs = devices[:n_workers] if devices else ["0"]
    report["workers"] = n_workers
    report["devices"] = active_devs
    runner.telemetry["arch_arena"] = report
    if n_workers >= 2:
        runner.log(f"Dual-T4 parallel mode enabled: running {n_workers} isolated workers simultaneously across GPUs {active_devs}.")
    runner._emit_progress()
    stop_budget = session_budget(runner.cfg)["stop"]
    hang_s = 1200 if cfg.get("scale") == "max_5gb" else 600

    with tempfile.TemporaryDirectory(dir=runner.out_dir, prefix="arena-") as tmp:
        work = Path(tmp)
        write_json(work / "arena.json", cfg)
        _prepare_candidates(runner, work, cfg["seed"], minimum=max(photo_counts))
        cache_file = work / "shared_cache.pt"
        worker_logs: list[Path] = [work / f"arena_worker_{s}.log" for s in range(n_workers)]
        trace_offsets: dict[int, int] = {s: 0 for s in range(n_workers)}
        usage: dict[str, list[float]] = {c["id"]: [] for c in cases}
        collected_ids: set[str] = set()
        failed_slots: list[str] = []
        fresh_hash: str | None = None
        prev_snap: dict[int, dict] = {}
        sample_at = log_at = 0.0
        procs: dict[int, subprocess.Popen] = {}

        def _sync_active_procs():
            live = [p for p in procs.values() if p.poll() is None]
            runner.active_procs = live
            runner.active_proc = live[0] if live else None

        def _enforce_max_cycles(stage_id: str | None, cycles: Any, stop_already: Any = None) -> None:
            if not stage_id or stop_already or cycles is None:
                return
            try:
                cyc = int(cycles)
            except (TypeError, ValueError):
                return
            if max_cycles and cyc > max_cycles:
                marker = work / f"advance_{stage_id}.json"
                if not marker.exists():
                    write_json(marker, {"reason": "max_cycles", "cycles": cyc})
                    runner.log(f"{stage_id} · overshot {cyc:,}/{max_cycles:,} cycles — force stopping stage.")

        def _rank():
            if mode == "backward_test":
                return _rank_backward_rows(report["rows"], target_cqi)
            return _rank_rows(report["rows"], photo_counts)

        def _collect():
            nonlocal fresh_hash
            for s in range(n_workers):
                for tp_name in (f"arena_trace_{s}.jsonl", "arena_trace.jsonl"):
                    tp = work / tp_name
                    if not tp.is_file() or (s > 0 and tp_name == "arena_trace.jsonl"):
                        continue
                    key = s if tp_name.startswith("arena_trace_") else -1
                    off = trace_offsets.get(key, 0)
                    with tp.open("rb") as fh:
                        fh.seek(off)
                        while True:
                            ln = fh.readline()
                            if not ln.endswith(b"\n"):
                                break
                            trace_offsets[key] = fh.tell()
                            e = json.loads(ln)
                            extra = _work_label(e) if mode == "backward_test" else ""
                            runner.log(
                                f"[GPU {s}] {_stage_label(e)} · cyc {e['cycles']:,}/{max_cycles:,}{extra} · "
                                f"min {e['minimum']:.2f}% (mean {e['mean']:.2f}%) · {e['train_s']:.1f}s · stale {e['stale_checks']}/{PATIENCE}"
                            )
                            _enforce_max_cycles(e.get("id"), e.get("cycles"), e.get("stop"))
            if "inputs" not in report:
                meta = read_json(work / "inputs.json")
                if meta:
                    meta["prompts"] = [scrub_diag(t, runner.secrets, max_len=512) for t in meta["prompts"]]
                    report["inputs"] = meta
                    runner.add_check(
                        "arch_arena", "Shared 360p Photos & SD-VAE Ceiling",
                        "WARN" if any(meta["upscaled"]) else "PASS",
                        f"360p latent={meta['latent_hw']} | upscaled {sum(meta['upscaled'])}/{len(meta['upscaled'])} | "
                        f"VAE CQI={meta['vae_cqi']} | fitted={meta['fitted_cqi']}",
                        elapsed_s=meta.get("elapsed_s"),
                    )
            for spec in cases:
                sid = spec["id"]
                if sid in collected_ids:
                    continue
                row = read_json(work / f"row_{sid}.json")
                if not row:
                    continue
                collected_ids.add(sid)
                row["gpu_pct"] = round(sum(usage[sid]) / len(usage[sid]), 1) if usage[sid] else None
                for i in range(1, spec["count"] + 1):
                    fn = f"arena_{sid}_{i}.png"
                    if (work / fn).is_file():
                        (work / fn).replace(runner.out_dir / fn)
                        runner.extra_files.append(fn)
                if mode == "backward_test" and not row.get("parent_loaded") and row.get("initial_hash"):
                    if fresh_hash is None:
                        fresh_hash = row["initial_hash"]
                    elif row["initial_hash"] != fresh_hash:
                        runner.add_check("arch_arena", "Init parity check", "WARN", f"{sid} initial_hash differed from baseline.")
                report["rows"].append(row)
                report["ranking"] = _rank()
                runner.done_steps = 2 + len(report["rows"])
                if row.get("counter_error"):
                    runner.add_check("arch_arena", _stage_label(row), "FAIL", row["counter_error"], elapsed_s=row.get("wall_s"))
                elif row.get("stop") == "oom":
                    runner.add_check("arch_arena", _stage_label(row), "WARN", row.get("error", "OOM"), elapsed_s=row.get("wall_s"))
                else:
                    b = row["best"]
                    st_lbl = _stop_label(row["stop"], target_cqi, max_cycles)
                    extra = _work_label(row) if mode == "backward_test" else ""
                    runner.add_check(
                        "arch_arena", _stage_label(row), "PASS" if b["minimum"] >= min(80.0, target_cqi) else "WARN",
                        f"{st_lbl} · {row['params_m']}M ({row['fp32_gb']}G FP32) · {row['cycles']} cyc / {row['train_s']:.1f}s "
                        f"({row['mean_cycle_ms']} ms/cyc){extra} · best min {b['minimum']:.2f}% (mean {b['mean']:.2f}%) · "
                        f"VRAM {row['peak_gib']} GiB",
                        elapsed_s=row.get("wall_s"),
                    )

        def advance(stage_id: str) -> None:
            if runner.cancel.is_set() or not any(p.poll() is None for p in procs.values()):
                raise RuntimeError("Arena test is no longer running.")
            found = False
            for s in range(n_workers):
                cur = read_json(work / f"status_{s}.json", {})
                if cur.get("id") == stage_id and not cur.get("saving") and not (work / f"row_{stage_id}.json").is_file():
                    found = True
                    break
            if not found:
                raise RuntimeError("This stage has already ended or is saving.")
            write_json(work / f"advance_{stage_id}.json", {"reason": "manual"})
            runner.log(f"{stage_id} · manual stop requested, keeping best result.")

        runner.fidelity_advance = advance
        try:
            from src.train.diagnostic_pool import order_chains_lpt
            _arch_cost = {"nn4_umem": 1.35, "nn1_dit": 1.15, "nn2_decoupled": 1.05, "nn3_sana": 0.90}
            chains = order_chains_lpt(
                chains,
                lambda ch: sum(
                    _arch_cost.get(str(c.get("arch_id", "")), 1.0)
                    * max(1, int(c.get("count", c.get("photos", 1))))
                    * max(1, int(c.get("backward_passes", 1)))
                    for c in ch
                ),
            )
            plan_groups(work, chains, n_workers)
            slot_last_change = {}
            runner.current_check = "Starting GPU workers and preparing shared photos"
            runner._emit_progress()
            for s in range(n_workers):
                if runner.cancel.is_set():
                    break
                procs[s] = _launch_worker(
                    work, active_devs[s], slot=s, world=n_workers,
                    cache_file=cache_file if n_workers > 1 else None,
                    task_file=work/f"task_{s}.json", log_path=worker_logs[s])
                if s == 1:
                    _write_helper_pid(work, procs[s].pid)
                slot_last_change[s] = time.monotonic()
                _sync_active_procs()

            while not runner.cancel.is_set() and procs:
                now = time.monotonic()
                if stop_budget is not None and now >= stop_budget - 15:
                    report["interrupted"] = "Session reserve reached"
                    break
                _collect()
                live_slots: dict[str, Any] = {}
                done_slots: list[int] = []
                for s, p in list(procs.items()):
                    state = read_json(work / f"status_{s}.json", {})
                    if state and state.get("protocol") != ARENA_PROTOCOL:
                        raise RuntimeError("Arena worker protocol mismatch. Restart updated lab.")
                    if state and state.get("phase") not in ("Saving", "Complete", "SessionReserve"):
                        _enforce_max_cycles(state.get("id"), state.get("cycles"), state.get("stop"))
                    code = p.poll()
                    if code is not None:
                        st_end = read_json(work / f"status_{s}.json", {})
                        if st_end.get("phase") == "SessionReserve" and code == 0:
                            report["interrupted"] = "Session reserve reached"
                            done_slots.append(s)
                            continue
                        if code:
                            tail = scrub_diag(worker_logs[s].read_text(encoding="utf8", errors="replace")[-3500:], runner.secrets) if worker_logs[s].is_file() else ""
                            runner.log(f"[GPU {s}] Arena worker failed ({code})\n{tail}")
                            failed_slots.append(f"GPU {s} (exit {code})")
                            if s == 0 and not cache_file.exists() and n_workers > 1:
                                raise RuntimeError(f"Shared image preparation failed ({code}). See GPU 0 log.")
                            if s == 1:
                                (work / "helper_failed").touch()
                            runner.add_check("arch_arena", f"GPU {s} worker", "WARN", f"Worker exited ({code}); slot disabled.")
                        elif s == 1 and not cache_file.exists():
                            (work / "helper_failed").touch()
                        done_slots.append(s)
                        continue
                    if state != prev_snap.get(s):
                        prev_snap[s] = state
                        slot_last_change[s] = now
                    timeout_lim = hang_s if "cycles" in state else 900
                    if now - slot_last_change.get(s, now) > timeout_lim:
                        raise TimeoutError(f"No progress from Arena worker on GPU {s}.")
                    if state:
                        live_slots[str(s)] = state
                for s in done_slots:
                    procs.pop(s, None)
                    prev_snap.pop(s, None)
                _sync_active_procs()

                if live_slots:
                    for slot, snapshot in live_slots.items():
                        times = report.setdefault("worker_seconds", {}).setdefault(slot, {})
                        elapsed = round(time.time()-runner.started_at, 2)
                        times.setdefault("first_status", elapsed)
                        if snapshot.get("id"):
                            times.setdefault("first_stage", elapsed)
                        if snapshot.get("cycles", 0):
                            times.setdefault("first_update_observed", elapsed)
                    report["live_slots"] = live_slots
                    primary = next((v for v in live_slots.values() if v.get("id")), next(iter(live_slots.values())))
                    if any("cycles" in v for v in live_slots.values()):
                        report.setdefault("time_to_first_check_s", round(time.time()-runner.started_at, 2))
                    report["live"] = primary
                    parts_txt = []
                    for sk, st in sorted(live_slots.items()):
                        lbl = f"{st.get('code', st.get('arch_id', ''))} {st.get('count', '')}×" if "arch_id" in st else ""
                        det = st.get("phase", "Running")
                        if "cycles" in st:
                            det += f" {st['cycles']:,} cyc"
                        if mode == "backward_test" and "backward_calls" in st:
                            det += _work_label(st)
                        if st.get("best"):
                            det += f" {st['best']['minimum']:.2f}%"
                        parts_txt.append(f"G{sk}:{lbl} {det}".strip())
                    runner.current_check = " | ".join(parts_txt)

                if now >= sample_at:
                    utils = _monitor_all(active_devs) if any(v.get("phase") == "Training" for v in live_slots.values()) else {}
                    for s, st in live_slots.items():
                        si = int(s)
                        if st.get("phase") == "Training" and st.get("id") in usage and si < len(active_devs):
                            u = utils.get(active_devs[si])
                            if u is not None:
                                usage[st["id"]].append(u)
                    runner._emit_progress()
                    sample_at = now + 2.0
                if now >= log_at and not any("cycles" in st for st in live_slots.values()):
                    runner.log(runner.current_check)
                    log_at = now + 20.0
                if procs:
                    runner.cancel.wait(0.5)
            _collect()
            if (len(report["rows"]) < len(cases) and not runner.cancel.is_set() and
                    not report.get("interrupted") and mode != "backward_test"):
                report["interrupted"] = f"Incomplete arena: {len(report['rows'])}/{len(cases)} stages"
                runner.add_check("arch_arena", "Arena completeness", "FAIL", report["interrupted"])
            if failed_slots and not report["rows"]:
                raise RuntimeError(f"All Arena workers failed: {', '.join(failed_slots)}")
            if (mode == "backward_test" and len(report["rows"]) < len(cases)
                    and not runner.cancel.is_set() and not report.get("interrupted")):
                report["interrupted"] = "Incomplete backward test"
                details = f" ({', '.join(failed_slots)})" if failed_slots else ""
                runner.add_check("arch_arena", "Backward test completeness", "WARN",
                                 f"Only {len(report['rows'])}/{len(cases)} tests completed{details}.")
        finally:
            runner.fidelity_advance = None
            for p in list(procs.values()):
                _kill_proc_quiet(p)
            runner.active_procs = []
            runner.active_proc = None
            if runner.cancel.is_set():
                report["interrupted"] = "Stopped by user or session guard"
            report.pop("live", None)
            report.pop("live_slots", None)
            _collect()
            # Persist scrubbed worker logs into bundle (never leak raw secrets/tokens/URLs).
            for s, lp in enumerate(worker_logs):
                if lp.is_file() and lp.stat().st_size > 0:
                    dest = runner.out_dir / f"arena_worker_{s}.log"
                    raw_tail = lp.read_bytes()[-262144:].decode("utf8", errors="replace")
                    scrubbed_lines = [scrub_diag(ln, runner.secrets, max_len=4096) for ln in raw_tail.splitlines()]
                    dest.write_text("\n".join(scrubbed_lines) + "\n", encoding="utf8")
                    if dest.name not in runner.extra_files:
                        runner.extra_files.append(dest.name)
            # Merge per-slot trace JSONLs cleanly into one arena_trace.jsonl.
            merged: list[dict[str, Any]] = []
            for tp in [*(work / f"arena_trace_{s}.jsonl" for s in range(n_workers)), work / "arena_trace.jsonl"]:
                if not tp.is_file():
                    continue
                with tp.open("rb") as src:
                    for ln in src:
                        if ln.endswith(b"\n"):
                            try:
                                merged.append(json.loads(ln))
                            except json.JSONDecodeError:
                                continue
            if merged:
                merged.sort(key=lambda e: (str(e.get("id", "")), int(e.get("cycles", 0))))
                out_trace = runner.out_dir / "arena_trace.jsonl"
                with out_trace.open("w", encoding="utf8") as dst:
                    for rec in merged:
                        dst.write(json.dumps(rec, allow_nan=False) + "\n")
                if out_trace.name not in runner.extra_files:
                    runner.extra_files.append(out_trace.name)
                try:
                    _plot_progress(runner, out_trace, mode=mode, target_cqi=target_cqi)
                except (OSError, ValueError) as exc:
                    runner.add_check("arch_arena", "Progress chart", "WARN", str(exc))
            try:
                _build_contact_sheets(runner, work, report["rows"], photo_counts, archs, mode=mode)
            except (OSError, ValueError) as exc:
                runner.add_check("arch_arena", "Contact sheets", "WARN", str(exc))
            report["ranking"] = _rank()
            w = report["ranking"].get("winner")
            if w:
                if mode == "backward_test":
                    t_s = w.get("target_train_s")
                    summary_lbl = f"{w['code']} {w['label']} ({t_s:.1f}s to {target_cqi:g}%)" if t_s is not None else f"{w['code']} {w['label']} ({w['best_min']:.2f}% min)"
                    runner.rankings["arch_arena"] = {
                        "winner": summary_lbl,
                        "fastest": f"{report['ranking']['fastest']['code']} ({report['ranking']['fastest']['target_train_s']:.1f}s)" if report["ranking"].get("fastest") else None,
                    }
                else:
                    tag = " (partial)" if w.get("incomplete") else ""
                    runner.rankings["arch_arena"] = {
                        "winner": f"{w['code']} {w['label']} ({w['composite_score']:.2f}){tag}",
                        "fastest": f"{report['ranking']['fastest']['code']} {report['ranking']['fastest']['label']} ({report['ranking']['fastest']['cycles_per_s']} cyc/s)" if report["ranking"].get("fastest") else None,
                    }


def run_arch_arena(runner) -> None:
    import torch

    if not runner.context.get("trial_source") or runner.cfg.get("tiny") or not torch.cuda.is_available():
        raise ValueError("Select a scanned dataset and run on a CUDA GPU.")
    opts = runner.options
    archs = [a for a in opts.arena_archs if a in ARCH_META]
    if not archs:
        raise ValueError("Choose at least one neural network architecture.")
    photo_counts = photo_counts_for(opts.arena_photos)
    scale = opts.arena_scale
    cases = build_arena_cases(archs, photo_counts)
    devices = _discover_gpus()

    blueprints = simulate_blueprints(SCALE_ORDER, tuple(ARCH_ORDER))
    scale_chart = "arena_scaling_5gb.png"

    cfg = {k: dict(runner.cfg[k]) for k in ("data", "model", "caption", "text", "vae")}
    cfg["data"].pop("sources", None)
    cfg.update(
        protocol=ARENA_PROTOCOL,
        seed=int(opts.trial_seed),
        scale=scale,
        cases=cases,
        every=int(opts.arena_every),
        min_cycles=0,
        max_cycles=DEFAULT_MAX_CYCLES,
        target_cqi=90.0,
        patience=PATIENCE,
        limit_s=int(opts.arena_minutes) * 60,
        until_plateau=bool(opts.arena_until_plateau),
        eval_steps=int(opts.arena_steps),
        paired_every=4,
        fit_steps=12,
        schedule_seconds=(600 if int(opts.arena_minutes) == 0 else max(300, int(opts.arena_minutes) * 60)),
        schedule=dict(lr_schedule="wsd", total_steps=100000, warmup_steps=25, lr=1e-4, final_lr=1e-6),
        supervisor_pid=os.getpid(),
        session_stop=session_budget(runner.cfg)["stop"],
    )
    cfg["continue"] = bool(opts.arena_continue)

    report: dict[str, Any] = {
        "mode": "arch_arena",
        "protocol": ARENA_PROTOCOL,
        "resolution": f"{TARGET_360P_SIZE[0]}x{TARGET_360P_SIZE[1]}",
        "five_gb_cap_bytes": FIVE_GB_BYTES,
        "scale": scale,
        "seed": cfg["seed"],
        "archs": archs,
        "photo_counts": photo_counts,
        "eval_steps": cfg["eval_steps"],
        "every": cfg["every"],
        "max_cycles": DEFAULT_MAX_CYCLES,
        "target_cqi": 90.0,
        "limit_s": cfg["limit_s"],
        "until_plateau": bool(opts.arena_until_plateau),
        "patience": PATIENCE,
        "continue": cfg["continue"],
        "gpu": torch.cuda.get_device_name(0),
        "cases": cases,
        "rows": [],
        "simulation": blueprints,
        "ranking": {},
    }
    budget_lbl = "no limit (5 stale checks)" if int(opts.arena_minutes) == 0 else f"{opts.arena_minutes}m/stage"
    runner.log(
        f"360p Neural Network Arena v{ARENA_PROTOCOL} · scale={scale} · gpus={len(devices)} · "
        f"archs={','.join(ARCH_META[a]['code'] for a in archs)} · "
        f"photos={photo_counts} · {budget_lbl} · hard cap={DEFAULT_MAX_CYCLES:,} cyc · {opts.arena_steps}-step AM2-PC"
    )
    _run_arena_cases(
        runner, mode="arch_arena", cfg=cfg, report=report,
        cases=cases, photo_counts=photo_counts, archs=archs, devices=devices,
    )
    if not runner.cancel.is_set():
        try:
            generate_scaling_chart(blueprints, runner.out_dir / scale_chart)
            runner.charts_saved.append(scale_chart)
        except (OSError, ValueError) as exc:
            runner.add_check("arch_arena", "Scaling chart", "WARN", str(exc))


def run_backward_test(runner) -> None:
    import torch

    if not runner.context.get("trial_source") or runner.cfg.get("tiny") or not torch.cuda.is_available():
        raise ValueError("Select a scanned dataset and run on a CUDA GPU.")
    opts = runner.options
    arch_id = opts.bw_arch
    photos = int(opts.bw_photos)
    photo_counts = [photos]
    passes = int(opts.bw_passes)
    bw_mode = str(opts.bw_mode)
    target_cqi = float(opts.bw_target_cqi)
    max_cycles = int(opts.bw_max_cycles)
    cases = build_backward_cases(arch_id, passes, bw_mode, photos=photos)
    devices = _discover_gpus()

    cfg = {k: dict(runner.cfg[k]) for k in ("data", "model", "caption", "text", "vae")}
    cfg["data"].pop("sources", None)
    cfg.update(
        protocol=ARENA_PROTOCOL,
        seed=int(opts.trial_seed),
        scale=opts.bw_scale,
        cases=cases,
        every=int(opts.bw_every),
        min_cycles=0,
        max_cycles=max_cycles,
        target_cqi=target_cqi,
        patience=PATIENCE,
        limit_s=int(opts.bw_minutes) * 60,
        until_plateau=False,
        eval_steps=int(opts.arena_steps),
        paired_every=4,
        fit_steps=12,
        schedule_seconds=(600 if int(opts.bw_minutes) == 0 else max(300, int(opts.bw_minutes) * 60)),
        schedule=dict(lr_schedule="wsd", total_steps=100000, warmup_steps=25, lr=1e-4, final_lr=1e-6),
        supervisor_pid=os.getpid(),
        session_stop=session_budget(runner.cfg)["stop"],
    )
    cfg["continue"] = False

    report: dict[str, Any] = {
        "mode": "backward_test",
        "protocol": ARENA_PROTOCOL,
        "resolution": f"{TARGET_360P_SIZE[0]}x{TARGET_360P_SIZE[1]}",
        "scale": opts.bw_scale,
        "seed": cfg["seed"],
        "archs": [arch_id],
        "photo_counts": photo_counts,
        "backward_passes": passes,
        "backward_mode": bw_mode,
        "target_cqi": target_cqi,
        "eval_steps": cfg["eval_steps"],
        "every": cfg["every"],
        "max_cycles": max_cycles,
        "limit_s": cfg["limit_s"],
        "until_plateau": False,
        "patience": PATIENCE,
        "continue": False,
        "gpu": torch.cuda.get_device_name(0),
        "cases": cases,
        "rows": [],
        "simulation": [],
        "ranking": {},
    }
    runner.log(
        f"Backward Pass Test (1× vs {passes}× {bw_mode}) · {ARCH_META[arch_id]['label']} ({opts.bw_scale}) · gpus={len(devices)} · "
        f"{photos}×360p · target min CQI={target_cqi:g}% (or {PATIENCE} stale checks / {max_cycles:,} cyc cap) · "
        f"check every {opts.bw_every} cyc · {opts.arena_steps}-step AM2-PC"
    )
    _run_arena_cases(
        runner, mode="backward_test", cfg=cfg, report=report,
        cases=cases, photo_counts=photo_counts, archs=[arch_id], devices=devices,
    )


def arena_summary(report: dict[str, Any]) -> list[str]:
    if report.get("mode") == "backward_test":
        target = float(report.get("target_cqi", 70.0))
        tgt_g = f"{target:g}"
        photos = int((report.get("photo_counts") or [10])[0])
        max_cyc = int(report.get("max_cycles", 5000))
        lines = [
            f"## 1× vs {report.get('backward_passes', 10)}× Backward Pass Test ({photos}×360p → {tgt_g}% CQI)",
            "",
            f"GPU: `{report.get('gpu', '?')}` (workers=`{report.get('workers', 1)}`) · Arch: `{(report.get('archs') or ['nn1_dit'])[0]}` (`{report.get('scale')}`) · "
            f"Resolution: **`{report.get('resolution')}`** · Photos: **`{photos}`** · "
            f"Pass mode: **`{report.get('backward_mode')}`** · Check every `{report.get('every')}` cycles · Hard cap: `{max_cyc:,}` cyc",
            f"Each test stops at **{tgt_g}%** minimum CQI, `{report.get('patience', PATIENCE)}` stale checks, "
            f"`{max_cyc:,}` cycles or the configured time limit.",
            "",
        ]
        fitted = (report.get("inputs") or {}).get("fitted_cqi") or []
        if fitted and min(fitted) < target:
            lines += [
                f"> **SD-VAE Ceiling Note** — The lowest reconstruction score was **{min(fitted):.2f}%**. "
                "This reference does not establish a hard limit on training CQI.",
                "",
            ]
        if report.get("rows"):
            lines += [
                "### Head-to-Head Results (Fresh Weights · Shared Inputs)",
                "",
                f"| Test | Mode | Stop | Cycles | Total Bwd Passes | Opt Steps | Train s | ms/cyc | ms/pass | Best Min (Mean) | 60% Min (s) | 68% Min (s) | {tgt_g}% Mean (s) | {tgt_g}% Min (s) | Peak GiB | GPU % |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|",
            ]
            def _fmt_ms(ms_dict: dict[str, Any], key: str) -> str:
                m = ms_dict.get(key)
                return f"cyc {m['cycles']} ({m['train_s']:.1f}s)" if m else "-"
            for r in report["rows"]:
                if r.get("stop") == "oom":
                    lines.append(f"| **{r['code']}** `{r['label']}` | {r.get('backward_mode')} | OOM | "
                                 f"{r['cycles']} | {r['total_backward_passes']} | {r['opt_steps']} | {r['train_s']} | "
                                 f"- | - | - | - | - | - | - | {r.get('peak_gib', '-')} | - |")
                    continue
                b = r["best"]
                md = r.get("milestones") or {}
                lines.append(
                    f"| **{r['code']}** `{r['label']}` | `{r.get('backward_mode')}` | {_stop_label(r['stop'], target, max_cyc)} | "
                    f"{r['cycles']} | {r.get('total_backward_passes', r['cycles'])} | {r.get('opt_steps', r['cycles'])} | "
                    f"{r['train_s']:.1f} | {r['mean_cycle_ms'] or '-'} | {r.get('mean_pass_ms') or '-'} | "
                    f"**{b['minimum']:.2f}%** ({b['mean']:.2f}%) | {_fmt_ms(md, '60_min')} | {_fmt_ms(md, '68_min')} | "
                    f"{_fmt_ms(md, f'{tgt_g}_mean')} | {_fmt_ms(md, f'{tgt_g}_min')} | "
                    f"{r['peak_gib']:.3f} | {r.get('gpu_pct') if r.get('gpu_pct') is not None else '-'} |"
                )
            lines += [
                "",
                "### Measured backward work",
                "",
                "| Test | Microbatches per batch | Loss evaluations | Backward calls | Accepted full passes | Optimizer updates | FP16 retries |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for r in report["rows"]:
                lines.append(f"| {r['code']} | {r.get('microbatches', '-')} | {r.get('loss_evaluations', '-')} | "
                             f"{r.get('backward_calls', '-')} | {r.get('accepted_passes', '-')} | "
                             f"{r.get('opt_steps', '-')} | {r.get('skipped', '-')} |")
            lines += ["", "Calls include each microbatch and FP16 retry. Warm-up and scoring are excluded."]
            if report.get("backward_mode") == "repeat_graph":
                lines.append("Each microbatch uses one loss for all passes. Averaging repeated gradients "
                             "gives the same update as 1× in exact arithmetic.")
            for r in report["rows"]:
                if r.get("counter_error"):
                    lines.append(f"**{r['code']} failed count verification.** {r['counter_error']}")
            lines.append("")
        if report.get("inputs"):
            inp = report["inputs"]
            lines += [
                "### Shared 360p Inputs & SD-VAE Ceiling",
                f"- SD-VAE round-trip CQI: `{inp['vae_cqi']}` | After latent fit: `{inp['fitted_cqi']}`",
                "",
            ]
        return lines

    budget_txt = "No time limit (runs until 5 stale checks)" if not report.get("limit_s") else f"{report.get('limit_s', 0) // 60} min/stage"
    stop_mode = "5 consecutive non-improving checks (max accuracy, does not stop early at 90%)" if report.get("until_plateau", True) else "90% target or 5 consecutive non-improving checks"
    counts = report.get("photo_counts") or [4, 5, 6, 10]
    first_c, max_c = min(counts), max(counts)
    max_cyc = int(report.get("max_cycles", DEFAULT_MAX_CYCLES))
    target = float(report.get("target_cqi", 90.0))
    lines = [
        "## 360p Neural Network Arena (From-Scratch NN1–NN4 · ≤ 5.0 GB Cap)",
        "",
        f"GPU: `{report.get('gpu', '?')}` (workers=`{report.get('workers', 1)}`) · Scale: **`{report.get('scale')}`** · Resolution: **`{report.get('resolution')}`** · "
        f"Stages: **`{' → '.join(str(c) for c in counts)} photos`** · Sampler: `am2_pc` (`{report.get('eval_steps')}` steps) · "
        f"Check every `{report.get('every')}` cycles · Budget: **{budget_txt}** · Continue weights: `{report.get('continue')}`",
        f"Stop rule: {stop_mode}",
        "",
    ]
    rk = (report.get("ranking") or {}).get("leaderboard") or []
    if rk:
        lines += [
            "### Overall Winner Leaderboard",
            f"Composite score = `50% {max_c}-photo min CQI + 25% alternate-seed min CQI + 25% {first_c}-photo min CQI`. Incomplete runs are flagged and never substituted into `{max_c}×360p`.",
            "",
            f"| Rank | ID | Architecture | Params (M) | FP32 GB | {first_c}×360p Min | {max_c}×360p Min (Mean) | Alt-Seed Min | cyc/s | Peak VRAM | Score |",
            "|---:|---|---|---:|---:|---|---|---|---|---:|---:|",
        ]
        for i, x in enumerate(rk, 1):
            c_first = f"{x['cqi_first']:.2f}%" if x.get("cqi_first") is not None else "-"
            c_max = f"{x['cqi_multi_min']:.2f}% ({x['cqi_multi_mean']:.2f}%)" if x.get("cqi_multi_min") is not None else f"*unreached (max {x.get('reached_count', '?')})*"
            alt_s = f"{x['alt_seed_min']:.2f}%" if x.get("alt_seed_min") is not None else "-"
            lines.append(
                f"| #{i} | **{x['code']}** | `{x['label']}` | {x['params_m']:.2f} | {x['fp32_gb']:.3f} | "
                f"{c_first} | {c_max} | {alt_s} | {x['cycles_per_s']:.2f} | {x['peak_gib']:.3f} GiB | **{x['composite_score']:.2f}** |"
            )
        lines.append("")
    if report.get("rows"):
        lines += [
            "### Stage-by-Stage Measured Results",
            "",
            "| Arch | Photos | Stop | Params (M) | FP16/FP32 MB | Cycles | Train s | ms/cyc | Best Min (Mean) | Per Photo | Sharp % | 4/8/16 Sweep (min) | Alt Seed | Peak GiB | GPU % |",
            "|---|---:|---|---:|---|---:|---:|---:|---|---|---|---|---|---:|---:|",
        ]
        for r in report["rows"]:
            if r.get("stop") == "oom":
                lines.append(f"| **{r['code']}** `{r['label']}` | {r['count']} | OOM | - | - | 0 | 0 | - | - | - | - | - | - | {r.get('peak_gib', '-')} | - |")
                continue
            b = r["best"]
            per_p = ", ".join(f"{x:.1f}" for x in b["cqi"])
            sharp = ", ".join(f"{x:.0f}" for x in b.get("sharpness_pct", []))
            sw = ", ".join(f"{s['steps']}:{s['minimum']:.1f}%" for s in r.get("sweep", []))
            alt = f"{r['alternate_seed']['minimum']:.2f}%" if r.get("alternate_seed") else "-"
            lines.append(
                f"| **{r['code']}** `{r['label']}` | {r['count']} | {_stop_label(r['stop'], target, max_cyc)} | "
                f"{r['params_m']:.2f} | {r['fp16_mb']:.0f}/{r['fp32_mb']:.0f} | {r['cycles']} | {r['train_s']:.1f} | "
                f"{r['mean_cycle_ms'] or '-'} | **{b['minimum']:.2f}%** ({b['mean']:.2f}%) | {per_p} | {sharp} | {sw} | {alt} | "
                f"{r['peak_gib']:.3f} | {r.get('gpu_pct') if r.get('gpu_pct') is not None else '-'} |"
            )
        lines.append("")
    if report.get("inputs"):
        inp = report["inputs"]
        lines += [
            "### Shared 360p Inputs & SD-VAE Ceiling",
            f"- Source sizes: `{inp['source_sizes']}` | Upscaled: `{sum(inp['upscaled'])}/{len(inp['upscaled'])}`",
            f"- SD-VAE round-trip CQI: `{inp['vae_cqi']}` | After latent fit: `{inp['fitted_cqi']}`",
            "",
        ]
    if report.get("simulation"):
        lines.append(format_blueprint_markdown(report["simulation"]))
    return lines
