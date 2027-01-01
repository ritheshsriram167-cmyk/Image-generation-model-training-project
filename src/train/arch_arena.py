"""Supervisor, charts, contact sheets, and 5 GB blueprint report for the 360p Neural Network Arena."""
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
from src.train.arch_arena_worker import ARENA_PROTOCOL, DEFAULT_MAX_CYCLES, PATIENCE
from src.train.fidelity_trial import _monitor
from src.train.system_test import _kill_proc_quiet, scrub_diag

STOP_LABELS = {
    "target": "90% reached",
    "plateau": "No improvement",
    "max_cycles": "Max cycles (10,000)",
    "limit": "Time budget",
    "manual": "Stopped manually",
    "oom": "VRAM OOM",
}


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
    write_json(work / "candidates.json", dict(rows=candidates, hf=None if local_path is not None else source["id"]))


def _launch_worker(work: Path, gpu: str) -> subprocess.Popen:
    env = worker_env(world=1)
    for key in (
        "KAGGLE_USER_SECRETS_TOKEN", "KAGGLE_IAP_TOKEN", "LAB_SECRET_SNAPSHOT",
        "LAB_NOTEBOOK_SECRET_FD", "RANK", "LOCAL_RANK", "WORLD_SIZE",
    ):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    with (work / "arena_worker_0.log").open("wb") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "src.train.arch_arena_worker", str(work)],
            cwd=ROOT, env=env, start_new_session=(os.name == "posix"), stdout=log, stderr=subprocess.STDOUT,
        )


def _rank_rows(rows: list[dict[str, Any]], photo_counts: list[int]) -> dict[str, Any]:
    """Compute transparent winner prioritizing max-count accuracy + stability + starting stage."""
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
        rm = stages.get(max_cnt) or max(stages.values(), key=lambda x: int(x["count"]))
        c_first = float(r_first["best"]["minimum"]) if r_first else 0.0
        cm = float(rm["best"]["minimum"]) if rm else 0.0
        cm_mean = float(rm["best"]["mean"]) if rm else c_first
        alt_m = float((rm.get("alternate_seed") or {}).get("minimum", cm)) if rm else cm
        spd = float(rm.get("cycles_per_s") or 0.0) if rm else 0.0
        peak = max(float(s.get("peak_gib") or 0.0) for s in stages.values())
        params_m = float(next(iter(stages.values())).get("params_m") or 0.0)
        fp32_gb = float(next(iter(stages.values())).get("fp32_gb") or 0.0)
        if first_cnt == max_cnt or r_first is None:
            composite = 0.70 * cm + 0.30 * alt_m
        else:
            composite = 0.50 * cm + 0.25 * alt_m + 0.25 * c_first
        leaderboard.append({
            "arch_id": aid,
            "code": ARCH_META[aid]["code"],
            "label": ARCH_META[aid]["label"],
            "first_count": first_cnt,
            "max_count": max_cnt,
            "params_m": params_m,
            "fp32_gb": fp32_gb,
            "cqi_1x": round(c_first, 2),
            "cqi_first": round(c_first, 2),
            "cqi_multi_min": round(cm, 2),
            "cqi_multi_mean": round(cm_mean, 2),
            "alt_seed_min": round(alt_m, 2),
            "cycles_per_s": round(spd, 2),
            "peak_gib": round(peak, 3),
            "composite_score": round(composite, 2),
        })
    leaderboard.sort(key=lambda x: (x["composite_score"], x["cycles_per_s"]), reverse=True)
    winner = leaderboard[0] if leaderboard else None
    fastest = max(leaderboard, key=lambda x: x["cycles_per_s"]) if leaderboard else None
    return {
        "winner": winner,
        "fastest": fastest,
        "leaderboard": leaderboard,
    }


def generate_scaling_chart(blueprints: list[dict[str, Any]], out_path: Path) -> None:
    """Plot FP32 weight size vs 5.0 GB cap, plus 360p->720p GFLOPs scaling (matplotlib-free PIL chart)."""
    W, H = 1080, 560
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 16), "360p Neural Network Scaling Simulation (Exact Meta-Device Params vs 5.0 GB Cap)", fill="#12365e")

    # Left panel: FP32 Checkpoint Size (GB) at max_5gb / large / medium / screen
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

    # Right panel: FLOPs growth 360p -> 480p -> 720p (large scale)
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

    # Legend at bottom
    lx = 60
    for aid in ARCH_ORDER:
        m = ARCH_META[aid]
        draw.rectangle((lx, H - 50, lx + 16, H - 36), fill=m["color"])
        draw.text((lx + 22, H - 50), f"{m['code']} {m['label']}", fill="#12365e")
        lx += 245
    canvas.save(out_path)


def _plot_progress(runner, trace: Path) -> None:
    if not trace.is_file():
        return
    series: dict[tuple[int, str], list[tuple[float, float]]] = {}
    with trace.open(encoding="utf8") as fh:
        for line in fh:
            if not line.strip():
                continue
            entry = json.loads(line)
            series.setdefault((int(entry["count"]), entry["arch_id"]), []).append(
                (float(entry["train_s"]), float(entry["minimum"]))
            )
    if not series:
        return
    counts = sorted({c for c, _ in series})
    W, panel_h = 1040, 230
    canvas = Image.new("RGB", (W, 90 + panel_h * len(counts)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 14), "360p Neural Network Arena — Minimum Pixel CQI (%) vs Training Seconds", fill="#12365e")
    lx = 18
    for aid in ARCH_ORDER:
        m = ARCH_META[aid]
        draw.rectangle((lx, 40, lx + 14, 52), fill=m["color"])
        draw.text((lx + 20, 39), f"{m['code']} {m['label']}", fill=m["color"])
        lx += 235
    for idx, cnt in enumerate(counts):
        y0 = 96 + idx * panel_h
        sub = {aid: pts for (c, aid), pts in series.items() if c == cnt}
        xmax = max(1.0, max(x for pts in sub.values() for x, _ in pts))
        draw.text((18, y0 - 22), f"{cnt} photo(s) at 640×360", fill="#12365e")
        for sc in (0, 43, 70, 90, 100):
            yy = y0 + (100 - sc) * 1.55
            draw.line((58, yy, W - 26, yy), fill="#229950" if sc == 90 else "#dde6ed")
            draw.text((18, yy - 6), str(sc), fill="#446283")
        for t_i in range(6):
            tx = 58 + (W - 84) * t_i / 5
            draw.text((tx - 10, y0 + 162), f"{xmax * t_i / 5:.0f}s", fill="#446283")
        for aid in ARCH_ORDER:
            pts = sub.get(aid)
            if not pts:
                continue
            col = ARCH_META[aid]["color"]
            curve = [(58 + (x / xmax) * (W - 84), y0 + (100 - y) * 1.55) for x, y in pts]
            if len(curve) > 1:
                draw.line(curve, fill=col, width=3)
            px, py = curve[-1]
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=col)
    name = "arena_progress.png"
    canvas.save(runner.out_dir / name)
    runner.charts_saved.append(name)


def _build_contact_sheets(runner, work: Path, rows: list[dict[str, Any]], photo_counts: list[int], archs: list[str]) -> None:
    tw, th = 320, 180
    header_h = 26
    for cnt in photo_counts:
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
                    row = next((r for r in rows if r["arch_id"] == key and r["count"] == cnt), None)
                    fp = runner.out_dir / f"arena_{key}_{cnt}x360_{p_i}.png"
                    if row and row.get("stop") != "oom":
                        cqi_list = (row.get("best") or {}).get("cqi") or []
                        if p_i - 1 < len(cqi_list):
                            label = f"{row['code']} {ARCH_META[key]['short']} / {cqi_list[p_i - 1]:.1f}% / cyc {row['best']['cycles']}"
                        else:
                            label = f"{row['code']} {ARCH_META[key]['short']} / missing"
                    else:
                        label = f"{ARCH_META[key]['code']} / OOM or skipped"
                draw.text((x0 + 8, y0 + 6), label, fill="#e8f1fb")
                if fp.is_file():
                    with Image.open(fp) as im:
                        sheet.paste(im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + header_h))
        name = f"arena_paired_{cnt}x360.png"
        sheet.save(runner.out_dir / name)
        runner.charts_saved.append(name)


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
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    uuid = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
    device = uuid if uuid.startswith("GPU-") else (visible or "0")

    # Always include exact meta-device 5 GB scaling simulation inside every Arena report!
    blueprints = simulate_blueprints(SCALE_ORDER, tuple(ARCH_ORDER))
    scale_chart = "arena_scaling_5gb.png"
    generate_scaling_chart(blueprints, runner.out_dir / scale_chart)
    runner.charts_saved.append(scale_chart)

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
        limit_s=int(opts.arena_minutes) * 60,
        until_plateau=bool(opts.arena_until_plateau),
        eval_steps=int(opts.arena_steps),
        paired_every=4,
        fit_steps=12,
        continue_weights=bool(opts.arena_continue),
        schedule_seconds=(600 if int(opts.arena_minutes) == 0 else max(300, int(opts.arena_minutes) * 60)),
        schedule=dict(lr_schedule="wsd", total_steps=100000, warmup_steps=25, lr=1e-4, final_lr=1e-6),
        supervisor_pid=os.getpid(),
        session_stop=session_budget(runner.cfg)["stop"],
    )
    cfg["continue"] = bool(opts.arena_continue)

    report: dict[str, Any] = {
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
    runner.telemetry["arch_arena"] = report
    budget_lbl = "no limit (5 stale checks)" if int(opts.arena_minutes) == 0 else f"{opts.arena_minutes}m/stage"
    runner.log(
        f"360p Neural Network Arena v{ARENA_PROTOCOL} · scale={scale} · "
        f"archs={','.join(ARCH_META[a]['code'] for a in archs)} · "
        f"photos={photo_counts} · {budget_lbl} · hard cap={DEFAULT_MAX_CYCLES:,} cyc · {opts.arena_steps}-step AM2-PC"
    )
    runner._emit_progress()

    stop_budget = session_budget(runner.cfg)["stop"]
    with tempfile.TemporaryDirectory(dir=runner.out_dir, prefix="arena-") as tmp:
        work = Path(tmp)
        write_json(work / "arena.json", cfg)
        _prepare_candidates(runner, work, cfg["seed"], minimum=max(photo_counts))
        proc = _launch_worker(work, device)
        usage: dict[str, list[float]] = {c["id"]: [] for c in cases}
        prev = None
        last_change = time.monotonic()
        sample_at = log_at = 0.0
        trace_offset = 0

        def _enforce_max_cycles(stage_id: str | None, cycles: Any, stop_already: Any = None) -> None:
            if not stage_id or stop_already or cycles is None:
                return
            try:
                cyc = int(cycles)
            except (TypeError, ValueError):
                return
            if cyc >= DEFAULT_MAX_CYCLES:
                marker = work / f"advance_{stage_id}.json"
                if not marker.exists():
                    write_json(marker, {"reason": "max_cycles", "cycles": cyc})
                    runner.log(
                        f"{stage_id} · reached {cyc:,}/{DEFAULT_MAX_CYCLES:,} cycles — "
                        "force stopping stage and continuing to next."
                    )

        def _collect():
            nonlocal trace_offset
            tp = work / "arena_trace.jsonl"
            if tp.is_file():
                with tp.open("rb") as fh:
                    fh.seek(trace_offset)
                    while True:
                        ln = fh.readline()
                        if not ln.endswith(b"\n"):
                            break
                        trace_offset = fh.tell()
                        e = json.loads(ln)
                        runner.log(
                            f"{_stage_label(e)} · cyc {e['cycles']:,}/{DEFAULT_MAX_CYCLES:,} · min {e['minimum']:.2f}% "
                            f"(mean {e['mean']:.2f}%) · {e['train_s']:.1f}s · stale {e['stale_checks']}/{PATIENCE}"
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
            for spec in cases[len(report["rows"]):]:
                row = read_json(work / f"row_{spec['id']}.json")
                if not row:
                    break
                row["gpu_pct"] = round(sum(usage[spec["id"]]) / len(usage[spec["id"]]), 1) if usage[spec["id"]] else None
                for i in range(1, spec["count"] + 1):
                    fn = f"arena_{spec['id']}_{i}.png"
                    if (work / fn).is_file():
                        (work / fn).replace(runner.out_dir / fn)
                        runner.extra_files.append(fn)
                report["rows"].append(row)
                report["ranking"] = _rank_rows(report["rows"], photo_counts)
                runner.done_steps = 2 + len(report["rows"])
                if row.get("stop") == "oom":
                    runner.add_check("arch_arena", _stage_label(row), "WARN", row.get("error", "OOM"), elapsed_s=row.get("wall_s"))
                else:
                    b = row["best"]
                    st_lbl = STOP_LABELS.get(row["stop"], row["stop"])
                    runner.add_check(
                        "arch_arena", _stage_label(row), "PASS" if b["minimum"] >= 80 else "WARN",
                        f"{st_lbl} · {row['params_m']}M ({row['fp32_gb']}G FP32) · {row['cycles']} cyc / {row['train_s']:.1f}s "
                        f"({row['mean_cycle_ms']} ms/cyc) · best min {b['minimum']:.2f}% (mean {b['mean']:.2f}%) · "
                        f"VRAM {row['peak_gib']} GiB",
                        elapsed_s=row.get("wall_s"),
                    )

        def advance(stage_id: str) -> None:
            if runner.cancel.is_set() or proc.poll() is not None:
                raise RuntimeError("Arena test is no longer running.")
            cur = read_json(work / "status_0.json", {})
            if cur.get("id") != stage_id or cur.get("saving") or (work / f"row_{stage_id}.json").is_file():
                raise RuntimeError("This stage has already ended.")
            write_json(work / f"advance_{stage_id}.json", {"reason": "manual"})
            runner.log(f"{stage_id} · manual stop requested, keeping best result.")

        runner.fidelity_advance = advance
        try:
            while not runner.cancel.is_set():
                now = time.monotonic()
                if stop_budget is not None and now >= stop_budget - 15:
                    report["interrupted"] = "Session reserve reached"
                    break
                code = proc.poll()
                state = read_json(work / "status_0.json", {})
                if state and state.get("phase") not in ("Saving", "Complete"):
                    _enforce_max_cycles(state.get("id"), state.get("cycles"), state.get("stop"))
                _collect()
                if code is not None:
                    if code:
                        tail = (work / "arena_worker_0.log").read_text(encoding="utf8", errors="replace")[-3500:]
                        runner.log(f"Arena worker failed ({code})\n{tail}")
                        raise RuntimeError(f"Arena worker exited ({code}). See diagnostic log.")
                    break
                if state != prev:
                    prev, last_change = state, now
                    report["live"] = state
                    lbl = f"{_stage_label(state)} · " if "arch_id" in state else ""
                    det = state.get("phase", "Running")
                    if "cycles" in state:
                        det += f" · {state['cycles']:,}/{DEFAULT_MAX_CYCLES:,} cyc · {state['train_s']:.1f}s"
                    if state.get("best"):
                        det += f" · best {state['best']['minimum']:.2f}%"
                    runner.current_check = lbl + det
                if now - last_change > (600 if "cycles" in state else 900):
                    raise TimeoutError("No progress from Arena worker.")
                if now >= sample_at:
                    if state.get("phase") == "Training" and state.get("id") in usage:
                        util = _monitor(device)
                        if util is not None:
                            usage[state["id"]].append(util)
                    runner._emit_progress()
                    sample_at = now + 2.0
                if now >= log_at and "cycles" not in state:
                    runner.log(runner.current_check)
                    log_at = now + 20.0
                runner.cancel.wait(0.5)
        finally:
            runner.fidelity_advance = None
            _kill_proc_quiet(proc)
            if runner.cancel.is_set():
                report["interrupted"] = "Stopped by user or session guard"
            report.pop("live", None)
            _collect()
            trace = work / "arena_trace.jsonl"
            if trace.is_file():
                with trace.open("rb") as src, (runner.out_dir / trace.name).open("wb") as dst:
                    for ln in src:
                        if ln.endswith(b"\n"):
                            dst.write(ln)
                runner.extra_files.append(trace.name)
                try:
                    _plot_progress(runner, runner.out_dir / trace.name)
                except (OSError, ValueError) as exc:
                    runner.add_check("arch_arena", "Progress chart", "WARN", str(exc))
            try:
                _build_contact_sheets(runner, work, report["rows"], photo_counts, archs)
            except (OSError, ValueError) as exc:
                runner.add_check("arch_arena", "Contact sheets", "WARN", str(exc))
            report["ranking"] = _rank_rows(report["rows"], photo_counts)
            w = report["ranking"].get("winner")
            if w:
                runner.rankings["arch_arena"] = {
                    "winner": f"{w['code']} {w['label']} ({w['composite_score']:.2f})",
                    "fastest": f"{report['ranking']['fastest']['code']} {report['ranking']['fastest']['label']} ({report['ranking']['fastest']['cycles_per_s']} cyc/s)" if report["ranking"].get("fastest") else None,
                }


def arena_summary(report: dict[str, Any]) -> list[str]:
    budget_txt = "No time limit (runs until 5 stale checks)" if not report.get("limit_s") else f"{report.get('limit_s', 0) // 60} min/stage"
    stop_mode = "5 consecutive non-improving checks (max accuracy, does not stop early at 90%)" if report.get("until_plateau", True) else "90% target or 5 consecutive non-improving checks"
    counts = report.get("photo_counts") or [4, 5, 6, 10]
    first_c, max_c = min(counts), max(counts)
    lines = [
        "## 360p Neural Network Arena (From-Scratch NN1–NN4 · ≤ 5.0 GB Cap)",
        "",
        f"GPU: `{report.get('gpu', '?')}` · Scale: **`{report.get('scale')}`** · Resolution: **`{report.get('resolution')}`** · "
        f"Stages: **`{' → '.join(str(c) for c in counts)} photos`** · Sampler: `am2_pc` (`{report.get('eval_steps')}` steps) · "
        f"Check every `{report.get('every')}` cycles · Budget: **{budget_txt}** · Continue weights: `{report.get('continue')}`",
        f"Stop rule: {stop_mode}",
        "",
    ]
    rk = (report.get("ranking") or {}).get("leaderboard") or []
    if rk:
        lines += [
            "### Overall Winner Leaderboard",
            f"Composite score = `50% {max_c}-photo min CQI + 25% alternate-seed min CQI + 25% {first_c}-photo min CQI`.",
            "",
            f"| Rank | ID | Architecture | Params (M) | FP32 GB | {first_c}×360p Min | {max_c}×360p Min (Mean) | Alt-Seed Min | cyc/s | Peak VRAM | Score |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for i, x in enumerate(rk, 1):
            c_first = x.get("cqi_first", x.get("cqi_1x", 0.0))
            lines.append(
                f"| #{i} | **{x['code']}** | `{x['label']}` | {x['params_m']:.2f} | {x['fp32_gb']:.3f} | "
                f"{c_first:.2f}% | {x['cqi_multi_min']:.2f}% ({x['cqi_multi_mean']:.2f}%) | "
                f"{x['alt_seed_min']:.2f}% | {x['cycles_per_s']:.2f} | {x['peak_gib']:.3f} GiB | **{x['composite_score']:.2f}** |"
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
                f"| **{r['code']}** `{r['label']}` | {r['count']} | {STOP_LABELS.get(r['stop'], r['stop'])} | "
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
