"""Coordinate the multi-GPU fidelity experiment and keep partial results on stop."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

from src.config import ROOT, read_json, session_budget, worker_env, write_json
from src.data.catalog import allowed_roots, sampled_rows, validate_source
from src.train.diagnostic_pool import _discover_gpus, _monitor_all, _write_helper_pid, plan_groups
from src.train.system_test import FIDELITY_PROTOCOL, _kill_proc_quiet, scrub_diag

PATIENCE = 5
MAX_CYCLES = 10_000
FIDELITY_TRAINING = dict(guidance=1., rescale_cfg=0., paired_every=4, fit_steps=12)
STOP_LABELS = {"target": "90% reached", "plateau": "No improvement", "max_cycles": "Max cycles (10,000)",
               "limit": "Time limit", "manual": "Completed manually", "oom": "VRAM OOM"}


def _inputs(runner, work, cfg, *, minimum=2):
    source = runner.context.get("trial_source")
    if not source:
        raise ValueError("Open Test in the lab and choose a scanned dataset.")
    total = source["images"]
    if total < minimum:
        raise ValueError(f"The selected dataset needs at least {minimum} images.")
    local_path = validate_source(source["id"], allowed_roots(runner.cfg))
    plan = dict(total=total, count=min(total, 160), sources=[source], seed=cfg["seed"])
    candidates = [[path, member, digest.hex() if digest else None]
                  for _, _, path, member, _, digest in sampled_rows(runner.cfg, plan, with_hash=True)]
    random.Random(cfg["seed"]).shuffle(candidates)
    write_json(work / "candidates.json", dict(rows=candidates, root=str(local_path) if local_path is not None else None,
               hf=None if local_path is not None else source["id"]))


def _launch(work, gpu, *, slot=0, world=1, prep_only=False, cache_file=None, task_file=None):
    env = worker_env(world=max(1, world))
    for key in ("KAGGLE_USER_SECRETS_TOKEN", "KAGGLE_IAP_TOKEN", "LAB_SECRET_SNAPSHOT",
                "LAB_NOTEBOOK_SECRET_FD", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-m", "src.train.fidelity_worker", str(work), "--slot", str(slot)]
    if prep_only:
        cmd.append("--prep-only")
    if cache_file is not None:
        cmd.extend(["--cache-file", str(cache_file)])
    if task_file is not None:
        cmd.extend(["--task-file", str(task_file)])
    with (work / f"worker_{slot}.log").open("ab") as log:
        return subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=os.name=="posix", stdout=log, stderr=subprocess.STDOUT)


def check_progress(score: float, previous_best: float | None, stale: int, *, timed_out: bool,
                   cycles: int = 0, max_cycles: int = MAX_CYCLES):
    """Compare the displayed minimum CQI with the stage record. Only raw CQI can pass."""
    if score >= 90:
        return 0, "target"
    if previous_best is None or round(score, 2) > round(previous_best, 2):
        stale = 0
    else:
        stale += 1
    if max_cycles and cycles >= max_cycles:
        return stale, "max_cycles"
    if stale >= PATIENCE:
        return stale, "plateau"
    return stale, "limit" if timed_out else None


def _cases(include_160):
    stages = [(1, 360), (1, 480), (2, 360), (2, 480)]
    if include_160:
        stages.append((2, 160))
    return [dict(id=f"m1_{count}x{height}", arm=1, count=count, height=height)
            for count, height in stages]


def _describe(row):
    return f"Test {row['arm']} / {row['count']} image(s) / {row['height']}p"


def _request_stage_end(work, specs, stage_id, *, slots=2):
    """Check the actual worker rather than relying on an earlier dashboard snapshot."""
    live = False
    for s in range(max(1, slots)):
        state = read_json(work/f"status_{s}.json", {})
        if stage_id in specs and state.get("id") == stage_id and not state.get("saving") and not (work/f"row_{stage_id}.json").is_file():
            live = True
            break
    if not live:
        raise RuntimeError("This stage has already ended. The next stage was left running.")
    marker = work/f"advance_{stage_id}.json"
    if read_json(marker, {}).get("reason") != "manual":
        write_json(marker, {"reason":"manual"})


def _accept(runner, work, report, row, usage):
    if row.get("stop") == "oom":
        row.update(parent_best=None, mean_cycle_ms=None, min_steps=None, manual_end=False)
    parent = next((r for r in report["rows"] if r["arm"]==row["arm"] and r["height"]==row["height"]
                   and r["count"]==1 and row["parent_best"] is not None), None)
    row["total_cycles"] = row["cycles"] + (parent["cycles"] if parent else 0)
    row["total_train_s"] = round(row["train_s"] + (parent["train_s"] if parent else 0), 4)
    row["total_wall_s"] = round(row["wall_s"] + (parent["stage_s"] if parent else 0), 4)
    row["gpu_pct"] = round(sum(usage)/len(usage),1) if usage else None
    for i in range(1,row["count"]+1):
        name = f"fidelity_{row['id']}_{i}.png"
        if (work/name).is_file():
            (work/name).replace(runner.out_dir/name)
            runner.extra_files.append(name)
    report["rows"].append(row)
    runner.done_steps = 2 + len(report["rows"])
    if row.get("stop") == "oom":
        runner.add_check("fidelity", _describe(row), "WARN", row.get("error", "OOM"), elapsed_s=row.get("stage_s"))
        return
    detail = (f"{row['cycles']} cycles, {row['train_s']:.2f}s training, {row['wall_s']:.2f}s with checks. "
              f"Best minimum pixel CQI {row['best']['minimum']:.2f}% at cycle {row['best']['cycles']}.")
    scores = row["best"]["cqi"]
    if len(scores) > 1:
        detail += " At that cycle, " + ", ".join(f"photo {i} scored {v:.2f}%" for i,v in enumerate(scores,1)) + "."
    refs = report.get("inputs", {}).get("resolutions", {}).get(str(row["height"]), {})
    fitted = refs.get("fitted_cqi", refs.get("vae_cqi", []))
    for i, (score, ref) in enumerate(zip(scores, fitted), 1):
        if score < 90 and ref < 90:
            detail += f" Photo {i} also scored below 90% in VAE reconstruction ({ref:.2f}%)."
    hit = row["stop"] == "target"
    reason = STOP_LABELS.get(row["stop"], str(row["stop"]))
    if row.get("manual_end") and row["stop"] != "manual":
        reason += " · remaining sampling checks stopped manually"
    if row["stop"] == "plateau":
        reason += f" at two decimal places for {row['stale_checks']} consecutive checks"
    runner.add_check("fidelity", _describe(row), "PASS" if hit else "WARN",
                     f"{reason}. {detail}", elapsed_s=row["stage_s"])
    if row.get("manual_end"):
        finished_ids = {r["id"] for r in report["rows"]}
        active_ids = {st["id"] for st in (report.get("live_slots") or {}).values() if isinstance(st, dict) and st.get("id")}
        following = [c for c in report["cases"] if c["id"] not in finished_ids and c["id"] not in active_ids]
        runner.log(f"{_describe(row)} · completed manually. " +
                   (f"Starting {_describe(following[0])}." if following else "Remaining stages continue." if active_ids else "Plan complete. Preparing the report."))


def _plot_progress(runner, trace):
    points = {}
    with trace.open(encoding="utf8") as stream:
        for line in stream:
            entry = json.loads(line)
            key = entry["count"], entry["height"]
            points.setdefault(key, []).append((entry["train_s"],entry["minimum"]))
    if not points:
        return
    canvas = Image.new("RGB", (990, 60+200*len(points)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((16,12),"Minimum pixel CQI (%) by training time in each stage (seconds)",fill="#14293f")
    draw.text((16,32),"Test 1   Fixed SC-HFR",fill="#0360c4")
    for i, ((count,height),samples) in enumerate(points.items()):
        y0 = 87+i*200
        xmax = max(1, max(x for x,_ in samples))
        draw.text((16,y0-22),f"{height}p   /   {count} photo(s)",fill="#14293f")
        for score in (0,43,90,100):
            y = y0+1.4*(100-score)
            draw.text((15,y-6),str(score),fill="#446283")
            draw.line((55,y,960,y),fill="#229950" if score==90 else "#dde6ed")
        for tick in range(6):
            draw.text((55+181*tick-5,y0+144),f"{xmax*tick/5:.1f}",fill="#446283")
        curve = [(55+x*905/xmax, y0+(100-v)*1.4) for x,v in samples]
        if len(curve)>1:
            draw.line(curve,fill="#0360c4",width=2)
        x,y = curve[-1]
        draw.ellipse((x-3,y-3,x+3,y+3),fill="#0360c4")
    name = "fidelity_progress.png"
    canvas.save(runner.out_dir/name)
    runner.charts_saved.insert(0,name)


class _CheckpointLog:
    """Tail completed measurements once across all worker slots, independently of status polling."""

    def __init__(self, cases):
        self.offsets: dict[str, int] = {}
        self.specs = {s["id"]:s for s in cases}
        self.records = {}

    def collect(self, runner, work, report):
        for fname in ("fidelity_trace.jsonl", "fidelity_trace_0.jsonl", "fidelity_trace_1.jsonl"):
            path = work / fname
            if not path.is_file():
                continue
            off = self.offsets.get(fname, 0)
            with path.open("rb") as stream:
                stream.seek(off)
                while True:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break  # Retry partially flushed line next poll.
                    self.offsets[fname] = stream.tell()
                    entry = json.loads(line)
                    key, cycle = entry["id"], entry["cycles"]
                    if key not in self.specs:
                        continue
                    spec = self.specs[key]
                    last, record, stale = self.records.get(key, (-1, -1., 0))
                    if cycle <= last:
                        continue
                    score = entry["minimum"]
                    stale = 0 if score >= 90 or round(score,2) > round(record,2) else stale+1
                    record = max(record, score)
                    self.records[key] = cycle, record, stale
                    per_stage = report.setdefault("recent_checks_by_id", {})
                    s_rec = per_stage.setdefault(key, [])
                    s_rec.append(dict(id=key, cycles=cycle, score=score, best=record, stale=stale))
                    del s_rec[:-(PATIENCE+1)]
                    recent = report.setdefault("recent_checks", [])
                    if recent and recent[-1]["id"] != key:
                        recent.clear()
                    recent.append(dict(id=key, cycles=cycle, score=score, best=record, stale=stale))
                    del recent[:-(PATIENCE+1)]
                    runner.log(f"{_describe(spec)} · cycle {cycle:,}/{MAX_CYCLES:,} · measured {score:.2f}% · "
                               f"best {record:.2f}% · checks without improvement {stale}/{PATIENCE}")
                    if cycle > MAX_CYCLES and not entry.get("stop"):
                        marker = work / f"advance_{key}.json"
                        if not marker.exists():
                            write_json(marker, {"reason": "max_cycles", "cycles": cycle})
                            runner.log(f"{_describe(spec)} · overshot {cycle:,}/{MAX_CYCLES:,} cycles. Force stopping and continuing to next stage.")
                    elif stale >= PATIENCE and not entry.get("stop"):
                        marker = work / f"advance_{key}.json"
                        if not marker.exists():
                            write_json(marker, {"reason":"plateau", "stale_checks":stale})
                            runner.log(f"{_describe(spec)} · five checks without improvement. Ending this stage.")


def _supervise(runner, work, cfg, report, devices):
    stop = session_budget(runner.cfg)["stop"]
    cases = cfg["cases"]
    # Only a continued two-photo stage depends on the earlier stage at that resolution.
    if cfg["continue"]:
        by_height = {}
        for spec in cases:
            by_height.setdefault(spec["height"], []).append(spec)
        chains = list(by_height.values())
    else:
        chains = [[spec] for spec in cases]
    n_workers = min(2, len(devices) or 1, len(chains))
    cfg["pool_size"] = n_workers
    write_json(work / "trial.json", cfg)
    active_devs = (devices[:n_workers] if devices else ["0"])
    report["workers"] = n_workers
    report["devices"] = active_devs

    checkpoints = _CheckpointLog(cases)
    usage = {s["id"]: [] for s in cases}
    collected_ids: set[str] = set()
    failed_slots: list[str] = []
    procs: dict[int, subprocess.Popen] = {}
    previous: dict[int, dict] = {}
    slot_change: dict[int, float] = {}
    sample_at = log_at = 0.
    cache_file = work / "fidelity_cache.pt"

    def _sync_procs():
        live = [p for p in procs.values() if p.poll() is None]
        runner.active_procs = live
        runner.active_proc = live[0] if live else None

    def collect():
        checkpoints.collect(runner, work, report)
        if "inputs" not in report:
            meta = read_json(work/"inputs.json")
            if meta:
                meta["prompts"] = [scrub_diag(t,runner.secrets,max_len=512) for t in meta["prompts"]]
                report["inputs"] = meta
                details = []
                warn = False
                for height, info in meta["resolutions"].items():
                    warn |= any(info["upscaled"]) or bool(info.get("fit_oom_photos"))
                    text = f"{height}p upscaled {sum(info['upscaled'])}/2. VAE round trip {info['vae_cqi']}."
                    if "fitted_cqi" in info:
                        text += f" After latent fit {info['fitted_cqi']}."
                    if info.get("fit_oom_photos"):
                        text += f" Low VRAM. Kept original encoding for photo(s) {info['fit_oom_photos']}."
                    details.append(text)
                runner.add_check("fidelity", "Shared input photos", "WARN" if warn else "PASS",
                                 " ".join(details), elapsed_s=meta.get("elapsed_s"))
        for spec in cases:
            if spec["id"] in collected_ids:
                continue
            row = read_json(work / f"row_{spec['id']}.json")
            if not row:
                continue
            collected_ids.add(spec["id"])
            _accept(runner, work, report, row, usage[spec["id"]])

    def advance(stage_id):
        if runner.cancel.is_set() or not any(p.poll() is None for p in procs.values()):
            raise RuntimeError("The fidelity test is no longer running.")
        _request_stage_end(work, checkpoints.specs, stage_id, slots=n_workers)
        runner.log(f"{_describe(checkpoints.specs[stage_id])} · force stop requested. Keeping the best measurement.")

    runner.fidelity_advance = advance
    try:
        from src.train.diagnostic_pool import order_chains_lpt
        chains = order_chains_lpt(
            chains,
            lambda ch: sum(max(1, int(sp.get("height", 360))) ** 2 * max(1, int(sp.get("count", 1))) for sp in ch),
        )
        plan_groups(work, chains, n_workers)
        runner.log(f"Starting {n_workers} persistent GPU workers on {active_devs}. Shared inputs, {len(chains)} independent groups.")
        runner.current_check = "Starting GPU workers and preparing shared photos"
        runner._emit_progress()
        for s in range(n_workers):
            if runner.cancel.is_set():
                break
            procs[s] = _launch(work, active_devs[s], slot=s, world=n_workers,
                               cache_file=cache_file if n_workers >= 2 else None, task_file=work/f"task_{s}.json")
            if s == 1:
                _write_helper_pid(work, procs[s].pid)
            slot_change[s] = time.monotonic()
            _sync_procs()

        while not runner.cancel.is_set() and procs:
            now = time.monotonic()
            if stop is not None and now >= stop-15:
                report["interrupted"] = "Session reserve reached"
                runner.add_check("fidelity","Session reserve","WARN","Stopped with a partial report for the session deadline.")
                break
            completed = len(report["rows"])
            collect()
            if len(report["rows"]) != completed:
                sample_at = 0.
            live_slots = {}
            done_slots = []
            for s, p in list(procs.items()):
                state = read_json(work/f"status_{s}.json", {})
                if state and state.get("protocol") != FIDELITY_PROTOCOL:
                    raise RuntimeError("The fidelity worker is out of date. Restart the lab on Kaggle with the updated repository.")
                if state and state.get("id") and not state.get("stop") and not state.get("saving"):
                    try:
                        cur_cyc = int(state.get("cycles") or 0)
                    except (TypeError, ValueError):
                        cur_cyc = 0
                    if cur_cyc > MAX_CYCLES:
                        marker = work / f"advance_{state['id']}.json"
                        if not marker.exists():
                            write_json(marker, {"reason": "max_cycles", "cycles": cur_cyc})
                            runner.log(f"{_describe(state)} · overshot {cur_cyc:,}/{MAX_CYCLES:,} cycles. Force stopping.")
                code = p.poll()
                if code is not None:
                    if code == 0 and state.get("phase") == "SessionReserve":
                        report["interrupted"] = "Session reserve reached"
                        done_slots.append(s)
                        continue
                    if code:
                        tail = scrub_diag((work/f"worker_{s}.log").read_text(encoding="utf8",errors="replace")[-3500:], runner.secrets) if (work/f"worker_{s}.log").is_file() else ""
                        runner.log(f"[GPU {s}] Fidelity worker failed ({code})\n{tail}")
                        failed_slots.append(f"GPU {s} (exit {code})")
                        if s == 0 and not cache_file.exists() and n_workers > 1:
                            raise RuntimeError(f"Shared image preparation failed ({code}). See GPU 0 log.")
                        if s == 1:
                            (work / "helper_failed").touch()
                        runner.add_check("fidelity", f"GPU {s} worker", "WARN", f"Worker exited ({code}); slot disabled.")
                    elif s == 1 and not cache_file.exists():
                        (work / "helper_failed").touch()
                    done_slots.append(s)
                    continue
                if state != previous.get(s):
                    previous[s], slot_change[s] = state, now
                if now - slot_change.get(s, now) > (480 if "cycles" in state else 900):
                    raise TimeoutError(f"No progress from fidelity worker GPU {s}. See the last phase in the log.")
                if state:
                    live_slots[str(s)] = state
            for s in done_slots:
                procs.pop(s, None)
                previous.pop(s, None)
            _sync_procs()
            if live_slots:
                for slot, snapshot in live_slots.items():
                    times = report.setdefault("worker_seconds", {}).setdefault(slot, {})
                    elapsed = round(time.time()-runner.started_at, 2)
                    times.setdefault("first_status", elapsed)
                    if snapshot.get("id"):
                        times.setdefault("first_stage", elapsed)
                    if snapshot.get("cycles", 0):
                        times.setdefault("first_update_observed", elapsed)
                primary = next((v for v in live_slots.values() if v.get("id")), next(iter(live_slots.values())))
                report["live"] = primary
                report["live_slots"] = live_slots
                title = _describe(primary)+" · " if "arm" in primary else ""
                detail = primary.get("phase","Starting")
                if any("cycles" in state for state in live_slots.values()):
                    report.setdefault("time_to_first_check_s", round(time.time()-runner.started_at, 2))
                if "cycles" in primary:
                    detail += f" · {primary['cycles']} cycles · {primary['train_s']:.1f}s training"
                if primary.get("best"):
                    detail += f" · best minimum {primary['best']['minimum']:.2f}%"
                if primary.get("stop"):
                    detail += " · " + STOP_LABELS.get(primary["stop"], str(primary["stop"]))
                elif "stale_checks" in primary:
                    detail += f" · checks without improvement {primary['stale_checks']}/{PATIENCE}"
                runner.current_check = title + detail
                if len(live_slots) > 1:
                    runner.current_check = " | ".join(
                        f"GPU {slot} · " + (f"{st['height']}p · {st['count']} photo(s) · " if "height" in st else "")
                        + str(st.get("phase", "Starting"))
                        + (f" · {st['cycles']} cycles" if "cycles" in st else "")
                        for slot, st in live_slots.items())
            if now >= sample_at:
                utils = _monitor_all(active_devs) if any(v.get("phase") == "Training" for v in live_slots.values()) else {}
                for s, st in live_slots.items():
                    si = int(s)
                    if st.get("phase") == "Training" and st.get("id") in usage and si < len(active_devs):
                        val = utils.get(active_devs[si])
                        if val is not None:
                            usage[st["id"]].append(val)
                runner._emit_progress()
                sample_at = now + 1.5
            if now >= log_at and not any("cycles" in st for st in live_slots.values()):
                runner.log(runner.current_check)
                log_at = now + 20
            if procs:
                runner.cancel.wait(.4)
        if failed_slots and not report["rows"]:
            raise RuntimeError(f"All fidelity workers failed: {', '.join(failed_slots)}")
        if len(report["rows"]) != len(cases) and not runner.cancel.is_set() and not report.get("interrupted"):
            collect()
            if len(report["rows"]) != len(cases):
                if failed_slots:
                    report["interrupted"] = f"Incomplete fidelity run: {len(report['rows'])}/{len(cases)} stages ({', '.join(failed_slots)})"
                    runner.add_check("fidelity", "Fidelity completeness", "WARN", report["interrupted"])
                else:
                    raise RuntimeError("Missing fidelity results after worker exit.")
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
        for s in range(n_workers):
            lp = work / f"worker_{s}.log"
            if lp.is_file() and lp.stat().st_size > 0:
                dst = runner.out_dir / f"fidelity_worker_{s}.log"
                raw_tail = lp.read_bytes()[-262144:].decode("utf8", errors="replace")
                scrubbed_lines = [scrub_diag(ln, runner.secrets, max_len=4096) for ln in raw_tail.splitlines()]
                dst.write_text("\n".join(scrubbed_lines) + "\n", encoding="utf8")
                if dst.name not in runner.extra_files:
                    runner.extra_files.append(dst.name)
        merged = []
        for tp in [*(work / f"fidelity_trace_{s}.jsonl" for s in range(n_workers)), work / "fidelity_trace.jsonl"]:
            if not tp.is_file():
                continue
            with tp.open("rb") as source:
                for line in source:
                    if line.endswith(b"\n"):
                        try:
                            merged.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        if merged:
            merged.sort(key=lambda e: (str(e.get("id", "")), int(e.get("cycles", 0))))
            out_t = runner.out_dir / "fidelity_trace.jsonl"
            with out_t.open("w", encoding="utf8") as out:
                for rec in merged:
                    out.write(json.dumps(rec, allow_nan=False) + "\n")
            if out_t.name not in runner.extra_files:
                runner.extra_files.append(out_t.name)
            try:
                _plot_progress(runner, out_t)
            except (OSError, ValueError) as exc:
                runner.add_check("fidelity", "Progress chart", "WARN", f"{exc}. Scores are available in the trace.")
        if len(report["rows"]) < len(cases):
            collect()
        # Cross-check fresh initialization parity across both GPUs.
        fresh_hashes = {r["initial_hash"] for r in report["rows"] if r.get("parent_best") is None and r.get("initial_hash")}
        if len(fresh_hashes) > 1:
            runner.add_check("fidelity", "Fresh init parity", "WARN", "Fresh stages had differing initial_hash across GPUs.")


def run_fidelity(runner):
    import torch

    if not runner.context.get("trial_source") or runner.cfg.get("tiny") or not torch.cuda.is_available():
        raise ValueError("Select a scanned source with two distinct photos and one CUDA GPU.")
    opts = runner.options
    devices = _discover_gpus()
    sizes = {"360":[640,360], "480":[854,480]}
    if opts.fidelity_160:
        sizes["160"] = [284,160]
    cases = _cases(opts.fidelity_160)
    cfg = {k:dict(runner.cfg[k]) for k in ("data","model","caption","text","vae")}
    cfg["data"].pop("sources",None)
    # This historical small-model control is independent of the production preset.
    from src.config import legacy_model
    cfg["model"] = legacy_model(cfg["model"])
    cfg["model"].update(rope_2d=True, repa=False)
    sched_s = 600 if int(opts.fidelity_minutes) == 0 else max(300, int(opts.fidelity_minutes)*60)
    cfg.update(seed=opts.trial_seed, sizes=sizes, cases=cases, every=opts.fidelity_every, max_cycles=MAX_CYCLES, protocol=FIDELITY_PROTOCOL,
               supervisor_pid=os.getpid(), session_stop=session_budget(runner.cfg)["stop"],
               limit_s=opts.fidelity_minutes*60, schedule_seconds=sched_s,
               schedule=dict(lr_schedule="wsd",total_steps=100000,warmup_steps=25,lr=.0001,final_lr=.000001))
    cfg["continue"] = opts.fidelity_continue
    cfg.update(FIDELITY_TRAINING)
    report = {k:cfg[k] for k in ("seed","sizes","continue","every","limit_s","schedule_seconds","schedule","cases","model")}
    report.update(rows=[], method="Fixed SC-HFR", target=90, patience=PATIENCE, protocol=FIDELITY_PROTOCOL,
                  metric="pixel CQI", sampler="am2_pc", steps=4,
                  noise_seed=cfg["seed"]+1701, optimizer="fused AdamW",
                  **FIDELITY_TRAINING, gpu=torch.cuda.get_device_name(0),
                  source_version=runner.context["trial_source"]["version"])
    runner.telemetry["fidelity"] = report
    runner.log(f"Fidelity v{FIDELITY_PROTOCOL} · 90% target · gpus={len(devices)} · check every {cfg['every']} cycles · "
               f"automatically advance after {PATIENCE} checks without improvement.")
    runner.log(f"Full prompts · guidance {cfg['guidance']:g} · shared training noise every {cfg['paired_every']} updates · "
               f"up to {cfg['fit_steps']} latent fitting steps per photo and resolution.")
    runner._emit_progress()
    with tempfile.TemporaryDirectory(dir=runner.out_dir, prefix="fidelity-") as tmp:
        work = Path(tmp)
        _inputs(runner,work,cfg,minimum=2)
        _supervise(runner,work,cfg,report,devices)


def fidelity_summary(report):
    limit = report["limit_s"]
    lines = [
        "## Time to 90% pixel CQI", "",
        f"{report['gpu']} · {report.get('workers', 1)} GPU worker(s) · seed {report['seed']} · checks every {report['every']} cycles · "
        + (f"{limit//60} min wall limit per stage." if limit else "No per-stage time limit."),
        f"Training advances after {PATIENCE} consecutive checks without a new best minimum CQI at two decimal places. "
        "The 90% target uses unrounded scores.",
        "Test 1 uses Fixed SC-HFR at the target resolution for every cycle.",
        "Each cycle is one successful update with every image. Four-step AM2-PC uses identical noise for both prompts. "
        "The lowest individual score must reach 90 at the same check. This measures reproduction of seen photos.",
    ]
    if report.get("paired_every"):
        lines.append(f"Full prompts with guidance {report['guidance']:g}. Every {report['paired_every']} updates "
                     "both photos share a fresh high-noise training draw. Evaluation seeds are held out.")
    lines += [
        "The two-image stage starts from the best earlier EMA at the same resolution when available."
        if report["continue"] else "All stages start fresh.",
        "Times exclude shared setup and warm-up. Stage wall time includes the checks. Total training cost includes any parent stage.",
        "", "| Test | Images | Size | Stop reason | First 43% cycle / train s | First 90% cycle / train s | Cycles run | Train s | Wall s | ms/cycle | Total cycles / train s | Best per photo | New seed min CQI | Fewest sampler steps at 90% |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    def point(p):
        return f"{p['cycles']} / {p['train_s']:.2f}" if p else "unreached"
    for r in report["rows"]:
        hit = r["milestones"]
        scores = ", ".join(f"{x:.2f}" for x in r["best"]["cqi"])
        reason = STOP_LABELS.get(r["stop"], str(r["stop"]))
        if r.get("manual_end") and r["stop"] != "manual":
            reason += " (sampling ended manually)"
        lines.append(f"| {r['arm']} | {r['count']} | {r['height']}p | {reason} | {point(hit.get('43'))} | {point(hit.get('90'))} | "
                     f"{r['cycles']} | {r['train_s']:.2f} | {r['wall_s']:.2f} | {r['mean_cycle_ms'] or '-'} | "
                     f"{r['total_cycles']} / {r['total_train_s']:.2f} | {scores} | "
                     + (f"{r['alternate_seed']['minimum']:.2f}" if r.get("alternate_seed") else "skipped")
                     + f" | {r['min_steps'] or '-'} |")
    if report.get("inputs"):
        info = report["inputs"]
        lines += ["", "### Input checks", "", f"Source sizes {info['source_sizes']}"]
        if "elapsed_s" in info:
            lines.append(f"Shared preparation took {info['elapsed_s']:.2f}s including latent fitting. "
                         "All generated outputs are scored against the original RGB crops.")
        for h, meta in info["resolutions"].items():
            fit = f" · fitted CQI {meta['fitted_cqi']}" if "fitted_cqi" in meta else ""
            lines.append(f"- {h}p · upscaled {sum(meta['upscaled'])}/2 · VAE round-trip CQI {meta['vae_cqi']}{fit}")
    if report.get("interrupted") or report.get("partial"):
        lines += ["", report.get("interrupted","Interrupted stage. Inspect the diagnostic log.")]
        if report.get("partial",{}).get("best"):
            p = report["partial"]
            lines.append(f"{_describe(p)} · best so far {p['best']['minimum']:.2f}% at cycle {p['best']['cycles']}")
    lines += ["", "See fidelity_trace.jsonl for every checkpoint, including individual scores, and report.json for the "
              "1, 2, 4, 8 and 16-step sweep. Unreached targets have no measured completion time.", ""]
    return lines
