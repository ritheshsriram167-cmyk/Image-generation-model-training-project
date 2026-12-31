"""Coordinate the one-T4 fidelity experiment and keep partial results on stop."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

from src.config import read_json, session_budget, write_json
from src.train.prototype_trial import _inputs, _launch, _monitor
from src.train.system_test import FIDELITY_PROTOCOL, _kill_proc_quiet, scrub_diag

PATIENCE = 5
STOP_LABELS = {"target": "90% reached", "plateau": "No improvement", "limit": "Time limit",
               "manual": "Completed manually"}


def check_progress(score: float, previous_best: float | None, stale: int, *, timed_out: bool):
    """Compare the displayed minimum CQI with the stage record. Only raw CQI can pass."""
    if score >= 90:
        return 0, "target"
    if previous_best is None or round(score, 2) > round(previous_best, 2):
        stale = 0
    else:
        stale += 1
    if stale >= PATIENCE:
        return stale, "plateau"
    return stale, "limit" if timed_out else None


def _cases(include_160):
    stages = [(1, 360), (1, 480), (2, 360), (2, 480)]
    if include_160:
        stages.append((2, 160))
    return [dict(id=f"m{arm}_{count}x{height}", arm=arm, count=count, height=height)
            for arm in (1,2) for count, height in stages]


def _describe(row):
    return f"Test {row['arm']} / {row['count']} image(s) / {row['height']}p"


def _request_stage_end(work, specs, stage_id):
    """Check the actual worker rather than relying on an earlier dashboard snapshot."""
    state = read_json(work/"status_0.json", {})
    if (stage_id not in specs or state.get("id") != stage_id or state.get("saving")
            or (work/f"row_{stage_id}.json").is_file()):
        raise RuntimeError("This stage has already ended. The next stage was left running.")
    marker = work/f"advance_{stage_id}.json"
    if read_json(marker, {}).get("reason") != "manual":
        write_json(marker, {"reason":"manual"})


def _compare(rows):
    """Rank only reached targets, charging all preceding work for continued training."""
    pairs = []
    for a in rows:
        if a["arm"] != 1:
            continue
        b = next((r for r in rows if r["arm"]==2 and
                  (r["count"],r["height"])==(a["count"],a["height"])), None)
        if b is None:
            continue
        valid = [r for r in (a,b) if r["stop"]=="target"]

        def leader(candidates, field, maximize=False):
            ordered = sorted(candidates, key=lambda r:r[field], reverse=maximize)
            if not ordered or (len(ordered)>1 and ordered[0][field]==ordered[1][field]):
                return None
            return ordered[0]["arm"]

        pairs.append(dict(count=a["count"], height=a["height"], reached=[r["arm"] for r in valid],
                          fastest=leader(valid, "total_train_s"), fewest_cycles=leader(valid, "total_cycles"),
                          top_cqi=leader([dict(arm=r["arm"], value=r["best"]["minimum"]) for r in (a,b)],
                                         "value", True),
                          fewest_sampler_steps=leader([r for r in (a,b) if r["min_steps"]], "min_steps")))
    return pairs


def _accept(runner, work, report, row, usage):
    parent = next((r for r in report["rows"] if r["arm"]==row["arm"] and r["height"]==row["height"]
                   and r["count"]==1 and row["parent_best"] is not None), None)
    row["total_cycles"] = row["cycles"] + (parent["cycles"] if parent else 0)
    row["total_train_s"] = round(row["train_s"] + (parent["train_s"] if parent else 0), 4)
    row["total_wall_s"] = round(row["wall_s"] + (parent["stage_s"] if parent else 0), 4)
    row["gpu_pct"] = round(sum(usage)/len(usage),1) if usage else None
    for i in range(1,row["count"]+1):
        name = f"fidelity_{row['id']}_{i}.png"
        (work/name).replace(runner.out_dir/name)
        runner.extra_files.append(name)
    report["rows"].append(row)
    report["comparisons"] = _compare(report["rows"])
    runner.done_steps = 2 + len(report["rows"])
    detail = (f"{row['cycles']} cycles, {row['train_s']:.2f}s training, {row['wall_s']:.2f}s with checks. "
              f"Best minimum pixel CQI {row['best']['minimum']:.2f}% at cycle {row['best']['cycles']}.")
    hit = row["stop"] == "target"
    reason = STOP_LABELS[row["stop"]]
    if row.get("manual_end") and row["stop"] != "manual":
        reason += " · remaining sampling checks stopped manually"
    if row["stop"] == "plateau":
        reason += f" for {row['stale_checks']} consecutive checks"
    runner.add_check("fidelity", _describe(row), "PASS" if hit else "WARN",
                     f"{reason}. {detail}")
    if row.get("manual_end"):
        following = report["cases"][len(report["rows"]):]
        runner.log(f"{_describe(row)} · completed manually. " +
                   (f"Starting {_describe(following[0])}." if following else "Plan complete. Preparing the report."))
    if row["arm"] == 2:
        _grid(runner, report, row)


def _grid(runner, report, row):
    count, height = row["count"], row["height"]
    cols = [r for r in report["rows"] if r["height"]==height and r["count"]==count]
    width = report["sizes"][str(height)][0]
    grid = Image.new("RGB", (2*width, count*(height+32)), "#102038")
    draw = ImageDraw.Draw(grid)
    for col, record in enumerate(cols):
        best = record["best"]
        for i, value in enumerate(best["cqi"]):
            x, y = col*width, i*(height+32)
            label = f"T{record['arm']}  /  {height}p  /  #{i+1}  /  {value:.2f}%  /  cycle {best['cycles']}"
            draw.text((x+8,y+8), label, fill="white")
            with Image.open(runner.out_dir / f"fidelity_{record['id']}_{i+1}.png") as im:
                grid.paste(im, (x,y+32))
    name = f"paired_{count}x{height}.png"
    grid.save(runner.out_dir/name)
    runner.charts_saved.append(name)


def _plot_progress(runner, trace):
    points = {}
    with trace.open(encoding="utf8") as stream:
        for line in stream:
            entry = json.loads(line)
            key = entry["count"], entry["height"]
            points.setdefault(key, {1:[],2:[]})[entry["arm"]].append((entry["train_s"],entry["minimum"]))
    if not points:
        return
    canvas = Image.new("RGB", (990, 60+200*len(points)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((16,12),"Minimum pixel CQI (%) by training time in each stage (seconds)",fill="#14293f")
    colors = {1:"#0360c4",2:"#ba5207"}
    draw.text((16,32),"Test 1   Fixed SC-HFR",fill=colors[1])
    draw.text((207,32),"Test 2   Progressive L3",fill=colors[2])
    for i, ((count,height),series) in enumerate(points.items()):
        y0 = 87+i*200
        xmax = max(1, max(x for values in series.values() for x,_ in values))
        draw.text((16,y0-22),f"{height}p   /   {count} photo(s)",fill="#14293f")
        for score in (0,43,90,100):
            y = y0+1.4*(100-score)
            draw.text((15,y-6),str(score),fill="#446283")
            draw.line((55,y,960,y),fill="#229950" if score==90 else "#dde6ed")
        for tick in range(6):
            draw.text((55+181*tick-5,y0+144),f"{xmax*tick/5:.1f}",fill="#446283")
        for arm, samples in series.items():
            curve = [(55+x*905/xmax, y0+(100-v)*1.4) for x,v in samples]
            if curve:
                if len(curve)>1:
                    draw.line(curve,fill=colors[arm],width=2)
                x,y = curve[-1]
                draw.ellipse((x-3,y-3,x+3,y+3),fill=colors[arm])
    name = "fidelity_progress.png"
    canvas.save(runner.out_dir/name)
    runner.charts_saved.insert(0,name)


class _CheckpointLog:
    """Tail completed measurements once, independently of the worker's transient status."""

    def __init__(self, cases):
        self.offset = 0
        self.specs = {s["id"]:s for s in cases}
        self.records = {}

    def collect(self, runner, work, report):
        path = work / "fidelity_trace.jsonl"
        if not path.is_file():
            return
        with path.open("rb") as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    return  # Retry a partially flushed line on the next poll.
                self.offset = stream.tell()
                entry = json.loads(line)
                key, cycle = entry["id"], entry["cycles"]
                spec = self.specs[key]
                last, record, stale = self.records.get(key, (-1, -1., 0))
                if cycle <= last:
                    continue
                score = entry["minimum"]
                # Do not rely on status polling or the worker's count for the fallback.
                stale = 0 if score >= 90 or round(score,2) > round(record,2) else stale+1
                record = max(record, score)
                self.records[key] = cycle, record, stale
                recent = report.setdefault("recent_checks", [])
                if recent and recent[-1]["id"] != key:
                    recent.clear()
                recent.append(dict(id=key, cycles=cycle, score=score, best=record, stale=stale))
                del recent[:-(PATIENCE+1)]
                runner.log(f"{_describe(spec)} · cycle {cycle} · measured {score:.2f}% · "
                           f"best {record:.2f}% · checks without improvement {stale}/{PATIENCE}")
                if stale >= PATIENCE and not entry.get("stop"):
                    marker = work / f"advance_{key}.json"
                    if not marker.exists():
                        write_json(marker, {"reason":"plateau", "stale_checks":stale})
                        runner.log(f"{_describe(spec)} · five checks without improvement. Ending this stage.")


def _supervise(runner, work, cfg, report, device):
    stop = session_budget(runner.cfg)["stop"]
    cases = cfg["cases"]
    checkpoints = _CheckpointLog(cases)
    usage = {s["id"]: [] for s in cases}
    proc = _launch(work, 0, device, module="src.train.fidelity_worker")
    previous = None
    last_change = time.monotonic()
    sample_at = log_at = 0.

    def collect():
        checkpoints.collect(runner, work, report)
        if "inputs" not in report:
            meta = read_json(work/"inputs.json")
            if meta:
                meta["prompts"] = [scrub_diag(t,runner.secrets,max_len=512) for t in meta["prompts"]]
                report["inputs"] = meta
                info = meta["resolutions"]["480"]
                runner.add_check("fidelity", "Shared input photos", "WARN" if any(info["upscaled"]) else "PASS",
                                 f"480p upscaled crops {sum(info['upscaled'])}/2. "
                                 f"VAE round-trip pixel CQI {info['vae_cqi']}.")
        for spec in cases[len(report["rows"]):]:
            row = read_json(work / f"row_{spec['id']}.json")
            if not row:
                break
            _accept(runner, work, report, row, usage[spec["id"]])

    def advance(stage_id):
        if runner.cancel.is_set() or proc.poll() is not None:
            raise RuntimeError("The fidelity test is no longer running.")
        _request_stage_end(work, checkpoints.specs, stage_id)
        runner.log(f"{_describe(checkpoints.specs[stage_id])} · force stop requested. Keeping the best measurement.")

    runner.fidelity_advance = advance
    try:
        while not runner.cancel.is_set():
            now = time.monotonic()
            if stop is not None and now >= stop-15:
                report["interrupted"] = "Session reserve reached"
                runner.add_check("fidelity","Session reserve","WARN","Stopped with a partial report for the session deadline.")
                break
            code = proc.poll()
            state = read_json(work/"status_0.json", {})
            if state and state.get("protocol") != FIDELITY_PROTOCOL:
                raise RuntimeError("The fidelity worker is out of date. Restart the lab on Kaggle with the updated repository.")
            completed = len(report["rows"])
            collect()
            if len(report["rows"]) != completed or state.get("id") != (previous or {}).get("id"):
                sample_at = 0.
            if code is not None:
                if code:
                    tail = (work/"worker_0.log").read_text(encoding="utf8",errors="replace")[-3500:]
                    runner.log(f"Fidelity worker failed ({code})\n{tail}")
                    raise RuntimeError(f"Fidelity worker exited ({code}). See the diagnostic log.")
                if len(report["rows"]) != len(cases):
                    raise RuntimeError("Missing fidelity results after worker exit.")
                return
            if state != previous:
                if previous and previous.get("id") != state.get("id") and state.get("id"):
                    runner.log(f"Starting {_describe(state)} · progress counter reset")
                previous, last_change = state, now
                report["live"] = state
                title = _describe(state)+" · " if "arm" in state else ""
                detail = state.get("phase","Starting one GPU")
                if "cycles" in state:
                    report.setdefault("time_to_first_check_s", round(time.time()-runner.started_at,2))
                    detail += f" · {state['cycles']} cycles · {state['train_s']:.1f}s training"
                if state.get("best"):
                    detail += f" · best minimum {state['best']['minimum']:.2f}%"
                if state.get("stop"):
                    detail += " · " + STOP_LABELS[state["stop"]]
                elif "stale_checks" in state:
                    detail += f" · checks without improvement {state['stale_checks']}/{PATIENCE}"
                runner.current_check = title + detail
            if now-last_change > (180 if "cycles" in state else 900):
                raise TimeoutError("No progress from the fidelity worker. See the last phase in the log.")
            if now >= sample_at:
                if state.get("phase") == "Training":
                    reading = _monitor({1:device}).get(1)
                    if reading:
                        usage[state["id"]].append(reading[0])
                runner._emit_progress()
                sample_at = now + 1.5
            if now >= log_at and "cycles" not in state:
                runner.log(runner.current_check)
                log_at = now + 20
            runner.cancel.wait(.4)
    finally:
        runner.fidelity_advance = None
        _kill_proc_quiet(proc)
        if runner.cancel.is_set():
            report["interrupted"] = "Stopped by user or session guard"
        state = read_json(work/"status_0.json", {})
        report.pop("live", None)
        trace = work / "fidelity_trace.jsonl"
        if trace.is_file():
            # A cancelled writer may have been between bytes of its final record.
            with trace.open("rb") as source, (runner.out_dir/trace.name).open("wb") as out:
                for line in source:
                    if line.endswith(b"\n"):
                        out.write(line)
            runner.extra_files.append(trace.name)
            try:
                _plot_progress(runner, runner.out_dir/trace.name)
            except (OSError, ValueError) as exc:
                runner.add_check("fidelity", "Progress chart", "WARN", f"{exc}. Scores are available in the trace.")
        if len(report["rows"]) < len(cases):
            collect()
            if state.get("id") and not any(r["id"] == state["id"] for r in report["rows"]):
                report["partial"] = state


def run_fidelity(runner):
    import torch

    if not runner.context.get("trial_source") or runner.cfg.get("tiny") or not torch.cuda.is_available():
        raise ValueError("Select a scanned source with two distinct photos and one CUDA GPU.")
    opts = runner.options
    visible = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")[0].strip()
    uuid = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
    device = uuid if uuid.startswith("GPU-") else visible or "0"
    sizes = {"360":[640,360], "480":[854,480]}
    if opts.fidelity_160:
        sizes["160"] = [284,160]
    cases = _cases(opts.fidelity_160)
    cfg = {k:dict(runner.cfg[k]) for k in ("data","model","caption","text","vae")}
    cfg["data"].pop("sources",None)
    cfg["model"].update(rope_2d=True, repa=False)
    cfg.update(seed=opts.trial_seed, sizes=sizes, cases=cases, every=opts.fidelity_every, protocol=FIDELITY_PROTOCOL,
               supervisor_pid=os.getpid(), session_stop=session_budget(runner.cfg)["stop"],
               limit_s=opts.fidelity_minutes*60, schedule_seconds=300,
               coarse={"360":[384,216], "480":[512,288], "160":[168,96]},
               schedule=dict(lr_schedule="wsd",total_steps=100000,warmup_steps=25,lr=.0001,final_lr=.000001))
    cfg["continue"] = opts.fidelity_continue
    report = {k:cfg[k] for k in ("seed","sizes","coarse","continue","every","limit_s","schedule_seconds","schedule","cases","model")}
    report.update(rows=[], comparisons=[], target=90, patience=PATIENCE, protocol=FIDELITY_PROTOCOL,
                  metric="pixel CQI", sampler="am2_pc", steps=4,
                  noise_seed=cfg["seed"]+1701, optimizer="fused AdamW", coarse_seconds=48,
                  guidance=4., rescale_cfg=.5, gpu=torch.cuda.get_device_name(0),
                  source_version=runner.context["trial_source"]["version"])
    runner.telemetry["fidelity"] = report
    runner.log(f"Fidelity v{FIDELITY_PROTOCOL} · 90% target · check every {cfg['every']} cycles · "
               f"automatically advance after {PATIENCE} checks without improvement.")
    runner._emit_progress()
    with tempfile.TemporaryDirectory(dir=runner.out_dir, prefix="fidelity-") as tmp:
        work = Path(tmp)
        write_json(work/"trial.json",cfg)
        _inputs(runner,work,cfg,minimum=2)
        _supervise(runner,work,cfg,report,device)


def fidelity_summary(report):
    limit = report["limit_s"]
    lines = [
        "## Time to 90% pixel CQI", "",
        f"{report['gpu']} · one GPU · seed {report['seed']} · checks every {report['every']} cycles · "
        + (f"{limit//60} min wall limit per stage." if limit else "No per-stage time limit."),
        f"Training advances after {PATIENCE} consecutive checks without a new best minimum CQI at two decimal places. "
        "The 90% target uses unrounded scores.",
        "Test 1 uses fixed SC-HFR. Test 2 uses L3 and switches to target resolution after 48 training seconds.",
        "Each cycle is one successful update with every image. Four-step AM2-PC uses identical noise for both prompts. "
        "The lowest individual score must reach 90 at the same check. This measures reproduction of seen photos.",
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
        reason = STOP_LABELS[r["stop"]]
        if r.get("manual_end") and r["stop"] != "manual":
            reason += " (sampling ended manually)"
        lines.append(f"| {r['arm']} | {r['count']} | {r['height']}p | {reason} | {point(hit.get('43'))} | {point(hit.get('90'))} | "
                     f"{r['cycles']} | {r['train_s']:.2f} | {r['wall_s']:.2f} | {r['mean_cycle_ms'] or '-'} | "
                     f"{r['total_cycles']} / {r['total_train_s']:.2f} | {scores} | "
                     + (f"{r['alternate_seed']['minimum']:.2f}" if r.get("alternate_seed") else "skipped")
                     + f" | {r['min_steps'] or '-'} |")
    lines += ["", "### Matched comparisons", ""]
    def label(arm):
        return f"Test {arm}" if arm else "tie or no result"
    for p in report["comparisons"]:
        lines.append(f"- {p['count']} image(s) at {p['height']}p · highest observed minimum {label(p['top_cqi'])} · "
                     f"least training time to 90% {label(p['fastest'])} · fewest cycles {label(p['fewest_cycles'])} · "
                     f"fewest sampler steps at best checkpoint {label(p['fewest_sampler_steps'])}")
    if report.get("inputs"):
        info = report["inputs"]
        lines += ["", "### Input checks", "", f"Source sizes {info['source_sizes']}"]
        for h, meta in info["resolutions"].items():
            lines.append(f"- {h}p · upscaled {sum(meta['upscaled'])}/2 · VAE round-trip CQI {meta['vae_cqi']}")
    if report.get("interrupted") or report.get("partial"):
        lines += ["", report.get("interrupted","Interrupted stage. Inspect the diagnostic log.")]
        if report.get("partial",{}).get("best"):
            p = report["partial"]
            lines.append(f"{_describe(p)} · best so far {p['best']['minimum']:.2f}% at cycle {p['best']['cycles']}")
    lines += ["", "See fidelity_trace.jsonl for every checkpoint, including individual scores, and report.json for the "
              "1, 2, 4, 8 and 16-step sweep. Unreached targets have no measured completion time.", ""]
    return lines
