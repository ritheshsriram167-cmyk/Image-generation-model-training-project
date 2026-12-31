"""Coordinate matched GPU trials. Only completed pairs contribute to comparisons."""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

from src.config import ROOT, read_json, worker_env, write_json
from src.data.catalog import allowed_roots, sampled_rows, validate_source
from src.train.system_test import _kill_proc_quiet, scrub_diag


def _inputs(runner, work, cfg, *, minimum=10):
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
    write_json(work / "candidates.json", dict(rows=candidates,
               hf=None if local_path is not None else source["id"]))


def _launch(work, arm, gpu, *, module="src.train.prototype_worker"):
    env = worker_env(world=1 if arm == 0 else 2)
    for key in ("KAGGLE_USER_SECRETS_TOKEN", "KAGGLE_IAP_TOKEN", "LAB_SECRET_SNAPSHOT",
                "LAB_NOTEBOOK_SECRET_FD", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    with (work / f"worker_{arm}.log").open("wb") as log:
        return subprocess.Popen([sys.executable, "-m", module, str(work), str(arm)],
                                cwd=ROOT, env=env, start_new_session=os.name=="posix", stdout=log, stderr=subprocess.STDOUT)


def _monitor(devices):
    """Best-effort GPU samples. Require a matching ID before attributing a reading."""
    result = {}
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            timeout=2, text=True, stderr=subprocess.DEVNULL)
        for line in raw.splitlines():
            index, uuid, util, power = [s.strip() for s in line.split(",")]
            for arm, device in devices.items():
                if index == device or uuid == device:
                    result[arm] = (float(util), float(power) if power.replace(".", "", 1).isdigit() else None)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return result


def _collect_pair(runner, work, report, mark, usage):
    rows = [read_json(work / f"result_{arm}_{mark}.json") for arm in (1,2)]
    if not all(rows):
        return False
    for row in rows:
        arm = row["arm"]
        samples = usage[arm]
        power = [p for u, p in samples if p is not None]
        row["gpu_samples"] = len(samples)
        row["gpu_pct"] = round(sum(u for u, p in samples)/len(samples), 1) if samples else None
        row["estimated_gpu_wh"] = round(sum(power)/len(power)*row["train_s"]/3600, 3) if power else None
        row["gpu"] = report["gpu_by_arm"][str(arm)]
    # An unusually slow update must not silently buy one arm extra training.
    timed = all(mark <= r["train_s"] <= mark+2 for r in rows)
    pair = dict(target_s=mark, matched=timed, arms=rows, comparisons=[])
    # Look for cheaper settings that reach both observed alignment scores of
    # the original 16-step baseline. Do not turn this into a quality score.
    ref = next(s for s in rows[0]["samples"] if s["sample_steps"] == 16)
    candidates = []
    if timed and "novel" in ref and ref["novel"]["margin"] > 0:
        for row in rows:
            for sample in row["samples"]:
                if (sample["sample_steps"] < 16 and "novel" in sample
                        and sample["ms_image"] < ref["ms_image"]
                        and all(sample["novel"][k] >= ref["novel"][k] for k in ("logit", "margin"))):
                    candidates.append(dict(arm=row["arm"], steps=sample["sample_steps"],
                                           ms_image=sample["ms_image"],
                                           speedup=round(ref["ms_image"]/sample["ms_image"], 2)))
    pair["faster_match"] = min(candidates, key=lambda x:x["ms_image"], default=None)
    for a, b in zip(*(r["samples"] for r in rows), strict=True):
        steps = a["sample_steps"]
        if b["sample_steps"] != steps:
            raise ValueError("Mismatched generation budgets")
        comp = dict(sample_steps=steps, novel_leader=None, delta_logit=None,
                    faster=1 if a["ms_image"] < b["ms_image"] else 2 if a["ms_image"] > b["ms_image"] else None)
        if timed and "novel" in a and "novel" in b:
            delta = round(b["novel"]["logit"]-a["novel"]["logit"], 4)
            comp.update(delta_logit=delta, novel_leader=2 if delta>0 else 1 if delta<0 else None,
                        p2_prompt_wins=sum(y>x for x,y in zip(a["novel"]["per_prompt"], b["novel"]["per_prompt"])))
        pair["comparisons"].append(comp)
    count = len(report["inputs"]["prompts"])
    # Contact sheet shows generated images only. Full-resolution samples stay in the ZIP.
    columns = [(a, s["sample_steps"]) for s in rows[0]["samples"] for a in (1,2)]
    sheet = Image.new("RGB", (len(columns)*256+88, 40+count*148), "#102038")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 12), f"{mark//60} min", fill="white")
    for col, (arm, steps) in enumerate(columns):
        x = 88+col*256
        draw.text((x,12), f"Prototype {arm} / {steps} steps", fill="#b1dcff")
        for i in range(count):
            y = 36+i*148
            if col == 0:
                label = f"Seen {i+1}" if i<10 else f"New {i-9}"
                draw.text((8,y+63), label, fill="white" if i<10 else "#6ef1c7")
            name = f"p{arm}_{mark}_{steps}_{i:02}.jpg"
            with Image.open(work/name) as im:
                sheet.paste(im.resize((252,142), Image.Resampling.LANCZOS), (x,y))
            (work/name).replace(runner.out_dir/name)
            runner.extra_files.append(name)
    name = f"prototype_{mark}s.png"
    sheet.save(runner.out_dir/name)
    runner.charts_saved.append(name)
    report["pairs"].append(pair)
    valid = timed and all("novel" in s for r in rows for s in r["samples"])
    detail = " · ".join(f"P{r['arm']} {r['steps']} updates in {r['train_s']:.2f}s" for r in rows)
    if not timed:
        detail += " · Budget overrun. Excluded from quality ranking."
    if not all("novel" in s for r in rows for s in r["samples"]):
        errors = ", ".join(f"P{r['arm']} {r['score_error']}" for r in rows if r["score_error"])
        detail += f" · SigLIP unavailable ({errors}). Inspect generated images manually."
    runner.add_check("prototypes", f"Paired {mark//60}-minute evaluation", "PASS" if valid else "WARN", detail)
    return True


def _run_workers(runner, work, cfg, report, devices, *, preparing):
    procs = {}
    phase = "Shared preparation" if preparing else "Paired training"
    last_progress = {}
    start = time.monotonic()
    deadline = start + (900 if preparing else cfg["marks"][-1]+1200)
    usage = {1: [], 2: []}
    poll_at = log_at = start
    marks = cfg["marks"]
    pending = list(marks)
    try:
        for arm in ([0] if preparing else [1,2]):
            procs[arm] = _launch(work, arm, devices[arm or 1])
        while not runner.cancel.is_set():
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError(f"{phase} timed out. Check model downloads and available GPU memory.")
            statuses = {a:read_json(work/f"status_{a}.json", {}) for a in procs}
            codes = {a:p.poll() for a,p in procs.items()}
            for arm, code in codes.items():
                state = statuses[arm]
                if arm not in last_progress or state != last_progress[arm][0]:
                    last_progress[arm] = state, now
                if state.get("phase") == "Training" and now-last_progress[arm][1] > 90:
                    raise TimeoutError(f"Test {arm} made no training progress for 90 seconds.")
                if code:
                    tail = (work/f"worker_{arm}.log").read_text(encoding="utf-8",errors="replace")[-3500:]
                    runner.log(f"{phase} worker {arm} failed ({code})\n{tail}")
                    raise RuntimeError(f"{phase} worker {arm} exited ({code}). See the test log.")
            if not preparing and pending:
                target = pending[0]
                gate = work/f"go_{target}.json"
                if not gate.exists() and all(s.get("phase")=="Ready" and s.get("mark")==target
                                             for s in statuses.values()):
                    if statuses[1]["initial_hash"] != statuses[2]["initial_hash"]:
                        raise RuntimeError("Initial weights differ. Comparison aborted.")
                    report["initial_sha256"] = statuses[1]["initial_hash"]
                    report.setdefault("setup_s", round(time.time()-runner.started_at, 2))
                    checkpointing = any(s.get("checkpointing") for s in statuses.values())
                    report["grad_checkpointing"] = checkpointing
                    if checkpointing and target == marks[0]:
                        runner.log("Memory pressure at full resolution. Both arms will recompute activations.")
                    write_json(gate, {"start":time.monotonic()+.3, "checkpointing":checkpointing})
                    runner.log(f"Both models ready. Continuing to {target}s of cumulative training.")
                if _collect_pair(runner, work, report, target, usage):
                    pending.pop(0)
                    poll_at = 0.
            if now >= poll_at:
                if preparing:
                    runner.current_check = statuses[0].get("phase", "Loading image tools")
                else:
                    if any(s.get("phase")=="Training" for s in statuses.values()):
                        for arm, values in _monitor(devices).items():
                            if statuses[arm].get("phase")=="Training":
                                usage[arm].append(values)
                    progress = min(s.get("seconds",0) for s in statuses.values())
                    runner.done_steps = 2 + min(marks[-1], int(progress))
                    runner.current_check = "  |  ".join(
                        f"P{a} {s.get('phase','Starting')} {s.get('stage','')} "
                        f"{int(s.get('seconds',0))}s · {s.get('steps',0)} updates" for a,s in statuses.items())
                    report["live"] = statuses
                if now >= log_at:
                    runner.log(runner.current_check)
                    log_at = now+15
                runner._emit_progress()
                poll_at = now+2
            if all(c == 0 for c in codes.values()):
                if pending and not preparing:
                    raise RuntimeError("Both workers exited without matching checkpoint results.")
                if not preparing:
                    runner.done_steps = 2 + marks[-1]
                return
            runner.cancel.wait(.18)
    finally:
        for p in procs.values():
            _kill_proc_quiet(p)
        if not preparing:
            report["traces"] = {str(a):read_json(work/f"trace_{a}.json", []) for a in procs}
            report.pop("live", None)
        if runner.cancel.is_set():
            runner.log(f"{phase} cancelled. Both GPUs released.")


def run_comparison(runner):
    import torch
    if not runner.context.get("trial_source"):
        raise ValueError("Open Test and select a scanned dataset.")
    if runner.cfg.get("tiny") or torch.cuda.device_count() < 2:
        raise ValueError("This comparison requires two CUDA GPUs and real data. Select GPU T4 x2 in Kaggle.")
    opts = runner.options
    marks = [120,300] + ([600] if opts.trial_minutes == 10 else [])
    slots = [1,0] if opts.swap_gpus else [0,1]
    visible = [s.strip() for s in os.environ.get("CUDA_VISIBLE_DEVICES","").split(",") if s.strip()]
    devices = {}
    for arm, index in enumerate(slots, 1):
        uuid = str(getattr(torch.cuda.get_device_properties(index), "uuid", ""))
        devices[arm] = uuid if uuid.startswith("GPU-") else (visible[index] if index<len(visible) else str(index))
    if len(set(devices.values())) != 2:
        raise ValueError("Two distinct CUDA devices are required.")
    cfg = {k:dict(runner.cfg[k]) for k in ("data","model","caption","text","vae","score")}
    cfg["data"].pop("sources", None)
    cfg["model"].update(rope_2d=True, repa=False)
    cfg.update(marks=marks, seed=opts.trial_seed,
               schedule=dict(lr_schedule="wsd", total_steps=100000, warmup_steps=25, lr=.0001, final_lr=.000001))
    report = dict(seed=cfg["seed"], marks=marks, resolution=[640,360], batch=10, sampler="am2_pc",
                  guidance=4., rescale_cfg=.5, gpu_by_arm={"1":slots[0],"2":slots[1]}, pairs=[], schedule=cfg["schedule"],
                  architecture=cfg["model"], source_version=runner.context["trial_source"]["version"],
                  methods=["SC-HFR 640x360","L3 384x216 for 48s then 640x360"],
                  optimizer="fused AdamW", weight_decay=.01, grad_clip=1., ema="min(0.999,(1+step)/(10+step))",
                  precision="FP16 autocast / FP32 losses", timing="Cumulative training only, synchronized after each update")
    runner.telemetry["prototypes"] = report
    with tempfile.TemporaryDirectory(dir=runner.out_dir, prefix="trial-") as tmp:
        work = Path(tmp)
        write_json(work/"trial.json", cfg)
        _inputs(runner, work, cfg)
        _run_workers(runner, work, cfg, report, devices, preparing=True)
        if runner.cancel.is_set():
            return
        meta = read_json(work/"inputs.json")
        meta["prompts"] = [scrub_diag(t,runner.secrets,max_len=512) for t in meta["prompts"]]
        report["inputs"] = meta
        runner.add_check("prototypes", "Shared real dataset", "PASS" if meta["validation_count"] else "WARN",
                         f"10 unique crops · {meta['upscaled_train']} upscaled · {meta['validation_count']} held out · "
                         f"{len(meta['prompts'])-10} new prompts")
        _run_workers(runner, work, cfg, report, devices, preparing=False)
        if not runner.cancel.is_set():
            report["weights"] = [f"prototype_{a}.safetensors" for a in (1,2)]


def comparison_summary(report):
    lines = [
        "## 360p training comparison", "",
        f"Seed {report['seed']} · P1 on GPU {report['gpu_by_arm']['1']} · P2 on GPU {report['gpu_by_arm']['2']}",
        "P1 uses fixed SC-HFR. P2 uses L3 at 384×216 for 48 s, then continues at 640×360.",
        "Both start from identical random weights and use GPU AdamW, WSD, FP16, EMA and ten real training crops.",
        "The clock excludes shared preparation, warm-up, evaluation and barriers. Both generate 640×360 with AM2-PC, CFG 4 and rescale 0.5.",
        "Times per image include sampling and VAE decoding at batch two. Energy estimates use GPU power samples during training only.",
        "", "| Minutes | Arm | Train s | Updates | Coarse | img/s | Peak GiB | GPU % | Avg CPU cores | Est. Wh | Held-out flow MSE |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    def val(x):
        return "–" if x is None else str(round(x,4))
    for pair in report["pairs"]:
        for row in pair["arms"]:
            lines.append(f"| {pair['target_s']//60} | P{row['arm']} | " + " | ".join(
                val(row.get(k)) for k in ("train_s","steps","coarse_steps","images_s","train_peak_gib",
                                         "gpu_pct","avg_cpu_cores","estimated_gpu_wh","validation_mse")) + " |")
    lines += ["", "| Minutes | Arm | Sampler steps | ms/img | Seen logit | New logit | New margin | New top-1 |",
              "|---|---|---|---|---|---|---|---|"]
    for pair in report["pairs"]:
        for row in pair["arms"]:
            for s in row["samples"]:
                new = s.get("novel",{})
                lines.append(f"| {pair['target_s']//60} | P{row['arm']} | {s['sample_steps']} | {s['ms_image']} | "
                             f"{val(s.get('seen',{}).get('logit'))} | {val(new.get('logit'))} | "
                             f"{val(new.get('margin'))} | {val(new.get('top1'))} |")
    lines += ["", "Higher SigLIP logits and matched-minus-other margins suggest better prompt alignment. "
              "Top-1 is the fraction where the matching prompt ranked first in its group. Lower held-out flow MSE is better. "
              "Training losses are different objectives. Compare the images for artifacts and memorization.",
              "Novel prompts share a noise draw. Low RGB spread suggests little response to prompt changes. "
              "Near-zero nearest training MAE flags possible copies in reduced 64×36 images.",
              "Ten images are a pilot. Repeat with GPUs swapped and more seeds before changing production.", ""]
    for pair in report["pairs"]:
        match = pair["faster_match"]
        if match:
            lines.append(f"- {pair['target_s']//60} min · P{match['arm']} at {match['steps']} steps matched or exceeded "
                         f"P1's 16-step new-prompt logit and margin at {match['speedup']}× sampling throughput.")
        else:
            lines.append(f"- {pair['target_s']//60} min · No faster match established against P1 at 16 steps.")
        for comp in pair["comparisons"]:
            lead = comp["novel_leader"]
            verdict = f"P{lead} ahead" if lead else "tied or unranked"
            lines.append(f"- {pair['target_s']//60} min · {comp['sample_steps']} steps · new-prompt alignment {verdict} "
                         f"(P2 minus P1 {val(comp['delta_logit'])})")
    if report.get("inputs"):
        info = report["inputs"]
        lines += ["", f"Upscaled crops {info['upscaled_train']}/10 · held-out images {info['validation_count']}",
                  "", "### Prompt order in each grid", ""]
        for i, prompt in enumerate(info["prompts"]):
            label = f"Seen {i+1}" if i<10 else f"New {i-9}"
            lines.append(f"- {label} · {' '.join(prompt.split())}")
    return lines + [""]
