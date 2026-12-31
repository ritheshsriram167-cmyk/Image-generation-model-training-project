"""Benchmark preparation and training with live nvidia-smi telemetry, torch.profiler, and 2-GPU DDP support."""
import argparse
import json
import tempfile
import os
import numpy as np
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import yaml
from PIL import Image

from src.config import ROOT, load_config, resolve_scratch, setup_runtime, worker_env
from src.control.monitor import HardwareMonitor
from src.data.coordinator import coordinate
from src.data.verify import verify_run
from src.data.worker import run_worker
from src.train.train import train_loop


def _generate_synthetic_images(folder: Path, count: int, size: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(99)
    for i in range(count):
        pixels = rng.integers(0,256,(16,16,3),dtype=np.uint8)
        Image.fromarray(pixels).resize((size,size),Image.Resampling.BICUBIC).save(folder/f"img_{i:07d}.jpg",quality=85)


class _GpuPoller:
    """Background nvidia-smi sampler running continuously during prep/training."""

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.samples: list[dict] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not torch.cuda.is_available():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=3,
                )
                util, mem = [], []
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2:
                        util.append(int(float(parts[0])))
                        mem.append(int(float(parts[1])))
                if util:
                    self.samples.append({"ts": time.time(), "util": util, "mem_mib": mem})
            except Exception:
                pass
            self.stop_event.wait(self.interval_s)

    def stop(self) -> dict:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if not self.samples:
            return {"samples": 0, "avg_util_pct": [], "peak_mem_mib": []}
        ng = max(len(s["util"]) for s in self.samples)
        avg_util = [
            round(sum(s["util"][i] for s in self.samples if i < len(s["util"])) / max(1, sum(1 for s in self.samples if i < len(s["util"]))), 1)
            for i in range(ng)
        ]
        peak_mem = [max((s["mem_mib"][i] for s in self.samples if i < len(s["mem_mib"])), default=0) for i in range(ng)]
        return {"samples": len(self.samples), "avg_util_pct": avg_util, "peak_mem_mib": peak_mem}


def _profile_summary(c: dict, data_dir: Path, train_dir: Path, dev: torch.device) -> list[dict]:
    """Capture a short torch.profiler trace of 2 CPU/CUDA training steps."""
    try:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU]
        if dev.type == "cuda":
            acts.append(ProfilerActivity.CUDA)
        prof_c = dict(c)
        prof_c["train"] = dict(c["train"], cycles=None, total_steps=2, eval_every=10**9, score_every=10**9, kid_every=0, checkpoint_every=10**9)
        prof_dir = train_dir / "prof"
        prof_dir.mkdir(parents=True, exist_ok=True)
        with profile(activities=acts, record_shapes=False) as prof:
            train_loop(prof_c, data_dir, prof_dir, rank=0, world=1, device=dev)
        rows = prof.key_averages()
        top = sorted(rows, key=lambda r: getattr(r, "cpu_time_total", 0), reverse=True)[:5]
        return [
            {
                "op": r.key,
                "cpu_ms": round(getattr(r, "cpu_time_total", 0.0) / 1000.0, 2),
                "cuda_ms": round(getattr(r, "device_time_total", getattr(r, "cuda_time_total", 0.0)) / 1000.0, 2),
            }
            for r in top
        ]
    except Exception as exc:
        return [{"error": str(exc)}]


def run_benchmark(tiny=False, images=None, steps=None, dataset=None, *, compile_model=False,
                  use_profiler=False, unit_size=None, batch=None, overlap=False, preview_steps=None,
                  validation_batch=1, scratch=None, cache_features=False, group_shard_reads=True,
                  length_buckets=False, lr_schedule="wsd", loss_type=None, compare_losses=False):
    from collections import Counter
    from src.control.controller import Controller, _terminate_proc
    from src.data.catalog import scan_source,make_plan
    from src.config import read_json,write_json,resolve_input_root,temporary_path
    started=time.perf_counter()
    images = (40 if tiny else 1000) if images is None else images
    steps = (10 if tiny else 200) if steps is None else steps
    if images < 2 or steps<1:
        raise ValueError("Need two images and one update")
    c=load_config(tiny=tiny)
    c.update(benchmark=True,offline_benchmark=True)
    base=temporary_path(scratch, resolve_scratch(c))
    base.mkdir(parents=True,exist_ok=True)
    bench=Path(tempfile.mkdtemp(prefix="benchmark-",dir=base)).resolve()
    c["data"]["input_root"]=str(resolve_input_root(c))
    c["storage"].update(scratch_dir=str(bench),backup="none",restore_run_id="")
    c["train"].update(cycles=None, total_steps=steps, compile=compile_model, eval_every=10**9, score_every=10**9,
                      kid_every=0, checkpoint_every=steps)
    c["score"].update(validation_batch=validation_batch,cache_features=cache_features)
    c["train"].update(group_shard_reads=group_shard_reads, lr_schedule=lr_schedule)
    if loss_type:
        c["train"]["loss_type"] = str(loss_type)
    c["text"]["length_buckets"] = length_buckets
    if batch is not None:
        c["train"]["batch_per_gpu"]=batch
    if preview_steps is not None:
        c["train"]["preview_steps"]=preview_steps
    gpus = 0 if tiny else torch.cuda.device_count()
    if not tiny and not gpus:
        raise RuntimeError("Full benchmark requires CUDA. Use --tiny on CPU.")
    from src.config import validate_config
    validate_config(c)
    setup_runtime(c)
    monitor=HardwareMonitor(bench)
    if not dataset:
        synthetic=bench/"data"/"synth"
        _generate_synthetic_images(synthetic,images,64 if tiny else 320)
        dataset=str(synthetic)
    row=scan_source(c,dataset)
    plan=make_plan(c,[row],"count",min(images,row["images"]))
    c["data"]["work_unit_images"]=unit_size or min(c["data"]["work_unit_images"],max(1,plan["count"]//max(1,2*gpus)))
    data,train=bench/"bench-data",bench/"bench-train"
    data.mkdir()
    train.mkdir()
    dev=torch.device("cuda",0) if gpus else torch.device("cpu")
    report={"root":str(bench),"tiny":tiny,"device":str(dev),"world":max(1,gpus),"compile":compile_model,
            "mode":"controller" if overlap else "sequential","setup_s":time.perf_counter()-started,
            "lr_schedule":lr_schedule,"preview_steps":preview_steps or c["sample"]["steps"],
            "group_shard_reads":group_shard_reads,"length_buckets":length_buckets,
            "unit_size":c["data"]["work_unit_images"],"validation_batch":validation_batch}
    poller=_GpuPoller()
    poller.start()
    try:
        start=time.perf_counter()
        if overlap:
            ctrl=Controller(c)
            try:
                ctrl.start_background_services()
                ctrl.catalog.rows[dataset]=row
                ctrl.confirm_selection([dataset],"count",plan["count"],{dataset:row["version"]})
                ctrl.start_prepare([dataset],selection=plan["id"],train_when_ready=True)
                while ctrl.is_busy():
                    if time.perf_counter()-start>7200:
                        raise TimeoutError("Controller benchmark timeout")
                    time.sleep(.05)
                if ctrl.state.get()["stage"]!="finished":
                    raise RuntimeError(str(ctrl.state.get()))
                data,train=ctrl._data_dir(),ctrl._train_dir()
            finally:
                ctrl.shutdown()
            report["controller_s"]=time.perf_counter()-start
        else:
            coordinate(c,[dataset],data,subset=plan,gpu_count=max(1,gpus))
            report["coordinator_s"]=time.perf_counter()-start
            start=time.perf_counter()
            cfg=bench/"benchmark.yaml"
            cfg.write_text(yaml.safe_dump(c),encoding="utf8")
            if gpus<2:
                run_worker(c,data,gpu_index=0 if gpus else None)
            else:
                procs=[]
                try:
                    for rank in range(gpus):
                        cmd = [sys.executable, "-u", str(ROOT / "run.py"), "_prep_worker", "--config", str(cfg),
                               "--data-dir", str(data), "--gpu", str(rank)]
                        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=worker_env(world=gpus), start_new_session=os.name == "posix"))
                    for p in procs:
                        if p.wait(timeout=3600):
                            raise RuntimeError("Prep worker failed")
                finally:
                    for p in procs:
                        _terminate_proc(p)
            report["worker_s"]=time.perf_counter()-start
            report["prep_gpu"]=poller.stop()
            start=time.perf_counter()
            verify_run(c,data)
            report["verify_s"]=time.perf_counter()-start
            poller=_GpuPoller()
            poller.start()
            start=time.perf_counter()
            if gpus>=2:
                cmd = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(gpus),
                       str(ROOT / "run.py"), "_train_worker", "--config", str(cfg), "--data-dir", str(data), "--train-dir", str(train)]
                p = subprocess.Popen(cmd, cwd=ROOT, env=worker_env(world=gpus), start_new_session=os.name == "posix")
                try:
                    if p.wait(timeout=7200):
                        raise RuntimeError("Training failed")
                finally:
                    _terminate_proc(p)
            else:
                train_loop(c,data,train,device=dev)
            report["train_s"]=time.perf_counter()-start
    finally:
        report["gpu_live_telemetry"]=poller.stop()
    report["overall_s"]=time.perf_counter()-started
    work=Counter()
    for path in (data/"units/done").glob("*.done"):
        record=read_json(path)
        work[record["worker_id"]]+=record["kept"]+record["rejected"]
    if len(work)<gpus:
        raise RuntimeError(f"Uneven GPU coverage {work}. Try smaller units or more inputs.")
    status=read_json(train/"exit_status.json",{})
    if status.get("status")!="finished" or status["step"]!=steps:
        raise RuntimeError(f"Incomplete benchmark: {status}")
    stats=read_json(train/"stats.json")
    counts=read_json(data/"summary.json")["counts"]
    durations=status["step_seconds"]
    steady=durations[5:] or durations
    phase=status["phase_seconds"]
    report.update(prep_by_worker=dict(work),images_found=counts["found"],images_kept=counts["kept"],
                  train_steps=status["step"],train_batch_per_gpu=stats["batch_per_gpu"],attempts=status["attempts"],
                  consumed_images=status["data_pos"],data_wait_pct=stats["data_wait_pct"],phase_seconds=dict(phase,upload=0),
                  step_p50_ms=float(np.percentile(steady,50)*1000),step_p95_ms=float(np.percentile(steady,95)*1000),
                  loss=stats["loss"],validation=stats.get("val"),hardware=monitor.snapshot(),
                  ranks=[read_json(train/f"rank-{i}.json") for i in range(max(1,gpus))])
    if not overlap:
        report.update(worker_img_per_s=counts["encoded"]/report["worker_s"],
                      train_img_per_s=status["data_pos"]/report["train_s"],
                      save_eval_pct=100*(phase["save"]+phase["evaluation"])/report["train_s"])
    if use_profiler:
        report["profiler_top_ops"]=_profile_summary(c,data,train,dev)
    if compare_losses and not overlap:
        cmp = {}
        cmp_steps = min(steps, 4 if tiny else 10)
        for lt_name in ("sc_hfr_latent", "l3_dual_space"):
            lt_cfg = json.loads(json.dumps(c))
            lt_cfg["train"].update(cycles=None, total_steps=cmp_steps, loss_type=lt_name, eval_every=10**9, score_every=10**9, kid_every=0, checkpoint_every=cmp_steps)
            lt_dir = bench / f"cmp-{lt_name}"
            lt_dir.mkdir(exist_ok=True)
            t_lt0 = time.perf_counter()
            train_loop(lt_cfg, data, lt_dir, device=dev)
            dt_lt = max(time.perf_counter() - t_lt0, 1e-6)
            lt_exit = read_json(lt_dir / "exit_status.json", {})
            durs = lt_exit.get("step_seconds") or []
            steady_lt = durs[1:] or durs
            cmp[lt_name] = {
                "steps": cmp_steps,
                "total_s": round(dt_lt, 4),
                "step_p50_ms": round(float(np.percentile(steady_lt, 50) * 1000), 2) if steady_lt else None,
            }
        report["loss_comparison"] = cmp
    write_json(bench/"report.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tiny", "overlap", "cache-features", "length-buckets", "compare-losses"):
        p.add_argument("--" + name, action="store_true")
    p.add_argument("--group-shard-reads", action=argparse.BooleanOptionalAction, default=True)
    for name in ("steps", "images", "unit-size", "batch", "preview-steps"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--validation-batch", type=int, default=1)
    p.add_argument("--lr-schedule", choices=["wsd", "hold_cosine", "cosine"], default="wsd")
    p.add_argument("--loss-type", choices=["mse", "l3_dual_space", "l6_norm_adaptive", "sc_hfr_latent"], default=None)
    p.add_argument("--dataset")
    p.add_argument("--scratch")
    p.add_argument("--compile", dest="compile_model", action="store_true")
    p.add_argument("--profile", dest="use_profiler", action="store_true")
    run_benchmark(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
