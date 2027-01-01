"""Start an isolated experiment. This file deliberately has no imports from the live lab."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from filelock import FileLock

from common import MODELS, GROUP, digest, layouts, progress, read, write
from report import ARMS, report

HERE = Path(__file__).resolve().parent
BASE = (Path("/kaggle/temp") if Path("/kaggle/working").is_dir() else Path(tempfile.gettempdir()))/"schfr-research"


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="Unique short run name, e.g. pilot01")
    p.add_argument("--data", type=Path, help="Read-only image folder, scanned recursively")
    p.add_argument("--sizes", nargs="+", type=int, default=[512], help="Nested training subset sizes")
    p.add_argument("--seeds", nargs="+", type=int, default=[42], help="Independent paired training seeds")
    p.add_argument("--split-seed", type=int, default=12391)
    p.add_argument("--holdout", type=int, default=64, help="Number for each of validation and test, multiple of 8")
    p.add_argument("--updates", type=int, default=2000, help="Successful optimizer updates per arm")
    p.add_argument("--height", type=int, choices=[360, 480], default=360)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sample-steps", type=int, default=4)
    p.add_argument("--previews", type=int, default=6)
    p.add_argument("--manual-captions-only", action="store_true")
    p.add_argument("--share-prompts", action="store_true", help="Include caption text of preview pairs in HTML")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--resume", action="store_true", help="Continue with identical arguments in the same session")
    p.add_argument("--pause", action="store_true", help="Ask the running pair to checkpoint at an update boundary")
    p.add_argument("--report-only", action="store_true", help="Rebuild a report for completed pairs")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,60}", args.run):
        p.error("Run name must use letters, numbers, hyphens or underscores")
    if args.pause or args.report_only:
        return args
    if not args.data or not args.data.is_dir():
        p.error("--data must be a directory of images")
    args.data = args.data.resolve()
    if args.data == BASE.resolve() or BASE.resolve() in args.data.parents or args.data in BASE.resolve().parents:
        p.error("Input and research scratch must be separate folders")
    if (args.sizes != sorted(set(args.sizes)) or min(args.sizes) < args.batch or
            len(args.seeds) != len(set(args.seeds)) or not all(0 <= s <= 2**31-1 for s in args.seeds)):
        p.error("Use increasing positive sizes >= batch and distinct nonnegative 31-bit seeds")
    if not (args.holdout >= 2*GROUP and args.holdout % GROUP == 0 and 0 <= args.previews <= args.holdout):
        p.error("Use at least 16 prompts per split, in multiples of 8, with previews <= holdout")
    if not (args.updates >= 100 and args.batch > 0 and 1 <= args.sample_steps <= 100):
        p.error("Use at least 100 updates, positive batch and 1–100 sampling steps")
    if args.updates * args.batch < max(args.sizes):
        p.error("Raise updates or reduce the largest size so every training image is seen at least once")
    return args


def config(args):
    sources = sorted([*HERE.glob("*.py"), *(HERE/"core").glob("*.py")])
    revision = digest([(p.name, p.read_text(encoding="utf-8")) for p in sources])
    versions = {lib: importlib.metadata.version(lib) for lib in
                ("torch", "transformers", "diffusers", "numpy", "Pillow", "tokenizers")}
    return dict(run=args.run, data=str(args.data), sizes=args.sizes, seeds=args.seeds,
                split_seed=args.split_seed, holdout=args.holdout, updates=args.updates, height=args.height,
                width=640 if args.height == 360 else 856, display_width=640 if args.height == 360 else 854,
                batch=args.batch, sample_steps=args.sample_steps, previews=args.previews,
                auto_caption=not args.manual_captions_only, share_prompts=args.share_prompts,
                gradient_checkpointing=args.gradient_checkpointing, source=revision, versions=versions,
                single_gpu=args.single_gpu, models=MODELS)


def environment():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("KAGGLE_", "MEGA_", "LAB_", "GOOGLE_", "AWS_")) or key in (
                "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "TRANSFORMERS_CACHE", "PYTHONPATH", "RANK", "WORLD_SIZE",
                "LOCAL_RANK", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_ASSETS_CACHE"):
            env.pop(key, None)
    env.update(HF_HOME=str(BASE/"downloads"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
               TORCH_HOME=str(BASE/"downloads"/"torch"), TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    # The Kaggle notebook installs its private wheels beside this copy of the scripts.
    if (HERE/"packages").is_dir():
        env["PYTHONPATH"] = str(HERE/"packages")
    return env


def devices(env):
    # Probe in a short-lived interpreter, leaving the supervisor without a CUDA context.
    count = int(subprocess.check_output([sys.executable, "-B", "-c",
                "import torch; print(torch.cuda.device_count())"], text=True, env=env).strip())
    if count < 1:
        raise RuntimeError("Choose a GPU accelerator in Kaggle before running this notebook.")
    visible = env.get("CUDA_VISIBLE_DEVICES")
    return [d.strip() for d in visible.split(",")][:count] if visible else list(map(str, range(count)))


def group(root, jobs, env, on_progress=None):
    workers = []
    try:
        for gpu, script, *args in jobs:
            cmd = [sys.executable, "-B", str(HERE/script), str(root), *map(str, args)]
            workers.append(subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=gpu), cwd=root))
        while True:
            codes = [p.poll() for p in workers]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"Research worker stopped with codes {codes}. See its error above. "
                                   "Prior checkpoints remain available.")
            if on_progress is not None:
                on_progress()
            if all(code == 0 for code in codes):
                return
            time.sleep(.5)
    finally:
        for child in workers:
            if child.poll() is None:
                child.terminate()
        for child in workers:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def run(root, args):
    c = config(args)
    cfg = root/"config.json"
    if cfg.exists():
        if not args.resume:
            raise ValueError(f"{args.run} exists. Choose a fresh ID, or --resume the same settings.")
        if read(cfg) != c:
            raise ValueError("Settings, software or source changed. Use a fresh run ID.")
    else:
        if args.resume:
            raise ValueError("Nothing to resume in this session")
        if root.exists() and any(root.iterdir()):
            raise ValueError("Run folder already contains unrelated files")
        root.mkdir(exist_ok=True)
        write(cfg, c)
    (root/"PAUSE").unlink(missing_ok=True)
    env = environment()
    cards = devices(env)
    parallel = len(cards) >= 2 and not c["single_gpu"]
    progress("lab", f"{root} · {'paired GPUs' if parallel else 'sequential single GPU'} · "
             f"{len(c['sizes'])*len(c['seeds'])} comparisons · {c['updates']} updates each")
    if not (root/"ready.json").exists():
        group(root, [(",".join(cards[:2]) if parallel else cards[0], "prepare.py")], env)
    if (root/"PAUSE").exists():
        progress("lab", "Paused during preparation. Use --resume to continue.")
        return
    import numpy as np
    for name, (dtype, shape) in layouts(c).items():
        if (root/(name+".bin")).stat().st_size != int(np.prod(shape))*np.dtype(dtype).itemsize:
            raise RuntimeError("Incomplete cache. Use a new run ID.")
    if digest(read(root/"manifest.json")) != read(root/"ready.json")["fingerprint"]:
        raise RuntimeError("Cached manifest changed. Use a new run ID.")
    # Train independently. Only completed pairs may enter the comparison report.
    pairs = [(n, seed) for n in c["sizes"] for seed in c["seeds"]]
    def done(n, seed, arm):
        return (root/f"n{n}-s{seed}-{arm}"/"complete.json").is_file()

    pending = []
    for index, (n, seed) in enumerate(pairs):
        for arm in (ARMS if index%2 == 0 else ARMS[::-1]):
            if not done(n, seed, arm):
                pending.append([arm, n, seed])
    if not pending:
        report(root)
        return
    workers = min(2 if parallel else 1, len(pending))
    written = set()
    def update_reports():
        complete = {(n, seed) for n, seed in pairs if all(done(n, seed, arm) for arm in ARMS)}
        if complete != written:
            report(root)
            written.update(complete)

    with tempfile.TemporaryDirectory(dir=root, prefix="queue-") as temp:
        queue = Path(temp)
        for i, work in enumerate(pending):
            name = f"first_{i}" if i < workers else f"job_{i:06d}"
            write(queue/(name+".json"), work)
        jobs = [(cards[i], "train.py", "--queue", queue, i) for i in range(workers)]
        progress("lab", f"{len(pending)} jobs · {workers} persistent workers · GPUs {cards[:workers]}")
        group(root, jobs, env, on_progress=update_reports)
    if (root/"PAUSE").exists():
        progress("lab", "Paused. Resume with the same arguments and --resume.")
    elif len(written) != len(pairs):
        raise RuntimeError("Queue finished without a result for every pair. Resume to recover missing jobs.")


if __name__ == "__main__":
    args = options()
    root = BASE/args.run
    if root.is_symlink():
        raise ValueError("Run folder must not be a symbolic link")
    if args.pause:
        if not (root/"config.json").exists():
            raise ValueError("Unknown research run")
        (root/"PAUSE").touch()
    else:
        BASE.mkdir(parents=True, exist_ok=True)
        with FileLock(str(BASE/"worker.lock"), timeout=0):
            if args.report_only:
                report(root)
            else:
                run(root, args)
