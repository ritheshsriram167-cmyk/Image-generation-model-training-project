"""Kaggle entry point. Heavy imports happen after environment setup."""
import argparse
import shutil
from pathlib import Path

from src.core import config, read, run_dir, setup, temp, workspace


def preflight(c: dict) -> None:
    import torch
    import torchvision
    from diffusers import AutoencoderKL
    from transformers import Florence2ForConditionalGeneration, T5EncoderModel, SiglipModel
    print("PyTorch", torch.__version__, "torchvision", torchvision.__version__, "CUDA", torch.version.cuda)
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name}, {props.total_memory/2**30:.1f} GiB")
    for folder in (temp(c), Path(c["paths"]["output"])):
        print(f"{folder} has {shutil.disk_usage(folder).free/2**30:.1f} GiB free")
    if torch.cuda.device_count() < c["train"]["gpus"] or not torch.distributed.is_nccl_available():
        raise SystemExit("Select GPU T4 x2 and restart the Kaggle session.")
    if tuple(int(s) for s in torch.__version__.split(".")[:2]) < (2, 6):
        raise SystemExit("Use a current Kaggle GPU notebook image with PyTorch >= 2.6.")


def worker(c: dict, action: str) -> None:
    job = read(temp(c) / "worker-selection.json")
    ids = job["ids"]
    if job.get("subset"):
        c["data"]["subset"] = job["subset"]
    if action == "prepare":
        from src.data.prepare import prepare
        prepare(c, ids)
    elif action == "train":
        from src.train.engine import launch
        launch(c, ids)
    elif action == "backup":
        from src.train.backup import retry
        if not c["backup"].get("active"):
            raise RuntimeError("Kaggle backup is disabled.")
        retry(run_dir(c, ids))
    elif action == "generate":
        import torch
        from src.model.dit import DiT
        from src.train.batches import Text
        from src.train.evaluate import Evaluation
        from src.train.storage import checkpoints
        run = run_dir(c, ids)
        files = checkpoints(run)
        if not files:
            raise RuntimeError("No checkpoint found for generation. Train and save a checkpoint first.")
        net = DiT(**c["network"])
        loaded = False
        for ckpt in files:
            try:
                net.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu")["ema"])
                loaded = True
                break
            except Exception as exc:
                print(f"Skipping unreadable checkpoint {ckpt.name}: {exc}", flush=True)
        if not loaded:
            raise RuntimeError("No readable checkpoint found for generation.")
        torch.backends.cuda.enable_flash_sdp(False)
        Evaluation(c, Text(c, torch.device("cuda"))).serve(net.eval().requires_grad_(False).cuda(), run)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="?", default="ui",
                   choices=["ui", "list", "check", "all", "prepare", "train", "sample", "_worker"])
    p.add_argument("--dataset", action="append", default=[], help="Repeat for multiple input paths or HF IDs")
    p.add_argument("--profile", default="full", choices=["full", "lean", "smoke", "overfit"])
    p.add_argument("--tunnel", action="store_true", help="Opt in to a temporary Cloudflare link")
    p.add_argument("--action", help=argparse.SUPPRESS)
    p.add_argument("--weights", type=Path)
    p.add_argument("--prompt")
    p.add_argument("--seed", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--steps", type=int)
    a = p.parse_args()
    c = config(a.profile)
    setup(c)
    from filelock import FileLock, Timeout
    from src.data.sources import discover, source
    from src.server.jobs import foreground
    root = Path(c["paths"]["input"])
    if a.command == "_worker":
        import os
        from contextlib import nullcontext
        lock = FileLock(str(temp(c) / "worker.lock"), timeout=0) if int(os.getenv("LOCAL_RANK", "0")) == 0 else nullcontext()
        with lock:
            worker(c, a.action)
        return
    if a.command == "list":
        print(*discover(root), sep="\n")
        return
    try:
        lock = FileLock(str(temp(c) / "controller.lock"), timeout=0)
        lock.acquire()
    except Timeout:
        p.error("Another controller is running. Stop it before starting a second job.")
    try:
        preflight(c)
        if a.command == "check":
            return
        if a.command == "ui":
            from src.server.serve import serve
            for name in a.dataset:
                source(name, root)
            c["server"]["inputs"] = sorted(set(a.dataset))
            serve(c, a.tunnel)
        elif a.command == "sample":
            if not a.weights or not a.prompt:
                p.error("sample requires --weights and --prompt")
            import torch
            from src.train.storage import load_export
            from src.train.batches import Text
            from src.train.evaluate import Evaluation
            torch.backends.cuda.enable_flash_sdp(False)
            model = load_export(c, a.weights).cuda()
            evaluator = Evaluation(c, Text(c, torch.device("cuda")))
            e = c["eval"]
            image = evaluator.generate(model, [a.prompt], e["seed"] if a.seed is None else a.seed,
                                       a.steps or e["steps"], e["guidance"] if a.guidance is None else a.guidance)
            dest = temp(c) / "sample.png"
            image[0].save(dest)
            print(dest)
        else:
            ids = sorted(set(a.dataset))
            if not ids:
                p.error("Use list, then supply --dataset for each selected source.")
            for name in ids:
                source(name, root)
            for phase in (["prepare", "train"] if a.command == "all" else [a.command]):
                foreground(c, ids, phase)
                if phase == "prepare":
                    state = read(workspace(c, ids) / "status.json")
                    print("Prepared", state["counts"], flush=True)
                elif a.profile == "smoke":
                    run = run_dir(c, ids)
                    stats = read(run / "stats.json")
                    sample = read(run / "samples.json", {})
                    if stats["step"] == c["train"]["steps"]:
                        if (not sample.get("samples") or sample["step"] != stats["step"]
                                or not list(run.glob("step-*.pt"))
                                or not (Path(c["paths"]["output"]) / "image-lab.safetensors").is_file()):
                            raise RuntimeError("Smoke test incomplete. Check the sample and checkpoint logs.")
                        print("Smoke run verified. Checkpoint, EMA export and samples found.")
    finally:
        lock.release()


if __name__ == "__main__":
    main()
