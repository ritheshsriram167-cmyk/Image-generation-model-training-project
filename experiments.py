"""Controlled E0-E7 ablation runner matching QUALITY_PROMPT.md §6.

Uses identical data, seeds, and step budget for each run. Never fabricates results.
"""
import argparse
import copy
import time
from pathlib import Path

import torch

from src.config import load_config, read_json, resolve_scratch, setup_runtime, temporary_path, write_json
from src.data.coordinator import coordinate
from src.data.verify import verify_run
from src.data.worker import run_worker
from src.model.sample import generate_images
from src.model.dino import laplacian_variance
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import load_checkpoint
from src.train.evaluate import Evaluator
from src.train.train import train_loop
from src.model.dit import build_dit

EXPERIMENTS: dict[str, dict] = {
    "E0": {"desc": "Baseline with Section 1 bug fixes", "overrides": {}},
    "E1": {
        "desc": "Logit-normal flow + velocity direction loss + dual EMA (0.999 & 0.9999) + 10% dropout + fp32/fp16 autocast",
        "overrides": {"train": {"direction_loss_weight": 1.0, "dual_ema": True, "caption_dropout": 0.1}},
    },
    "E2": {
        "desc": "E1 + REPA (block-4 projector aligned with clean DINOv2, weight 0.5, off after 0.8)",
        "overrides": {
            "train": {"direction_loss_weight": 1.0, "dual_ema": True, "repa_weight": 0.5, "repa_off_after": 0.8},
            "model": {"repa": True},
            "dino": {"cache_features": True},
        },
    },
    "E3": {
        "desc": "E1 + Muon optimizer for 2D block weights (lr 1e-4, momentum 0.95) + AdamW for rest",
        "overrides": {"train": {"direction_loss_weight": 1.0, "dual_ema": True, "optimizer": "muon", "muon_lr": 1e-4, "muon_momentum": 0.95}},
    },
    "E4": {
        "desc": "E1 + SwiGLU + RMSNorm + 2D RoPE + QK-Norm",
        "overrides": {
            "train": {"direction_loss_weight": 1.0, "dual_ema": True},
            "model": {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True},
        },
    },
    "E5": {
        "desc": "E4 + 1-block text adapter + long skip connections",
        "overrides": {
            "train": {"direction_loss_weight": 1.0, "dual_ema": True},
            "model": {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "text_adapter_layers": 1, "long_skip": True},
        },
    },
    "E6": {
        "desc": "Full winner run (configure overrides explicitly once E1-E5 are measured on GPU)",
        "overrides": {
            "train": {"direction_loss_weight": 1.0, "dual_ema": True, "repa_weight": 0.5, "optimizer": "muon"},
            "model": {"repa": True, "swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "text_adapter_layers": 1, "long_skip": True},
            "dino": {"cache_features": True},
        },
    },
    "E7": {
        "desc": "No-retraining sampler sweep: Heun, limited-interval CFG [0.2, 0.8], autoguidance w=2.0",
        "overrides": {"sample": {"sampler": "heun", "guidance_interval": [0.2, 0.8], "autoguidance_weight": 2.0, "steps": 40}},
    },
}


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def run_experiment(name: str, base_cfg: dict, data_dir: Path, out_root: Path, steps: int | None = None) -> dict:
    spec = EXPERIMENTS[name]
    c = _deep_merge(base_cfg, spec["overrides"])
    c["train"]["cycles"] = None
    if steps is not None:
        c["train"]["total_steps"] = int(steps)
        c["train"]["eval_every"] = min(c["train"]["eval_every"], int(steps))
        c["train"]["checkpoint_every"] = min(c["train"]["checkpoint_every"], int(steps))
        c["train"]["score_every"] = min(c["train"]["score_every"], int(steps))
        c["train"]["kid_every"] = 0
    if name == "E7":
        # Reuse E0 checkpoint for no-retraining sampler sweep.
        e0_dir = out_root / "E0"
        manifest = read_json(data_dir / "manifest.json")
        dev = torch.device("cuda", 0) if torch.cuda.is_available() and not c.get("tiny") else torch.device("cpu")
        repa_flag = bool(base_cfg["model"].get("repa") or float(base_cfg["train"].get("repa_weight", 0)) > 0)
        net = build_dit(base_cfg["model"], repa=repa_flag).to(dev).eval()
        load_checkpoint(base_cfg, e0_dir, net, net, None, None, manifest["manifest_hash"])
        text_enc = TinyTextEncoder(c, dev) if c.get("tiny") else __import__("src.data.worker", fromlist=["RealTextEncoder"]).RealTextEncoder(c, dev)
        vae = TinyVAE(c, dev) if c.get("tiny") else __import__("src.data.worker", fromlist=["RealVAE"]).RealVAE(c, dev)
        ev = Evaluator(c, text_enc, vae, dev)
        ag_path = e0_dir / "checkpoints" / "autoguidance.pt"
        guide_net = None
        if ag_path.is_file() and c["sample"]["autoguidance_weight"] > 0:
            guide_net = build_dit(base_cfg["model"], repa=repa_flag).to(dev).eval()
            load_checkpoint(base_cfg, e0_dir, guide_net, guide_net, None, None, manifest["manifest_hash"], path=ag_path)
        t0 = time.monotonic()
        imgs = generate_images(
            c, net, text_enc, vae, list(c["score"]["prompts"]),
            seed=int(c["score"]["seed"]), steps=int(c["sample"]["steps"]),
            guidance=float(c["sample"]["guidance"]), sampler=c["sample"]["sampler"],
            guidance_interval=tuple(c["sample"]["guidance_interval"]),
            guide_net=guide_net, autoguidance_weight=float(c["sample"]["autoguidance_weight"]),
            device=dev,
        )
        sharp = sorted(laplacian_variance(i) for i in imgs)[len(imgs) // 2]
        clip = ev.siglip_score(list(c["score"]["prompts"]), imgs)
        return {"run": name, "desc": spec["desc"], "seconds": round(time.monotonic() - t0, 3), "sharpness": round(sharp, 2), "siglip": clip}

    run_dir = out_root / name
    exp_data = data_dir
    base_manifest = read_json(data_dir / "manifest.json", {})
    if spec["overrides"].get("dino", {}).get("cache_features") and not base_manifest.get("has_dino"):
        shared_dino = out_root / "data_dino"
        if not (shared_dino / "manifest.json").is_file():
            subset_id = base_manifest.get("subset_id")
            subset = read_json(data_dir / "confirmed.json") or ({"id": subset_id} if subset_id else None)
            coordinate(c, list(base_manifest["datasets"]), shared_dino, subset=subset)
            run_worker(c, shared_dino)
            verify_run(c, shared_dino)
        exp_data = shared_dino
    t0 = time.monotonic()
    res = train_loop(c, exp_data, run_dir)
    elapsed = round(time.monotonic() - t0, 3)
    stats = read_json(run_dir / "stats.json", {})
    results = read_json(run_dir / "eval" / "results.json", {})
    return {
        "run": name,
        "desc": spec["desc"],
        "status": res["status"],
        "step": res["step"],
        "seconds": elapsed,
        "loss": stats.get("loss"),
        "val_loss": stats.get("val"),
        "kid": results.get("kid"),
        "prompt_top1_pct": results.get("prompt_top1_pct"),
        "sharpness_pct": results.get("sharpness_pct"),
        "best_ema": stats.get("best_ema"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="QUALITY_PROMPT.md §6 experiment runner")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--runs", nargs="+", default=["E0"], choices=list(EXPERIMENTS))
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--tiny", action="store_true")
    args = p.parse_args()
    base = load_config(args.config, tiny=args.tiny)
    setup_runtime(base)
    out_root = temporary_path(args.out_dir, resolve_scratch(base) / "experiments")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.runs:
        row = run_experiment(name, base, args.data_dir, out_root, steps=args.steps)
        rows.append(row)
        print(row, flush=True)
    write_json(out_root / "summary.json", rows)


if __name__ == "__main__":
    main()
