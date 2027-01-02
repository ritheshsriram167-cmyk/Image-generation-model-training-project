"""Controlled E0-E7 ablation runner matching QUALITY_PROMPT.md §6.

Uses identical data, seeds, and step budget for each run. Never fabricates results.
"""
import argparse
import copy
import time
from pathlib import Path

import torch

from src.config import load_config, read_json, resolve_scratch, setup_runtime, temporary_path, write_json, validate_config, with_image_size
from src.data.coordinator import coordinate
from src.data.verify import verify_run
from src.data.worker import RealTextEncoder, RealVAE, run_worker
from src.model.dino import laplacian_variance
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import load_checkpoint
from src.train.evaluate import Evaluator
from src.train.train import train_loop
from src.model.dit import build_dit

EXPERIMENTS: dict[str, dict] = {
    "E0": {
        "desc": "Isolated baseline (Fixed SC-HFR, hold_cosine, AdamW, classic DiT without T4-DiT-v2 research defaults)",
        "overrides": {
            "train": {
                "loss_type": "sc_hfr_latent",
                "lr_schedule": "hold_cosine",
                "optimizer": "adamw",
                "direction_loss_weight": 0.0,
                "repa_weight": 0.0,
                "caption_delta_weight": 0.0,
                "dual_ema": False,
                "min_snr_gamma": 0.0,
                "time_shift": 0.0,
            },
            "model": {
                "architecture": "t4_dit_v2",
                "landscape_360": False,
                "swiglu": False,
                "rmsnorm": False,
                "rope_2d": False,
                "qk_norm": False,
                "adaln_single": False,
                "fused_qkv": False,
                "registers": 0,
                "pad_text_mult": 0,
                "text_adapter_layers": 0,
                "long_skip": False,
                "dual_stream": False,
                "repa": False,
            },
        },
    },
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
        "desc": "Combined candidate with REPA, Muon, text adapter and long skips",
        "overrides": {
            "train": {"direction_loss_weight": 1.0, "dual_ema": True, "repa_weight": 0.5, "optimizer": "muon"},
            "model": {"repa": True, "swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "text_adapter_layers": 1, "long_skip": True},
            "dino": {"cache_features": True},
        },
    },
    "E7": {
        "desc": "E0 Heun comparison using limited-interval CFG and early-checkpoint autoguidance separately",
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


def _ordered_inputs(root, manifest):
    # HF staging paths change between preparations, while the actual image bytes should match.
    sources = {}
    for path in (root / "shards").glob("*.meta.json"):
        for row in read_json(path, []):
            if row.get("kept"):
                sources[row["id"]] = (row["sha256"], row["caption"], row.get("medium"))
    return tuple([sources[r["id"]] for r in manifest[split]] for split in ("train_items", "val_items"))


def run_experiment(name: str, base_cfg: dict, data_dir: Path, out_root: Path, steps: int | None = None) -> dict:
    spec = EXPERIMENTS[name]
    base_manifest = read_json(data_dir / "manifest.json", {})
    if not base_manifest.get("manifest_hash"):
        raise ValueError("Experiments require a verified preparation manifest")
    manifest_size = base_manifest.get("image_size", base_cfg["data"]["image_size"])
    manifest_width = base_manifest.get("image_width")
    if manifest_width is not None and int(manifest_width) != int(manifest_size):
        raise ValueError(
            f"The E0-E7 ablation suite uses square t4_dit_v2, but data_dir is {manifest_width}x{manifest_size}. "
            "Pass a square prepared data_dir matching data.image_size."
        )
    base_cfg = with_image_size(base_cfg, manifest_size)
    base_cfg = _deep_merge(base_cfg, EXPERIMENTS["E0"]["overrides"])
    if name in ("E2", "E3", "E4", "E5", "E6"):
        base_cfg = _deep_merge(base_cfg, EXPERIMENTS["E1"]["overrides"])
    c = _deep_merge(base_cfg, spec["overrides"])
    if name != "E7" and c["train"].get("optimizer") == "muon" and not hasattr(torch.optim, "Muon"):
        return {"run": name, "status": "skipped", "desc": "This PyTorch build lacks the requested Muon optimizer"}
    c["train"]["cycles"] = None
    if steps is not None:
        c["train"]["total_steps"] = int(steps)
        c["train"]["eval_every"] = min(c["train"]["eval_every"], int(steps))
        c["train"]["checkpoint_every"] = min(c["train"]["checkpoint_every"], int(steps))
        c["train"]["score_every"] = min(c["train"]["score_every"], int(steps))
        c["train"]["kid_every"] = 0
    validate_config(c)
    if name == "E7":
        # Reuse E0 checkpoint for no-retraining sampler sweep.
        e0_dir = out_root / "E0"
        manifest = verify_run(base_cfg, data_dir)
        dev = torch.device("cuda", 0) if torch.cuda.is_available() and not c.get("tiny") else torch.device("cpu")
        repa_flag = bool(base_cfg["model"].get("repa") or float(base_cfg["train"].get("repa_weight", 0)) > 0)
        net = build_dit(base_cfg["model"], repa=repa_flag).to(dev).eval()
        loaded = load_checkpoint(base_cfg, e0_dir, net, net, None, None, manifest["manifest_hash"])
        if loaded["path"] is None or loaded["step"] < 1:
            raise ValueError("E7 requires trained E0 weights")
        if steps is not None and loaded["step"] != steps:
            raise ValueError("The E0 checkpoint step differs from the requested comparison budget")
        ag_path = e0_dir / "checkpoints" / "autoguidance.pt"
        if not ag_path.is_file():
            raise ValueError("E7 requires E0's early autoguidance checkpoint")
        guide_net = build_dit(base_cfg["model"], repa=repa_flag).to(dev).eval()
        early = load_checkpoint(base_cfg, e0_dir, guide_net, guide_net, None, None, manifest["manifest_hash"], path=ag_path)
        if not 0 < early["step"] < loaded["step"]:
            raise ValueError("The guide must have fewer successful updates than the main model")
        cpu = torch.device("cpu")
        text_enc = (TinyTextEncoder if c.get("tiny") else RealTextEncoder)(c, cpu)
        vae = (TinyVAE if c.get("tiny") else RealVAE)(c, cpu)
        ev = Evaluator(c, text_enc, vae, dev, scaling_factor=float(manifest["scaling_factor"]))
        prompts = list(c["score"]["prompts"])
        sample = c["sample"]
        variants = {}
        for label, guide in (("limited_cfg", None), ("autoguidance", guide_net)):
            t0 = time.monotonic()
            imgs = ev.samples(net, prompts, int(c["score"]["seed"]), int(sample["steps"]),
                              float(sample["guidance"]), sampler=sample["sampler"],
                              guidance_interval=tuple(sample["guidance_interval"]), guide_net=guide,
                              autoguidance_weight=float(sample["autoguidance_weight"]) if guide is not None else 0.0)
            elapsed = time.monotonic() - t0
            sharp = sorted(laplacian_variance(i) for i in imgs)[len(imgs) // 2]
            paired, top1 = ev.siglip_metrics(prompts, imgs)
            variants[label] = dict(seconds=round(elapsed, 3), sharpness=round(sharp, 2), siglip=paired,
                                   prompt_top1_pct=top1)
        return {"run": name, "desc": spec["desc"], "status": "finished", "step": loaded["step"],
                "guide_step": early["step"], "variants": variants, **variants["autoguidance"]}

    run_dir = out_root / name
    exp_data = data_dir
    if spec["overrides"].get("dino", {}).get("cache_features") and not base_manifest.get("has_dino"):
        shared_dino = out_root / ("data_dino_" + base_manifest["manifest_hash"][:16])
        if not (shared_dino / "manifest.json").is_file():
            subset_id = base_manifest.get("subset_id")
            subset = None
            if subset_id:
                for root in (data_dir, resolve_scratch(c), data_dir.parent.parent):
                    plan = read_json(root / "confirmed.json", {})
                    if plan.get("id") == subset_id and plan.get("sources"):
                        subset = plan
                        break
                if not subset:
                    raise ValueError("The exact confirmed subset is needed to rebuild DINO features")
            coordinate(c, list(base_manifest["datasets"]), shared_dino, subset=subset)
            run_worker(c, shared_dino, gpu_index=0 if torch.cuda.is_available() and not c.get("tiny") else None)
            verify_run(c, shared_dino)
        alternate = read_json(shared_dino / "manifest.json", {})
        if _ordered_inputs(shared_dino, alternate) != _ordered_inputs(data_dir, base_manifest):
            raise ValueError("DINO preparation changed the images, caption, order or validation split")
        exp_data = shared_dino
    t0 = time.monotonic()
    res = train_loop(c, exp_data, run_dir)
    elapsed = round(time.monotonic() - t0, 3)
    stats = read_json(run_dir / "stats.json", {})
    results = read_json(run_dir / "eval" / "results.json", {})
    if results.get("step") != res["step"] or res["status"] != "finished":
        results = {}
    return {
        "run": name,
        "desc": spec["desc"],
        "status": res["status"],
        "step": res["step"],
        "seconds": elapsed,
        "loss": stats.get("loss"),
        "val_loss": stats.get("val"),
        "kid": stats.get("kid") if stats.get("kid_step") == res["step"] else None,
        "effective_batch": stats.get("effective_batch"),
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
        write_json(out_root / "summary.json", rows)
        print(row, flush=True)


if __name__ == "__main__":
    main()
