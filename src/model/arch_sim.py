"""Zero-allocation analytical & meta-device simulator for NN1-NN4 up to the 5.0 GB network cap.

Runs in milliseconds on CPU using PyTorch `meta` tensors (no RAM/VRAM allocation) to compute:
  - Exact parameter counts & FP16 / FP32 checkpoint sizes vs 5.0 GB limit
  - Forward-pass GFLOPs at 360p (640x360), 480p (854x480), and 720p (1280x720)
  - Estimated Tesla T4 (14.56 GiB) training VRAM under GPU AdamW, Grad-Ckpt, and CPUAdamW offload
  - Recommended Kaggle T4x2 run strategy per architecture & scale tier

Can be executed directly as `python -m src.model.arch_sim` (optionally `--smoke` for tiny CPU dry-run).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import torch

from src.model.architectures import (
    ARCH_META,
    ARCH_ORDER,
    FIVE_GB_BYTES,
    SCALE_ORDER,
    TARGET_360P_LATENT,
    TARGET_480P_LATENT,
    TARGET_720P_LATENT,
    arch_spec,
    build_architecture,
    model_size_report,
)

T4_VRAM_GIB = 14.56


def _padded_tokens(lat_hw: tuple[int, int], patch: int) -> int:
    gh = math.ceil(lat_hw[0] / patch)
    gw = math.ceil(lat_hw[1] / patch)
    return gh * gw


def _block_flops(arch_id: str, width: int, heads: int, n_img: int, n_txt: int, mlp_ratio: float, mem_slots: int = 0) -> float:
    """Forward MACs*2 FLOPs for one transformer block (linear + attention + DWConv)."""
    w = float(width)
    n = float(n_img)
    nt = float(n_txt) + float(mem_slots if arch_id == "nn4_umem" else 0)
    # Cross-attention projections & softmax score matrix (always quadratic in n_img x n_txt)
    cross_flops = 2.0 * (n * w * w + 2.0 * nt * w * w + n * w * w) + 4.0 * n * nt * w
    if arch_id == "nn3_sana":
        # ReLU linear attention: QKV + Out + O(N * H * D^2) = O(N * W * d_head) contraction.
        d_head = max(16.0, w / max(1.0, float(heads)))
        self_flops = 2.0 * (4.0 * n * w * w) + 4.0 * n * w * d_head
    else:
        self_flops = 2.0 * (4.0 * n * w * w) + 4.0 * n * n * w
    hidden = max(64.0, ((int(w * mlp_ratio) + 63) // 64) * 64.0)
    ffn_flops = 2.0 * (n * w * 2.0 * hidden + n * hidden * w)
    if arch_id in ("nn3_sana", "nn4_umem"):
        # 3x3 depthwise conv over hidden channels.
        ffn_flops += 2.0 * n * hidden * 9.0
    return self_flops + cross_flops + ffn_flops


def estimate_gflops(arch_id: str, spec: dict[str, Any], lat_hw: tuple[int, int], *, n_txt: int = 128) -> float:
    p = int(spec["patch"])
    w = int(spec["width"])
    heads = int(spec.get("heads", 6))
    n_tok = _padded_tokens(lat_hw, p)
    n_img = n_tok + int(spec.get("registers", 0))
    if arch_id == "nn2_ddt":
        depth = int(spec["enc_depth"]) + int(spec["dec_depth"])
        mlp_ratio = 8.0 / 3.0
    else:
        depth = int(spec["depth"])
        mlp_ratio = float(spec.get("mlp_ratio", 8.0 / 3.0))
    total = depth * _block_flops(arch_id, w, heads, n_img, n_txt, mlp_ratio, int(spec.get("mem_slots", 0)))
    # Patch conv + output linear (NN2 has separate enc/dec patch stems + cond_proj)
    total += 2.0 * (4.0 * p * p * w * n_tok * 2.0)
    if arch_id == "nn2_ddt":
        total += 2.0 * (4.0 * p * p * w * n_tok + n_tok * w * w)
    elif arch_id == "nn4_umem":
        half = depth // 2
        conv_ch = float(spec.get("conv_ch", 64))
        hw = float(lat_hw[0] * lat_hw[1])
        # U-skip projections + residual conv_stem / conv_head (each 2x 3x3 convs)
        total += float(half) * 2.0 * n_img * (2.0 * w) * w
        total += 2.0 * 2.0 * hw * 9.0 * (4.0 * conv_ch + conv_ch * 4.0)
    return round(total / 1e9, 2)


def estimate_t4_vram(arch_id: str, params: int, spec: dict[str, Any], *, lat_hw: tuple[int, int] = TARGET_360P_LATENT, batch: int = 1) -> dict[str, Any]:
    """Conservative VRAM estimate on a single 14.56 GiB Tesla T4 (FP16 autocast, FP32 master weights)."""
    w = int(spec["width"])
    depth = (int(spec["enc_depth"]) + int(spec["dec_depth"])) if arch_id == "nn2_ddt" else int(spec["depth"])
    n_tok = _padded_tokens(lat_hw, int(spec["patch"])) + int(spec.get("registers", 0))
    # Fixed parameter storage: FP32 master(4B) + grads(4B) + AdamW m,v(8B) + EMA(4B)
    w_grad_gb = (params * 8.0) / 2**30
    opt_gpu_gb = (params * 8.0) / 2**30
    ema_gpu_gb = (params * 4.0) / 2**30
    # Rough FP16 activation footprint per layer + architecture extras + CUDA/VAE overhead (~1.4 GiB)
    bytes_per_tok = 22.0 * w  # SwiGLU/MixFFN/LN/Attn intermediates in FP16
    if arch_id == "nn3_sana":
        # FP32 ReLU linear attention keeps qf/kf/vf tensors alive in FP32.
        bytes_per_tok += 12.0 * w
    elif arch_id == "nn4_umem":
        # U-skip clones + value residual cache.
        bytes_per_tok += 4.0 * w
    act_no_ckpt = (batch * depth * n_tok * bytes_per_tok) / 2**30
    act_ckpt = (batch * (depth * 0.16 + 2.0) * n_tok * bytes_per_tok) / 2**30
    overhead_gb = 1.4

    gpu_adamw_gb = round(w_grad_gb + opt_gpu_gb + ema_gpu_gb + act_no_ckpt + overhead_gb, 2)
    grad_ckpt_gb = round(w_grad_gb + opt_gpu_gb + ema_gpu_gb + act_ckpt + overhead_gb, 2)
    # Lean: CPUAdamW offload + CPU EMA + grad checkpointing (only weights + grads + ckpt activations on GPU)
    cpu_offload_gb = round(w_grad_gb + act_ckpt + overhead_gb, 2)

    if gpu_adamw_gb <= T4_VRAM_GIB - 1.0:
        fit = "FITS_GPU_ADAMW"
        rec = "GPU AdamW, grad_ckpt=False"
    elif grad_ckpt_gb <= T4_VRAM_GIB - 1.0:
        fit = "FITS_GRAD_CKPT"
        rec = "GPU AdamW + grad_ckpt=True"
    elif cpu_offload_gb <= T4_VRAM_GIB - 1.0:
        fit = "NEEDS_CPU_OFFLOAD"
        rec = "CPUAdamW + CPU EMA + grad_ckpt=True"
    else:
        fit = "EXCEEDS_1_T4"
        rec = "Needs sharding / FP16 weights only / smaller width"

    return {
        "batch_est": batch,
        "vram_gpu_adamw_gib": gpu_adamw_gb,
        "vram_grad_ckpt_gib": grad_ckpt_gb,
        "vram_cpu_offload_gib": cpu_offload_gb,
        "t4_fit": fit,
        "recommended_mode": rec,
    }


def simulate_blueprints(scales: tuple[str, ...] = SCALE_ORDER, archs: tuple[str, ...] = ARCH_ORDER) -> list[dict[str, Any]]:
    """Build exact PyTorch meta-device graphs for every (scale, arch) and compute 5 GB + T4 fit."""
    rows: list[dict[str, Any]] = []
    for scale in scales:
        for arch_id in archs:
            spec = arch_spec(arch_id, scale, text_dim=512, latent=TARGET_360P_LATENT[0])
            with torch.device("meta"):
                net = build_architecture(arch_id, scale, text_dim=512, latent=TARGET_360P_LATENT[0])
                sz = model_size_report(net)
            del net
            g360 = estimate_gflops(arch_id, spec, TARGET_360P_LATENT)
            g480 = estimate_gflops(arch_id, spec, TARGET_480P_LATENT)
            g720 = estimate_gflops(arch_id, spec, TARGET_720P_LATENT)
            vram = estimate_t4_vram(arch_id, sz["params"], spec, lat_hw=TARGET_360P_LATENT, batch=1)
            meta = ARCH_META[arch_id]
            rows.append({
                "arch_id": arch_id,
                "code": meta["code"],
                "label": meta["label"],
                "scale": scale,
                "spec": spec,
                **sz,
                "gflops_360p": g360,
                "gflops_480p": g480,
                "gflops_720p": g720,
                "scaling_720_vs_360": round(g720 / max(0.01, g360), 2),
                **vram,
                "five_gb_cap_gb": round(FIVE_GB_BYTES / 1e9, 1),
            })
    return rows


def run_tiny_cpu_smoke() -> list[dict[str, Any]]:
    """Lightweight CPU dry-run (tiny shapes) verifying forward, backward, SC-HFR & AM2-PC."""
    from src.model.flow import flow_losses
    from src.model.sample import sample_latents

    results = []
    overrides = {
        "nn1_dit": dict(width=64, depth=4, heads=4, patch=2, registers=2),
        "nn2_ddt": dict(width=64, enc_depth=3, dec_depth=2, heads=4, patch=2, registers=2),
        "nn3_sana": dict(width=64, depth=4, heads=4, patch=2, registers=2, mlp_ratio=2.0),
        "nn4_umem": dict(width=64, depth=4, heads=4, patch=2, registers=2, mem_slots=8, conv_ch=16, mlp_ratio=2.0),
    }
    # Use odd height 15x24 -> exercises exact odd-height padding/cropping just like 360p (45x80)!
    b, h, w = 2, 15, 24
    g = torch.Generator().manual_seed(42)
    z = torch.randn((b, 4, h, w), generator=g)
    hidden = torch.randn((b, 16, 32), generator=g)
    mask = torch.ones((b, 16), dtype=torch.bool)
    h_empty = torch.zeros((b, 16, 32))
    m_empty = torch.ones((b, 16), dtype=torch.bool)
    noise = torch.randn((b, 4, h, w), generator=g)
    for arch_id in ARCH_ORDER:
        t0 = time.perf_counter()
        net = build_architecture(arch_id, "screen", text_dim=32, latent=h, overrides=overrides[arch_id]).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        losses = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            loss, _ = flow_losses(net, z, hidden, mask, loss_type="sc_hfr_latent", rng=g, self_correct=(step == 1))
            assert torch.isfinite(loss), f"{arch_id} produced non-finite loss"
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
            assert math.isfinite(gn), f"{arch_id} produced non-finite grad norm"
            opt.step()
            losses.append(round(float(loss.detach()), 4))
        net.eval()
        with torch.no_grad():
            sample = sample_latents(net, noise, h_empty, m_empty, hidden, mask, sampler="am2_pc", guidance=1.0, rescale_cfg=0.0, steps=4)
        assert sample.shape == z.shape, f"{arch_id} bad output shape {sample.shape} vs {z.shape}"
        assert torch.isfinite(sample).all(), f"{arch_id} non-finite sample"
        results.append({
            "arch_id": arch_id,
            "code": ARCH_META[arch_id]["code"],
            "label": ARCH_META[arch_id]["label"],
            "tiny_params": sum(p.numel() for p in net.parameters()),
            "odd_latent_in_out": f"{h}x{w} -> {tuple(sample.shape[-2:])}",
            "losses": losses,
            "cpu_smoke_s": round(time.perf_counter() - t0, 3),
            "status": "PASS",
        })
    return results


def format_blueprint_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "## 360p Neural Network Blueprint Simulation (Meta-Device Exact Params · <= 5.0 GB Cap)",
        "",
        "Analytical estimates for Tesla T4 (`14.56 GiB`) at `640×360` (`45×80` latent, padded `46×80`, `920` tokens, `L_txt=128`).",
        "*(These are exact parameter counts + analytical FLOPs/VRAM estimates — **not** measured Kaggle GPU speeds.)*",
        "",
        "| Scale | ID | Architecture | Params (M) | FP16 GB | FP32 GB | ≤5 GB (FP32) | 360p GF | 480p GF | 720p GF | 720/360× | T4 GPU AdamW | T4 GradCkpt | T4 CPU-Offload | Fit on 1× T4 |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ok5 = "YES" if r["passes_5gb_fp32"] else ("FP16 only" if r["passes_5gb_fp16"] else "NO")
        lines.append(
            f"| `{r['scale']}` | **{r['code']}** | `{r['label']}` | {r['params_m']:.2f} | "
            f"{r['fp16_gb']:.3f} | {r['fp32_gb']:.3f} | {ok5} | {r['gflops_360p']:.1f} | "
            f"{r['gflops_480p']:.1f} | {r['gflops_720p']:.1f} | {r['scaling_720_vs_360']:.2f}× | "
            f"{r['vram_gpu_adamw_gib']:.2f} GiB | {r['vram_grad_ckpt_gib']:.2f} GiB | "
            f"{r['vram_cpu_offload_gib']:.2f} GiB | `{r['t4_fit']}` |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate NN1-NN4 360p blueprints up to 5.0 GB.")
    parser.add_argument("--smoke", action="store_true", help="Also run tiny CPU forward/backward/sample smoke.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown.")
    args = parser.parse_args()
    rows = simulate_blueprints()
    out: dict[str, Any] = {"blueprints": rows}
    if args.smoke:
        out["tiny_cpu_smoke"] = run_tiny_cpu_smoke()
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(format_blueprint_markdown(rows))
        if "tiny_cpu_smoke" in out:
            print("## Tiny CPU Smoke Verification (Shape + SC-HFR + AM2-PC)\n")
            for s in out["tiny_cpu_smoke"]:
                print(f"- **{s['code']} `{s['label']}`**: {s['status']} | {s['odd_latent_in_out']} | losses={s['losses']} | {s['cpu_smoke_s']}s")


if __name__ == "__main__":
    main()
