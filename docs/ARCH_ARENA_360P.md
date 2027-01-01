# 360p Neural Network Architecture Arena (`≤ 5.0 GB` Cap)

This module adds a from-scratch **4-architecture head-to-head Arena** at **640 × 360** (`45 × 80` SD-VAE latent, padded to `46 × 80` = `920` tokens) right inside **Test → 360p Neural Network Arena (≤ 5 GB)** on Kaggle.

No heavy training is executed locally on your PC — local tooling only runs exact `meta`-device parameter/FLOPs/VRAM simulation and a tiny CPU shape/gradient smoke check.

## The 4 Neural Networks (Built From Scratch)

| ID | Name | Source / Approach | Core Mechanism |
|---|---|---|---|
| **NN1** | `Standard T4-DiT` | Repo baseline (`DiT`) | Uniform cross-attention blocks, `AdaLN-Single`, `SwiGLU`, `RMSNorm`, `2D RoPE`, `QK-Norm`, fused QKV, `4` registers. |
| **NN2** | `DDT-Asym` | Decoupled Diffusion Transformer (Wang et al., arXiv 2025) | Deep semantic condition encoder + lightweight velocity decoder fed **fresh noisy latent tokens** + time-gated semantic residual fusion (separates prompt identity from sharp detail). |
| **NN3** | `Sana-LinearConv` | Sana Linear DiT + Mix-FFN (NVIDIA / MIT, ICLR 2025 Oral) | **O(N) FP32-safe ReLU linear self-attention** + **`3×3` DWConv Mix-FFN** (NoPE) + text cross-attention. Linear scaling cuts `360p → 720p` FLOPs growth from `~5–6.6×` down to **`3.84×`**. |
| **NN4** | `U-MemDiT` | Researched Hybrid for sharp 360p recall & anti-ghosting | 2-stage residual latent **Conv-Stem & Conv-Head** + **U-Net gated long skips** + **ResFormer Value Residual (`V-Res`)** + **learnable visual memory slots** + `Mix-FFN` + `2D RoPE` + `QK-Norm`. |

## Verified Meta-Device Simulation (`≤ 5.0 GB` FP32 Cap)

*(Exact parameter counts from PyTorch `meta` tensors + analytical GFLOPs / Tesla T4 `14.56 GiB` VRAM estimates — **not** measured Kaggle GPU speeds.)*

| Scale | Params (NN1–NN4) | FP16 GB | FP32 GB | ≤ 5.0 GB (FP32) | 360p → 720p FLOPs (`NN3` vs `NN1`) | Recommended 1× T4 Mode |
|---|---:|---:|---:|---|---|---|
| `screen` | `29.0M – 31.3M` | `0.058 – 0.063` | `0.116 – 0.125` | YES | `3.85×` vs `6.61×` | `FITS_GPU_ADAMW` (~2.0 GiB) |
| `medium` | `133.6M – 143.4M` | `0.267 – 0.287` | `0.534 – 0.574` | YES | `3.84×` vs `5.45×` | `FITS_GPU_ADAMW` (~4.1–4.3 GiB) |
| `large` | `334.9M – 356.7M` | `0.670 – 0.713` | `1.339 – 1.427` | YES | `3.84×` vs `5.10×` | `FITS_GPU_ADAMW` (~8.0–8.4 GiB) |
| `max_5gb` | `1.045B – 1.112B` | `2.091 – 2.223` | `4.182 – 4.447` | YES | `3.84×` vs `4.72×` | `NEEDS_CPU_OFFLOAD` (~9.4–9.9 GiB) |

Reproduce anytime locally:
```bash
python -m src.model.arch_sim --smoke
```

## How to Run on Kaggle (Max-Accuracy 4 → 5 → 6 → 10 Test)

1. Push the updated code to your GitHub repo and restart the Kaggle lab launcher.
2. In **Datasets**, scan a dataset with at least **10** sharp photos (`≥ 640×360`).
3. Open **Test → 360p Neural Network Arena (≤ 5 GB)**.
4. Default settings (pre-configured for max quality up to 10 images):
   - **Scale tier:** `screen (~30M · fast Kaggle)` *(pick `medium ~140M` if you want to test larger capacity)*
   - **Budget/stage:** `No limit (stop at 5 stale checks)` *(keeps climbing until 5 consecutive checks show no improvement at 2 decimal places — with a hard **10,000-cycle automatic force-stop** per stage so it never runs forever, then automatically advances to the next stage)*
   - **Photo progression:** `4 → 5 → 6 → 10 photos (max test)` *(exact order: 4, then 5, then 6, then 10)*
   - **Continue weights across stages (4→5→6→10):** checked *(warm-starts each larger set from the previous best EMA)*
   - **Keep climbing past 90% until 5 stale checks:** checked *(logs `90%` milestone without stopping early)*
   - **AM2-PC steps:** `8 steps (rec)` *(also sweeps `4 / 8 / 16` steps + alternate seed `seed + 1702`)*
   - **Check every:** `100 cyc (rec)` *(5 checks = 500 cycles without improvement; pick `1 cyc` only if you want literal 5-cycle stopping — very slow at 10 photos)*
5. Download **Full Bundle (`.zip`)** when done and upload it here.

*VRAM safety:* `ArenaStage` automatically micro-batches training (`micro_bs`) and chunks `AM2-PC`/SD-VAE evaluation (`sample_chunk`) so 10-photo `360p` stages stay OOM-free on a single `14.56 GiB` Tesla T4 while keeping 1 cycle mathematically equal to all 10 images.

## What Comes Back in `bundle.zip`

- `summary.md` — Winner leaderboard (50% 10-photo min CQI + 25% alt-seed + 25% 4-photo CQI), stage table, VAE ceiling & 5.0 GB blueprint
- `arena_progress.png` — Pixel CQI vs training time curves for all 4 architectures across `4`, `5`, `6`, and `10` photos
- `arena_scaling_5gb.png` — FP32 size vs 5.0 GB cap + `360p → 480p → 720p` GFLOPs scaling chart
- `arena_paired_4x360.png`, `arena_paired_5x360.png`, `arena_paired_6x360.png`, `arena_paired_10x360.png` — Side-by-side contact sheets (`Target | NN1 | NN2 | NN3 | NN4`)
- `arena_trace.jsonl` & `report.json` — Complete per-check history, 4/8/16 step sweeps, VRAM & GPU utilization
