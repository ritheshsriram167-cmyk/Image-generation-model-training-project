# Experiments Log (`QUALITY_PROMPT.md` §6)

All experiments use identical data, seeds, and step counts, changing one group at a time. **No real GPU metrics are fabricated here**: runs requiring Kaggle `GPU T4 x2` + real Florence-2 / T5-small / SD-VAE / DINOv2 / SigLIP / Inception helpers remain **not yet verified**.

## Section 1 Root-Cause Diagnosis (Code-Level vs Live GPU)

| Test | Offline / Code Finding | Live GPU Status |
|---|---|---|
| VAE encode/decode (16 imgs) | `RealVAE.encode()` maps `[0,255] -> [-1,1]`; `decode()` runs in FP32 and divides by `scaling_factor`. Diagnostic grid added via `python run.py --diagnose`. | **Not yet verified** (needs real SD-VAE + dataset) |
| Training image sharpness | Previously unmeasured/unfiltered; added `laplacian_variance()` in `worker.py`, `data.min_sharpness` filter, `sharpness` summary in `manifest.json`, and 50-image sorted grid in `diagnose.py`. | **Not yet verified** (needs real dataset) |
| Images / steps / cycles trained | Previously no `cycles` / `max` / `patience` tracking; added `cycles`, `eval_every_cycles`, `patience`, `Add more cycles`, and checkpoint reporting. | **Not yet verified** |
| Raw vs EMA weights | EMA warmup `min(max_decay, (1+step)/(10+step))` already present; added dual-EMA (`0.999` & `0.9999`) tracking and raw-vs-EMA comparison grid. | **Not yet verified** |
| Precision | Model, EMA, and optimizer remain FP32; FP16 autocast forward only. Verified in `diagnose.py` dtype audit. | **Not yet verified** on T4 |
| Sampler vs training | Time direction `t=1 -> 0`, target `noise - z`, and `scaling_factor` match training. Default `sample.steps` raised from `30` to `40`; added Heun, limited-interval CFG `[0.2, 0.8]`, autoguidance, and best-of-4. | **Not yet verified** (10/40/100 grid on real weights) |
| Prompt sensitivity / CFG sweep | Empty caption embedding has length 1 (`mask=[True]`) matching dropout; added 2-prompt × CFG `[1,2,4,6,8]` sweep grid in `diagnose.py`. | **Not yet verified** on real weights |
| Overfit 100 images | Added no-EMA, no-dropout overfit check in `diagnose.py` (passes tiny CPU check). | **Not yet verified** on 100 real images |
| Test page display | **Confirmed UI bug fixed:** `web/index.html` previously rendered `#out` inside a stretched 1024×1024 CSS `width:100%` canvas making 256 px outputs look soft. Fixed to native pixel size by default with explicit `"Fit to panel (upscaled)"` toggle & dimension label. | **Verified offline** |

## Ablation Table (E0–E7)

| Run | Change | Status | Val loss | KID | Prompt Acc Top-1 / Top-5 | Sharpness % | Time s | Decision |
|---|---|---|---|---|---|---|---|---|
| E0 | Section 1 fixes baseline | **Not yet verified on GPU** | – | – | – | – | – | Baseline |
| E1 | Items 4–8 (logit-normal, direction loss `1.0`, dual EMA `0.999`/`0.9999`, 10% dropout, fp32/fp16) | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E2 | E1 + REPA (block 4 → DINOv2, weight `0.5`, off after `0.8`) | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E3 | E1 + Muon (`lr=1e-4`, `momentum=0.95`) for 2D block weights + AdamW | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E4 | E1 + SwiGLU + RMSNorm + 2D RoPE + QK-Norm | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E5 | E4 + 1-block text adapter + long skip connections | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E6 | Full run with winners | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E7 | No-retraining sweep: Heun, CFG interval `[0.2, 0.8]`, autoguidance `w=2.0` | **Not yet verified on GPU** | – | – | – | – | – | Pending |

> Note: `dual_stream` (item 16), perceptual loss (`train.perceptual_weight`, item 22), and 512 px fine-tuning (item 23) are implemented as optional flags/configs but deliberately kept off in E0–E6 per `QUALITY_PROMPT.md` §2E ("Experiments, last"). Token masking/routing and high-channel VAEs are intentionally excluded.

## Kaggle Commands to Run Diagnosis & Experiments

```bash
# 1. Run all 9 §1 diagnostic tests and save PNG grids
python run.py --diagnose --data-dir <prepared_data_dir> --train-dir <train_dir>

# 2. Run controlled short ablations (same data, seeds, steps)
python experiments.py --data-dir <prepared_data_dir> --runs E0 E1 E2 E3 E4 E5 E7 --steps 2000

# 3. Full run with cycles / max patience via CLI or web UI
python run.py --headless --cycles max --dataset <path_or_id>
```

## What Could Not Be Tested Locally
- Real SD-VAE round-trip reconstruction PSNR/sharpness on user images
- Real 10,000-image sharpness audit & filtering threshold calibration
- Real DINOv2 REPA alignment & copy-check nearest-neighbor similarity
- Real SigLIP top-1/top-5 prompt accuracy vs real-image ceiling
- Real Inception KID & multi-hour `cycles: 1000` / `cycles: max` convergence on Kaggle `GPU T4 x2`
- Real Muon vs AdamW throughput/quality on CUDA, and SwiGLU/RMSNorm/2D-RoPE/QK-Norm/text-adapter/long-skip ablations
- Real Heun vs Euler, limited-interval CFG, autoguidance, and best-of-4 visual comparisons
