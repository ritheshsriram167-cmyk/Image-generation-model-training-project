# Experiments Log (`QUALITY_PROMPT.md` §6)

E0–E6 use the selected dataset resolution and a common requested step budget. E7 reuses the E0 weights. Compare completed runs at matching steps and effective batch sizes. GPU results are unverified.

## Section 1 Root-Cause Diagnosis (Code-Level vs Live GPU)

| Test | Offline / Code Finding | Live GPU Status |
|---|---|---|
| VAE encode/decode (16 imgs) | `RealVAE.encode()` maps `[0,255] -> [-1,1]`; `decode()` runs in FP32 and divides by `scaling_factor`. Diagnostic grid added via `python run.py --diagnose`. | **Not yet verified** (needs real SD-VAE + dataset) |
| Training image sharpness | Previously unmeasured/unfiltered; added `laplacian_variance()` in `worker.py`, `data.min_sharpness` filter, `sharpness` summary in `manifest.json`, and 50-image sorted grid in `diagnose.py`. | **Not yet verified** (needs real dataset) |
| Images / steps / cycles trained | Previously no `cycles` / `max` / `patience` tracking; added `cycles`, `eval_every_cycles`, `patience`, `Add more cycles`, and checkpoint reporting. | **Not yet verified** |
| Raw vs EMA weights | EMA warmup `min(max_decay, (1+step)/(10+step))` already present; added dual-EMA (`0.999` & `0.9999`) tracking and raw-vs-EMA comparison grid. | **Not yet verified** |
| Precision | Model, EMA, and optimizer remain FP32; FP16 autocast forward only. Verified in `diagnose.py` dtype audit. | **Not yet verified** on T4 |
| Sampler vs training | Default AB2 uses 16 steps from noise to data. Diagnostics check the VAE scale, flow convention and recorded time shift. | **Not yet verified** (10/40/100 grid on real weights) |
| Prompt sensitivity / CFG sweep | The two prompts share the same starting noise at each guidance level. This isolates the effect of changing the prompt. | **Not yet verified** on real weights |
| Overfit 100 images | Compare velocity MSE on the same inputs and fixed noise before and after optimization. | **Not yet verified** on 100 real images |
| Test page display | **Confirmed UI bug fixed:** `web/index.html` previously rendered `#out` inside a stretched 1024×1024 CSS `width:100%` canvas making 256 px outputs look soft. Fixed to native pixel size by default with explicit `"Fit to panel (upscaled)"` toggle & dimension label. | **Verified offline** |

## Ablation Table (E0–E7)

| Run | Change | Status | Val loss | KID | Prompt Acc Top-1 / Top-5 | Sharpness % | Time s | Decision |
|---|---|---|---|---|---|---|---|---|
| E0 | Section 1 fixes baseline | **Not yet verified on GPU** | – | – | – | – | – | Baseline |
| E1 | Items 4–8 (logit-normal, direction loss `1.0`, dual EMA `0.999`/`0.9999`, 10% dropout, fp32/fp16) | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E2 | E1 + REPA (block 4 → DINOv2, weight `0.5`, off after `0.8`) | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E3 | E1 + Muon (`lr=1e-4`, `momentum=0.95`) for 2D block weights + AdamW | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E4 | E1 + SwiGLU + RMSNorm + 2D RoPE + QK-Norm | Skipped if identical to E1 | – | – | – | – | – | Pending |
| E5 | E4 + 1-block text adapter + long skip connections | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E6 | Combined candidate with REPA, Muon, text adapter and long skips | **Not yet verified on GPU** | – | – | – | – | – | Pending |
| E7 | Two 40-step Heun runs on E0 using guidance over `[0.2, 0.8]`. One uses CFG, the other uses an earlier E0 checkpoint at weight 2. | **Not yet verified on GPU** | – | – | – | – | – | Pending |

E3 and E6 are skipped when PyTorch lacks Muon. E7 requires a trained E0 checkpoint and an earlier guide from the same dataset. Its separate measurements appear under `variants` in `summary.json`. The reserved setting `train.perceptual_weight` must stay at zero.

## Research references

The [training research review](docs/RESEARCH_CHANGES.md) records the L3 scaling correction, L6 distributed update rule and WSD learning-rate floor. Keep results from different objective revisions separate.

- The optional time shift uses the mapping from [SD3, equation 23](https://arxiv.org/html/2403.03206v1). The default disables shifting.
- E2 uses the [REPA](https://arxiv.org/html/2410.06940v1) cosine objective with clean DINOv2 features. The 80% cutoff is a project setting.
- E7 uses the same architecture at two training ages. This corresponds to the training-time ablation in [Autoguidance, Table 1](https://arxiv.org/html/2406.02507v1). The main paper setting also reduces the guide's capacity.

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
