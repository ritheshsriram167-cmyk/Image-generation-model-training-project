# Image Training Lab v2 — Build Plan

Built as a clean sibling project in `image-training-lab-v2/` (preserving the previous `Image generation model training project/` repo untouched), following `MASTER_PROMPT (2).md` and the operator's choices:

1. **Workspace:** new sibling folder `image-training-lab-v2/`.
2. **Cross-session backup:** dual backend supporting **private Hugging Face repos** (`hf_data_repo`, `hf_model_repo`) and **private Kaggle Datasets** fallback (`KAGGLE_API_TOKEN` or `KAGGLE_USERNAME` + `KAGGLE_KEY`), plus `working` and `none`.
3. **Dataset selector:** full `MASTER_PROMPT (2).md` §10 API plus the seeded subset selector (`10%`, `20%`, `50%`, `10,000`, `All`, `Confirm selection`).

## Checked Platform & Model Facts (2026-12-27)

- **Kaggle T4 ×2:** 2× NVIDIA T4 (16 GB VRAM each, no bf16 or FlashAttention), 4 vCPUs, ~29 GB RAM, 12-hour max session (use `max_hours: 11` with `stop_margin_minutes: 30`), 20–60 min idle timeout, 20 GB `/kaggle/working` (persists with saved notebook version output, not across interactive restarts unless attached), ephemeral scratch disk (`/kaggle/temp`), ~30 h/week GPU quota (resets Saturday 00:00 UTC), phone verification required.
- **Models:**
  - `florence-community/Florence-2-base` (MIT, ~0.23B, native `Florence2ForConditionalGeneration` in `transformers==4.57.3`, `<DETAILED_CAPTION>` task)
  - `google-t5/t5-small` (Apache-2.0, ~60.5M, encoder output dim 512, run FP32 and save packed FP16)
  - `stabilityai/sd-vae-ft-mse` (MIT, KL-f8 autoencoder, read `scaling_factor` from config, save `mean` and `logvar` FP16)
  - `google/siglip-base-patch16-224` (Apache-2.0, pad text to 64 with `padding="max_length"`, relative prompt-match score)
  - KID via `torchmetrics` `KernelInceptionDistance` (with torchvision Inception-v3 fallback if `torch-fidelity` unavailable)
- **Pinned stack:** `transformers==4.57.3`, `diffusers==0.36.0`, `huggingface-hub==0.36.0`, `datasets==4.4.1`, `safetensors==0.6.2`, `accelerate==1.12.0`, `sentencepiece==0.2.1`, `tokenizers==0.22.1`, `Pillow==11.3.0`, `PyYAML==6.0.3`, `fastapi==0.121.3`, `pydantic==2.12.5`, `uvicorn==0.38.0`, `httpx==0.28.1`, `filelock==3.20.0`, `kaggle==2.2.6`, `torchmetrics==1.7.4`, `pytest==8.4.2`. Retain Kaggle's matched CUDA PyTorch + torchvision.

## Known Environment Constraints & Conflicts Flagged

- Local machine is **Windows, CPU-only (`torch 2.13.0+cpu`)**: CUDA benchmarks (`64/96/128/192`), NCCL 2×T4 training, `torch.compile`, GPU JPEG decode, and >90% GPU utilization targets are **not yet verified** locally; `tests/gpu_check.py` and `benchmark.py` are provided for Kaggle T4 ×2 verification.
- `git` is **not installed** in this Windows environment, so per-phase git commits could not be executed locally.
- Kaggle interactive sessions have 12-hour and weekly quota limits; continuous 24/7 operation is impossible without starting a new session and restoring from backup.
- `batch_per_gpu: 192` may exceed 15 GiB VRAM on T4 depending on allocator overhead; `auto` probes `[192, 128, 96, 64]` (or measures throughput across `[64, 96, 128, 192]` with ≥10% free VRAM) and falls back cleanly on OOM.

## Build Phases

| Phase | Scope | Exit Check |
|---|---|---|
| 0 | `PLAN.md`, `ARCHITECTURE.md`, `PERFORMANCE.md`, `configs/default.yaml`, `requirements.txt` | Contracts written |
| 1 | `src/config.py`, `src/tiny.py`, layout scaffolding | Tiny config loads on CPU |
| 2 | `src/data/{catalog,shards,coordinator,worker,verify}.py` | 200-image pipeline + kill/resume works |
| 3 | `src/model/{dit,flow,sample}.py` | Shape checks, determinism, 100-image/tiny overfit passes |
| 4 | `src/train/{checkpoint,evaluate,train}.py` | Resume parity, NaN recovery, stop flag, distributed eval split |
| 5 | `src/control/{state,monitor,backup,controller}.py` | State machine, watchdog, dual HF + Kaggle backup tests |
| 6 | `src/server/{auth,api}.py`, `web/index.html`, `run.py` | Every endpoint tested + headless Chrome UI check |
| 7 | `benchmark.py`, `tests/gpu_check.py`, `README.md` | CPU benchmark recorded; GPU items marked **not yet verified** |
| 8 | Independent reviewer sub-agent audit | All open serious bugs resolved; final pytest pass |
