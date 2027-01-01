# Image Training Lab v2 — Architecture

## Module Layout

```
configs/default.yaml
src/
  config.py            config loading, validation, scratch dirs, CPU affinity, Kaggle secrets
  tiny.py              deterministic CPU stand-ins for --tiny testing
  data/
    catalog.py         background metadata scanner + seeded subset selector (10%/20%/50%/count/all)
    shards.py          atomic work-unit queue + memory-mapped safetensors shard IO (packed T5 + VAE mean/logvar)
    coordinator.py     CPU scan, header checks, SHA-256 exact dedup, 1,000-image work units, raw HF cleanup
    worker.py          GPU worker: DataLoader (EXIF, alpha->white, center crop 768 & 256), Florence, VAE, T5, writer thread
    verify.py          near-dup dHash, bad caption filter, count verification, val split by hash, 50 review pairs, manifest
  model/
    dit.py             ~39.8M-param DiT (patch 2, width 384, depth 12, heads 6, adaLN-Zero, 2D sin-cos, cross-attn)
    flow.py            rectified flow (t=0 data, t=1 noise): x_t=(1-t)*z+t*noise, target=noise-z, Fixed SC-HFR
    sample.py          deterministic Euler sampler (t=1 -> t=0), CFG, VAE scaling & decode
  train/
    checkpoint.py      atomic CPU-copied async checkpointing (keep 3), manifest/config hash guard, RNG/scheduler restore
    evaluate.py        rank-split validation MSE (fixed noise/t), 4 fixed samples, SigLIP score, KID metric
    train.py           DDP torchrun loop, memmap prefetch, CUDA stream overlap, fused AdamW, NaN recovery, session stop
  control/
    state.py           atomic state.json, strict state machine, heartbeat tracking
    monitor.py         nvidia-smi telemetry, CPU %, disk free (<2 GB guard), session timer margin
    backup.py          dual cross-session backup: private HF repos + private Kaggle Datasets fallback (+ working/none)
    controller.py      single GPU job arbiter, auto-resume, watchdog (10 min / 3 restarts), live generate queue
  server/
    auth.py            CSPRNG token -> HttpOnly cookie, path containment, optional SHA-256 verified Cloudflare tunnel
    api.py             FastAPI JSON-only endpoints (§10) + subset selector endpoints + SSE-free delta log polling
web/index.html         light frosted-blue UI derived from Frontend/index.html (Training, Datasets, Test Model)
tests/
  gpu_check.py         Kaggle T4 x2 live verification script
  test_*.py            offline CPU test suite
run.py                 single CLI entry point (--tiny, --headless, --tunnel, --force, --compare-beams)
benchmark.py           1,000-image prep + 200-step train profiler & batch-size auto-tuner
```

## On-Disk Workspace Layout (`<scratch>/`)

```
<scratch>/
  state.json                   controller state machine + heartbeat metadata
  lab.log                      controller/worker combined log file
  catalog/<version>.sqlite     immutable source metadata index
  confirmed.json               confirmed subset plan (id, mode, value, count, bytes, sources, seed)
  runs/<run_id>/
    units/
      pending/<unit>.json      unclaimed work units (up to 1,000 images each)
      claimed/<unit>.json      atomically claimed units with owner PID + timestamp
      done/<unit>.done         completion marker written only after shard rename succeeds
    shards/
      <unit>.safetensors       packed shard (see schema below)
      <unit>.meta.json         per-image metadata (id, sha256, source, license, caption, short, flip_ok, reject)
    empty_text.safetensors     single packed FP16 T5 embedding of "" for CFG
    val_images/<id>.png        256x256 RGB copies of validation images
    pairs/pairs.json           50 random [id, caption, source] review entries
    pairs/<id>.png             256x256 RGB copies for UI review
    manifest.json              verified dataset counts, sources/licenses, val_ids, shard map, manifest_hash
    checkpoints/step-*.pt      last 3 full checkpoints
    eval/samples.json          latest 4 checkpoint samples + prompts
    eval/history.json          {step:[], loss:[], clip:[], val:[], kid:[]}
    requests/                  live generate request-*.json / reply-*.json queue
    heartbeats/                per-worker heartbeat JSON files
```

## Packed Shard Schema (`shards/<unit>.safetensors`)

Each shard contains only **kept** images from that work unit, memory-mapped via `safetensors.safe_open`:

| Tensor | Dtype | Shape | Meaning |
|---|---|---|---|
| `mean` | `float16` | `[N, 4, 32, 32]` | SD-VAE latent posterior mean (before `scaling_factor`) |
| `logvar` | `float16` | `[N, 4, 32, 32]` | SD-VAE latent posterior log-variance |
| `flip_mean` | `float16` | `[N, 4, 32, 32]` | optional, only when `data.flips: true` |
| `flip_logvar` | `float16` | `[N, 4, 32, 32]` | optional, only when `data.flips: true` |
| `flip_ok` | `bool` | `[N]` | true iff caption has no direction/text cue |
| `det_emb` | `float16` | `[L_det_total, D]` | packed real-token T5 embeddings for detailed captions |
| `det_off` | `int64` | `[N + 1]` | CSR offsets into `det_emb` |
| `short_emb` | `float16` | `[L_short_total, D]` | packed real-token T5 embeddings for short captions |
| `short_off` | `int64` | `[N + 1]` | CSR offsets into `short_emb` |

Empty CFG embedding lives once in `empty_text.safetensors` (`emb`: `[L_empty, D]`, `float16`).

## Rectified Flow Convention (§5)

- `t = sigmoid(normal(0, 1))`, `t ∈ (0, 1)` where `t = 0` is **data** and `t = 1` is **noise**.
- Forward mixing: `x_t = (1 - t) * latent + t * noise`
- Target velocity: `v_target = noise - latent`
- Fixed SC-HFR combines velocity, latent reconstruction and structural errors with calibrated self-correction. Validation tracks velocity MSE.
- Euler sampling (`t = 1 -> 0`): `dt = 1 / steps`, `t_i = 1 - i / steps`, `v = v_empty + cfg * (v_text - v_empty)`, `x = x - v * dt`, then decode `x / vae.config.scaling_factor`.

## API Contract (§10 + Subset Selector)

Every response is JSON. Errors return `{"error": "<plain explanation>"}`. Stop returns `{}`.

- `GET /api/status` — `{running, step, total, loss, clip, eta, gpu, logs, checkpoint, samples, prep, perf, state, backup, plan, presets, seed, free, overfit, validation_fraction, session}`
- `GET /api/history` — `{step:[], loss:[], clip:[], val:[], kid:[]}`
- `GET /api/datasets`, `POST /api/datasets {id}`, `POST /api/datasets/refresh`, `POST /api/datasets/confirm`
- `GET /api/pairs`, `GET /api/pairs/{id}`
- `POST /api/prepare/start {datasets, train_when_ready?, selection?}`, `POST /api/prepare/stop`
- `POST /api/train/start {datasets, selection?, force?}`, `POST /api/train/stop`
- `POST /api/generate {prompt, steps, cfg, seed}`
- `POST /api/backup/retry`
