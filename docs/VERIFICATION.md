# Verification, Migration & Rollback Guide (`image-training-lab-v2`)

This document accompanies [README.md](../README.md), [ARCHITECTURE.md](../ARCHITECTURE.md), and [PERFORMANCE.md](../PERFORMANCE.md). It covers schema migration, rollback, verified offline checks, and outstanding Kaggle T4 ×2 release gates.

## Schema 2 Migration (Fresh Scratch Required)

This revision upgrades both preparation and checkpoint integrity to **schema 2**:

- **Preparation runs (`units/expected/*.json`, `binding.json`, `coordinator.json`, `manifest.json`, `summary.json`):**
  - Every run binds to a fresh content-hashed source inventory, subset plan ID, model/preprocessing revisions, and config (`binding.json`).
  - Work units are written to an immutable ledger (`units/expected/`) before claiming, and `verify_run()` reconciles every accepted item to one kept or rejected result with SHA-256 checksums across shards, metadata, `empty_text.safetensors`, `scaling_factor.json`, `coordinator.json`, and `val_images/*.png`.
  - Schema 1 / legacy preparation folders lack `binding.json` and `units/expected/`; **start with a fresh `storage.scratch_dir`** rather than reusing legacy scratch folders.
- **Checkpoints (`checkpoints/step-*.pt`):**
  - Schema 2 writes `attempts`, `noise_schema: 1`, `topology` (`world`, `batch`, `accum`, `effective`, `oom`, `recipe`), `horizon`, `completed`, and `deferred` events, validates zip integrity + `weights_only=True` readback + `os.fsync()` before replacing the previous file, and uses counter-based per-microbatch/rank noise streams for exact distributed resume parity.
  - Legacy checkpoints remain readable on single-process runs when compatible, while distributed resume explicitly rejects legacy checkpoints lacking per-rank deterministic noise topology (`Cannot exactly resume legacy distributed RNG`).
  - If all candidate checkpoints are unreadable or incompatible, `load_checkpoint()` **raises `ValueError`** instead of silently returning step 0.
- **Backup journal (`.backup_spool/<run_key>/`):**
  - Durable FIFO `job-*.json` entries + hard-linked/copied payload blobs persist across restarts and bind to the exact backend destination.
  - Committed generations write immutable `objects/<sha256>` blobs and publish `commits/<job_id>.json` last; restore validates checksums and falls back to the newest complete generation.

## Rollback Instructions

1. Stop any running controller cleanly (`POST /api/train/stop` or `POST /api/prepare/stop`, wait until `stage` is `stopped`/`finished`/`failed`, confirm both backup statuses).
2. Keep the current `storage.scratch_dir` intact as an archive (do **not** delete verified shards or checkpoints before confirming a replacement).
3. Restore the previous source checkout (or attached Kaggle dataset / repo tag) and point `storage.scratch_dir` at a separate clean directory before launching.
4. For older schema 1 runs, do not mix schema 1 shards, `manifest.json`, or `checkpoints/` with schema 2 runs or the older Git project (`Image generation model training project`).

## Offline Checks (CPU / Synthetic Only)

Verified locally on Windows, Python 3.12.10, PyTorch `2.13.0+cpu`, `OMP_NUM_THREADS=2`, `HF_HUB_OFFLINE=1` (no CUDA, NCCL, real helper downloads, tunnels, or remote uploads):

- Full syntax check (`python -m py_compile ...`) across all v2 Python modules, launcher, benchmark, and tests.
- Full test suite: `python -m pytest -q --durations=8` (covers `test_control_and_api.py`, `test_data_pipeline.py`, `test_live_browser.py`, `test_master_regressions.py`, `test_model_and_flow.py`, `test_recovery.py`, `test_training_and_checkpoint.py`).
- Loopback API & stop-latency check: `python tests/measure_api.py`.
- Isolated headless tiny run (`--tiny --headless`) into a disposable temp scratch root.
- Isolated tiny benchmark: `python benchmark.py --tiny --scratch <tmp>` (data recorded in [measurements.json](measurements.json)).

## Outstanding Live Release Gates (**Not Yet Verified**)

Run only in an authorized Kaggle `GPU T4 x2` session with matching Kaggle PyTorch/torchvision wheels and real helper access:

1. `LAB_V2_GPU_COUNT=2 python -u tests/gpu_check.py` (requires 2 GPUs, common batch with ≥10% free VRAM, Florence-2/T5/SD-VAE/SigLIP/Inception smoke tests, and 2-GPU NCCL `all_reduce`).
2. 3× comparable trials of `python benchmark.py --images 1000 --steps 200 --unit-size 256` (and `512`, `--overlap`, `--profile`, batch sweep `32/64/96/128/192`, `--compile`, `--group-shard-reads`, `--length-buckets`, `--validation-batch 4`).
3. `python run.py --compare-beams --bench-ngram` on real dataset crops.
4. Step-10 stop + resume parity check on 2×T4 NCCL (initial tolerances `rtol=1e-5`, `atol=1e-6` for FP32 state).
5. Real one-rank OOM drill, prolonged eval/KID timing check, session-expiry drain, disconnected backup retry, and clean-scratch private HF / Kaggle Dataset restore drill.

## Remaining Risks & Notes

- Installed local dev environment is CPU-only and lacks `diffusers`, `datasets`, `torchmetrics`, and `torch-fidelity`; those packages are pinned in [requirements.txt](../requirements.txt) for Kaggle.
- Local CPU tiny timing variance is high (see [PERFORMANCE.md](../PERFORMANCE.md)); do not change defaults (`work_unit_images`, `batch_per_gpu`, `lr_schedule`, `preview_steps`) without 3× live T4 ×2 trials.
- Live `gpu_check.py`, 2-T4 NCCL training, >90% GPU utilization, <5% data wait, <5% save/eval overhead, private cloud round-trips, and Cloudflare Quick Tunnel remain **not yet verified**.
