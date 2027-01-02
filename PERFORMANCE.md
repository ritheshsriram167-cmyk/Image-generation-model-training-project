# Measurements and schedule decisions

## Dataset scanning

With `data.scan_workers: auto`, the scanner allows twelve concurrent readers per available CPU, with a minimum of 16 and a maximum of 64. It uses the Linux CPU quota when available. An explicit positive worker count overrides this setting. Two independent sources can share the pool. Overlapping folders are processed in sequence so complete, read-only Kaggle image indexes can be reused.

The scanner saves SHA-256 hashes for ordinary image files in the scratch catalog. Preparation can inspect just the headers before the decoding worker checks the full image against the saved hash. Older catalogs still work through the full-read path. Refreshing a dataset builds the new index.

The dashboard shows average images indexed per second for active sources, including cached rows and ZIP entries. CPU usage covers the runtime where container counters are available. Storage latency and archive layout can limit throughput even when CPU use is low. These changes have no new timing measurements.

## Local results

Windows, Python 3.12.10, PyTorch 2.13.0+cpu, OMP_NUM_THREADS=2. Synthetic and tiny measurements cover scheduling and recovery mechanics. No production GPU, pretrained quality, private cloud or multi-hour claims follow from them. See [trial data](docs/measurements.json) and [verification](docs/VERIFICATION.md).

**Dashboard**. On the same ready-state fixture with 100,000 training rows, a 10.2 MB log, fixed hardware telemetry and 20 warm calls, Controller.status moved from 181.46 to 1.28 ms median and from 220.06 to 1.67 ms p95. The HTTP fixture uses a real Uvicorn server, authenticated loopback client, summary file, hardware monitor, the same row count and log size. Three sets of 20 warm requests measured p95 of 10.88, 22.74 and 9.05 ms. The goal was under 100 ms. With one telemetry call deliberately blocked, the parallel stop POST wrote its marker and returned in 51.22 ms. This measures control responsiveness. An active optimizer step or checkpoint still takes time to finish.

**Pipeline**. Three trials per option, 40 different synthetic JPEGs, 40 kept, 10 successful updates at batch 4, fixed seeds, 40 consumed per trial. We rotated starting options. The first five attempts are warmup for step percentiles. Values below are medians across trials. Total includes setup. Train includes model startup, checks, final serialization and evaluation. Step percentiles exclude those lifecycle events. Save + eval is the measured foreground share of train time. Upload is disabled. No asynchronous save is due before the final update in these trials.

| One option changed | Total s | Train s | Train images/s | Step p50 / p95 ms | Data wait % | Save + eval % | Validation loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tiny control, 4 preview steps | 3.29 | 1.06 | 37.66 | 39.22 / 42.60 | 6.68 | 28.98 | 1.0325 |
| Validation batch 4 | 3.02 | 1.09 | 36.77 | 38.12 / 40.42 | 7.03 | 27.52 | 1.0325 |
| Group shard reads | 3.04 | 1.13 | 35.27 | 35.81 / 37.64 | 7.03 | 28.57 | 1.0325 |
| Length buckets | 3.07 | 1.08 | 37.13 | 35.78 / 37.54 | 6.71 | 29.93 | 1.0325 |
| Full cosine | 3.25 | 1.29 | 30.97 | 32.70 / 35.88 | 6.27 | 31.91 | 1.0361 |
| Preview 15 | 3.29 | 1.24 | 32.32 | 41.87 / 45.20 | 6.76 | 34.23 | 1.0325 |
| Preview 20 | 3.21 | 1.28 | 31.28 | 34.42 / 39.05 | 7.05 | 36.69 | 1.0325 |
| Preview 30 | 2.23 | 0.65 | 61.35 | 13.87 / 17.20 | 6.75 | 42.99 | 1.0325 |
| Controller with subprocess prep | 7.73 | — | — | 12.31 / 14.65 | 6.22 | — | 1.0325 |

**Decision**. Keep the defaults. Every control and variant missed the 5% data-wait goal. Sequential runs all missed the 5% save + evaluation goal. A final save and preview every 10 steps magnify this cost. Controller time combines overlapping phases. Total control time ranged from 2.20 to 9.74 s. Even 30 preview steps had a lower median total time than 15 while consuming a larger fraction of training time. This variance rules out a reliable speed ranking. Tiny captions do not model real T5 padding. The old 3.797 s median train measurement used a different synthetic distribution and measurement path, so it cannot establish a speedup.

**Work units**. Three coordinator-only trials per size on 1,000 distinct images and a two-worker partition hint yielded the following medians. The previous generator produced only 255 unique JPEGs. These figures include inventory hashing. They exclude actual GPU execution.

| Images per unit | Emitted units | Listing s |
|---:|---:|---:|
| 128 | 9 | 3.528 |
| 256 | 5 | 3.441 |
| 512 | 3 | 3.153 |
| 1,000 | 1 | 2.923 |

A single unit cannot occupy both workers. Start the two-T4 comparison with 256 and 512, then compare the other sizes on a larger dataset. The benchmark rejects a missing GPU worker and uses smaller automatic units when needed.

## Schedule experiments

| Event | Control | Experiment or decision |
|---|---|---|
| Cancellation and progress | User stop at the next safe boundary. Training heartbeat 8 s, watchdog 15 s, startup 900 s, stale progress 600 s, 3 retries. | Measure phase p99 and choose timeouts from long runs. Aim for a control decision under 2 s plus the current operation. |
| Session | 11 h from setup, 30 min minimum reserve | Supply remaining seconds after setup. Prior p95 save and model upload durations may increase the reserve. |
| Local saves | Every 1,000 successful updates or 20 minutes, plus stop/final, retain 3 | Try `train.first_save: 50`. At 2% save overhead, allow at least 50 times the measured foreground save cost between saves, subject to acceptable work loss. |
| Model backup | Every eligible new checkpoint | Try `storage.backup_minutes: 30`. First, stop and completion take priority. Check the age of the last verified copy. |
| Logs and UI | Every 50 updates plus lifecycle events. Poll every 2 s active, 10 s idle. | Back off on disconnection and refresh after actions. |
| Validation and previews | Both every 1,000 and final. 30 Euler steps. | Keep validation fixed. Try `train.preview_every: 2500` and `preview_steps: 20`. A simultaneous score uses the 30-step reference. Compare 15/20/30 visually on identical prompts. |
| SigLIP and KID | Every 5,000 and 25,000. KID zero disables. | Use `train.kid_reserve_seconds` based on observed scoring duration. Try `score.cache_features: true` only with repeated scoring on the identical verified split. |
| LR | Warm up 1,000, hold 1e-4 to 80,000, cosine to 1e-5 at 100,000 | Try `train.lr_schedule: cosine` after warmup. Match seed, effective batch, consumed images and validation. At batch 128 the control consumes 12.8M examples before rejects. |

## Reproduction and remaining release gates

Run the offline commands with the PowerShell environment from the [README](README.md). Each benchmark allocates a fresh subdirectory and saves report.json. The variant script runs 27 jobs.

```powershell
python tests/measure_api.py
python tests/measure_local.py --units
python tests/measure_variants.py --scratch "$env:LAB_TEST_ROOT"
python benchmark.py --tiny --overlap --scratch "$env:LAB_TEST_ROOT"
```

Only in an authorized T4 ×2 session with helper access, run the following from v2.

```bash
LAB_V2_GPU_COUNT=2 python -u tests/gpu_check.py
python benchmark.py --images 1000 --steps 200 --unit-size 256
python benchmark.py --images 1000 --steps 200 --unit-size 256 --overlap
python benchmark.py --images 1000 --steps 200 --unit-size 256 --profile
```

Repeat each setting at least three times. Try `--batch` values 32/64/96/128/192 only as memory allows. For two ranks at accumulation 1, 12,288 consumed images require 192/96/64/48/32 successful updates respectively in the absence of rejects. Verify actual consumption. Require at least 10% free memory on each GPU through the worst workload, including EMA, scoring and saves. Inspect per-device utilization and peak allocations, targeting above 90% steady utilization. Sampled telemetry can miss spikes. Use separate trials for `--compile`, `--group-shard-reads`, `--length-buckets` and `--validation-batch 4`. Include compilation startup and warm throughput. The short benchmark disables KID. Measure cache hits in a regular training run with two due KID events. Keep finite checks and verify identical coverage and recovery. Promote only if gains exceed observed variance with stable memory and quality.

Run the step-10 restart comparison on NCCL with identical versions, seeds and topology before approval. Require exact IDs, counters and event steps. Check FP32 state with initial tolerances rtol 1e-5 and atol 1e-6 and record maximum errors. Investigate deviations before setting a broader tolerance. Perform a real one-rank OOM, prolonged evaluation, expiry, disconnected backup and clean private restore drill before unattended use.
