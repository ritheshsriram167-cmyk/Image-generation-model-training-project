# Training research review

## Verdict

Keep the latent DiT pipeline, full-precision reference decoder, seeded validation, and separate inference export. The most important corrections concern objective scaling, multi-GPU loss statistics, and how the scheduler counts successful work. L3 is the default candidate. L6 remains experimental because it adds a distributed reduction and state to each run.

This is a source review. No training, tests, diagnostics or timing measurements were run for these changes. Accuracy, convergence, T4 throughput and memory use remain unmeasured. The small pixel-space memorization experiment in the archive cannot establish a quality target for this latent model.

## Formula corrections

The local references are [the master report, Profile C and formula index](<../../Full research report/MASTER_FULL_RESEARCH_REPORT.md>) and [the archived loss simulator](<../../Full research report/02_kaggle-t4-research-center/sims/sim_loss_formulas.py>). The simulator implements the project-specific L3 and L6 objectives. They are experimental.

### L3 dual-space loss

The trainer uses data at `t = 0`, noise at `t = 1` and target velocity `noise - z`. The simulator uses the opposite clock, so its clean fraction is `s = 1 - t`. With velocity error `e`, the clean reconstruction error is `-t e`. Its sign cancels in the even penalty.

```text
rho(d, e) = 2 d (sqrt(e² + d²) - d)
g(t)      = (1 - t)² / (t² + 0.01)
L3        = 0.70 mean(rho(0.5, e)) + 0.55 g(t) mean(rho(0.35, t e))
```

The clean term previously omitted the factor `2 × 0.35 = 0.70`. It was about 43% too large relative to the simulator. The velocity factor is 1. The implementation rationalizes the subtraction near zero and avoids reconstructing a second full latent. See [flow.py](../src/model/flow.py).

### L6 adaptive loss

The prior implementation normalized against the current local batch and used a logarithmic penalty. The revised implementation uses 16 moving averages by clean fraction and one global moving average. All start at 1. For the per-image velocity penalty `ell`, use the history from the preceding successful update.

```text
u = clamp(log(bin_mean), -0.8, 1.5)
w = 1 / sqrt(1 + (ell / max(3 global_mean, 0.0001))²)
w = w / (mean(w) + 0.000001)
L6 = mean(w exp(-u) ell + u + 0.8)
```

Weights are detached from gradients. Each distributed microbatch reduces 16 sums, 16 counts and the weight sum across ranks. Accumulated sums and counts update the history once per successful optimizer step with 0.95 momentum. Empty bins keep their values. Rejected attempts and out-of-memory retries discard pending statistics. The checkpoint saves the 17 history values. A new dataset starts with fresh history. This extends the single-device simulator to gradient accumulation and distributed training.

### Sampling and validation

Validation now uses the configured time shift on fixed seeded logit-normal draws. It still reports velocity MSE so different loss families share a metric. Compare validation values only at matching time shifts, datasets and seeds. The timestep distribution and shift are based on [Scaling Rectified Flow Transformers, equations 19 and 23](https://arxiv.org/html/2403.03206v1).

## Scheduling and performance

| Area | Change and reason |
|---|---|
| WSD | Linear warmup, stable rate through roughly 70% of the budget, then cosine decay to the configured floor. Profile C sets the default floor to 1% of peak, changing it from 1e-5 to 1e-6 for the standard 1e-4 peak. Custom YAML rates remain explicit. The three phases follow [MiniCPM §4.2](https://arxiv.org/html/2404.06395v1). The split and floor come from the local profile. |
| Cycle budgets | Decay, the REPA cutoff and the guide checkpoint follow successful image count. The original effective batch anchors the warmup horizon across batch reductions. The last update can finish a full batch beyond the requested number of images. |
| Dataset changes | Periodic logging, saves, previews, scoring and step-based validation use the active dataset's local update count. Numbered checkpoint filenames retain the global step. |
| Open-ended mode | Warmup leads into a plateau, with learning-rate reductions and stopping controlled by patience. The dashboard omits a finite ETA and progress target. A run with no usable validation or KID measurement cannot trigger metric-based patience. |
| REPA | After the cutoff, workers stop requesting DINO patches, transfers omit those features and the model skips the projection head. A zero gradient path keeps the parameters connected for DDP. Already prefetched batches can still contain patches. |
| Checkpointing | Coincident best and numbered saves share one verified snapshot. Atomic hard links are used where supported, with a copy fallback. The slow and fast EMA states stay distinct. |
| Dashboard | Throughput counts images from successful updates. The progress bar excludes steps from prior datasets. The displayed loss type follows the saved metrics when available. |

The [scheduler](../src/train/schedule.py) is shared by the [trainer](../src/train/train.py) and [forecast script](../research_schedule.py). The forecast prints this document and selected schedule milestones. It reads configuration and optionally the prepared manifest. It does not probe hardware, launch training, or write a model.

```bash
python research_schedule.py --rows 10000 --world 2 --batch 32
```

The example assumes 10,000 training rows after splitting and 32 examples per GPU. Use `--data-dir` in place of `--rows` to read the prepared split. The forecast assumes a fresh run with the supplied configuration. Without a row count or manifest, the script prints only these notes.

## Compatibility

L3 and L6 now have distinct recipe revisions. Earlier objective versions and changed learning-rate settings can cause an exact training resume to be rejected. Preserve existing checkpoints and use a separate run or project for the corrected recipe. A legacy L6 checkpoint lacks the history needed to reproduce the new algorithm. Existing inference exports are unchanged.

The remaining empirical question is whether the revised objectives improve held-out quality per unit of training time. Compare equal data splits, resolution, effective batch, successful updates, validation seeds and decoder settings. Report throughput and memory alongside validation MSE, KID and prompt retrieval. A high CPU utilization percentage alone does not show that the GPUs received data on time.
