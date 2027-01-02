# Training research review

## Fixed SC-HFR

The lab uses one rectified-flow objective at a fixed project resolution. The network predicts velocity from a noisy latent and caption. Its objective combines velocity and reconstructed latent errors with multiscale edge, Laplacian, frequency and structural terms. SC-HFR gradually introduces finer detail while retaining the image dimensions. The trainer keeps the calibration state with the saved weights.

The training page, project creation, recovery, benchmark jobs and fidelity worker now share this objective. The fidelity test uses four stages and an optional fifth. See the [fidelity guide](FIDELITY.md) for the exact sizes and score definitions.


### Sampling and validation

Validation now uses the configured time shift on fixed seeded logit-normal draws. It reports velocity MSE for continuity with earlier validation results. Compare validation values only at matching time shifts, datasets and seeds. The timestep distribution and shift are based on [Scaling Rectified Flow Transformers, equations 19 and 23](https://arxiv.org/html/2403.03206v1).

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

Existing Fixed SC-HFR checkpoints retain their training recipe and resume checks. An older checkpoint trained with a different objective remains available for inference. Use a new project for Fixed SC-HFR when exact resume is incompatible. The change does not rewrite existing weights, version history or backups.

Compare held-out quality at matching data splits, resolution, effective batch, successful updates, validation seeds and decoder settings. Report throughput and memory alongside validation MSE, KID and prompt retrieval.

## Diagnosis follow-up

The diagnosis report includes repeated findings and design observations. This review covered the following critical paths in the working tree.

| Report entry | Current behavior |
| --- | --- |
| C1 | Status reads collect controller state before acquiring the log lock to avoid reversing the lock order. |
| C2 | Normal shutdown disconnects the Hub client while preserving a saved private token. Explicit clearing deletes it. |
| C3 | Rechecking a prepared dataset preserves the committed validation split and reference pairs. Missing required files stop verification. |
| C4 | New training identities include cycles, total steps and patience. Explicit extensions follow the original run. |
| C5 | Prepared-data identities account for text width and relevant source overrides. Performance settings are separate. |
| C6 | Sidecar scans release waiting readers on failure and respect cache resets. |
| C7 | CPU captioning uses full precision. |
| C8 | The classic architecture experiments select their intended network explicitly. |
| C9 | The overlap benchmark confirms the same selection before starting preparation. |

### Training and evaluation

The distributed trainer wraps the loss and its optional self-correction in one distributed forward pass. Both workers use the same decision to accept or skip an optimizer update. For flipped images with feature alignment enabled, the trainer uses the matching flipped representation. A pause for low disk space reports the last checkpoint that finished writing. Graceful shutdown still requires time and space to save.

Min-SNR remains disabled by default. When enabled for a new run, the velocity term uses the bounded weight from [Hang et al.](https://arxiv.org/abs/2303.09556) and the clean-latent term uses its own capped SNR. Applying this rule to SC-HFR and linear flow is a project adaptation. The run identity records the weighting rule. Matching earlier checkpoint recipes retain their historical weighting when resumed.

### Checkpoint storage

The Hub cleanup first checks which versions remain visible. It then compares retired model objects against live repository references before requesting [permanent deletion with history rewriting](https://huggingface.co/docs/hub/en/security-removing-sensitive-data). The operation can change Hub commit IDs. **Reclaim HF storage** runs the remote cleanup independently of local retention. The reported deletion size counts unique objects confirmed absent on a subsequent listing.

### Verification scope

This pass reviewed source, parsed Python and dashboard JavaScript, and compared the launcher copies. No test suite, benchmark, training session, or live Hub deletion was run. Two-GPU behavior, accuracy, throughput and quota changes remain unmeasured.
