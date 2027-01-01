# Does early visual supervision improve generalization at fixed training exposure?

## Hypothesis

A small generator trained from scratch must learn visual structure, interpret the prompt and estimate a flow field simultaneously. A frozen vision teacher might help the early layers organize image regions and prompt features. Continued pressure to reproduce the teacher could interfere with fine detail. The candidate fades this pressure out and finishes with the same SC-HFR objective as the baseline.

This is a local proposal for two T4s. There are no measured gains in this package. The lab does not transfer paper benchmarks or archived reconstruction scores to unseen prompt accuracy.

## Research basis

| Evidence | Design decision and limitation |
| --- | --- |
| [Esser et al., Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206) | Retain the existing rectified-flow path. Both arms use the same adaptive SC-HFR timestep algorithm. Its history can diverge as the models learn. |
| [Yu et al., Representation Alignment for Generation](https://arxiv.org/abs/2410.06940) | Supervise intermediate noisy features with a clean, frozen visual encoder. This study uses a much smaller DiT, pooled patches and text conditioning. The paper's training speedups do not set an expected gain here. |
| [HASTE, REPA Works Until It Doesn't](https://arxiv.org/abs/2505.16792) | Early termination motivates removing auxiliary targets. This experiment uses a cosine taper and omits teacher attention-map distillation. The taper and its duration are local hypotheses. |
| [Lee et al., Aligning Text to Image in Diffusion Models](https://arxiv.org/abs/2503.08250) | Give the caption pathway a direct visual target. The local implementation uses cosine regression to a global feature without constructing negatives. It is distinct from the paper's soft-token contrastive method. |
| [Oquab et al., DINOv2](https://arxiv.org/abs/2304.07193) | Use the frozen small encoder on the same training crop the VAE receives. Cache compressed spatial and scene features for the candidate only. |
| [Zhai et al., SigLIP](https://arxiv.org/abs/2303.15343) and [Ghosh et al., GenEval](https://arxiv.org/abs/2310.11513) | Use a separate image-text encoder for retrieval. Counting, position, object binding, text rendering and aesthetics require additional evaluation. The score is a proxy and this lab does not implement GenEval. |

The project's archived one-photo result measured reconstruction of an image used in training. Its pixel CQI is not the baseline of this study. For a prompt like “a green boat beside a pier,” many correct generated scenes can differ from the held-out photograph at almost every pixel.

## Control and intervention

The reference math is a private snapshot of revision `93cc405`. The local core includes the DiT, SC-HFR calibration and loss, AM2 predictor-corrector sampler and learning-rate function. There are no runtime imports from the live app. The study reuses the model and objective from Test 1. Both arms train in a new, matched dataset harness with one full caption truncated at 64 T5 tokens, 10% null conditioning, posterior sampling, AdamW, FP16, gradient clipping, EMA and warmup/stable/decay. Single-photo latent fitting and the special memorization batches are excluded. Thus the study compares methods within this harness.

**A · Fixed SC-HFR.** For clean latent z, noise e and time t, the noisy input is (1 − t)z + te and the velocity target is e − z. The original curriculum constructs a blurred target early, then releases detail. Adaptive timestep calibration, structural penalties and the periodic self-correction pass remain active.

**B · Fixed SC-HFR with early alignment.** Add three training-only heads. A frozen DINOv2-small pass at 140 × 252 yields a 10 × 18 patch map, pooled to 5 × 9, plus a scene token. The model predicts these targets from block four after removing register tokens, and from mask-pooled text features. The teacher sees training images only. The candidate reads 46 half-precision tokens per training photo while the auxiliary weight is nonzero.

Let P be mean patch cosine error, G the scene cosine error and C the caption-to-scene cosine error. Each error is one minus cosine similarity. Let m be one for a retained caption and zero otherwise. For each batch the added loss before weighting is

```text
mean[0.55 (1 − t) P + (0.30 + 0.25 t) (1 − t + mt) G]
+ 0.25 sum[m C] / max(1, sum[m])
```

The multiplier rises linearly to 0.12 by 3% of successful updates, stays at 0.12 through 25%, and falls by a half cosine to zero at 45%. At high noise the method emphasizes the whole scene over fine patches. It suppresses caption targets on dropped prompts. After 45%, B stops reading teacher features and training auxiliary heads. Only the same EMA generator used by A is sampled. The teacher does not add sampling steps.

## Fair comparison

- Fix the split, ranked photo pool, initialization hash, exposure count, batch, optimizer schedule, sampling steps, classifier-free guidance, random draws and held-out prompts. Each arm gets its own calibration and optimizer. A retry after FP16 overflow reuses the same rows. Different GPU kernels can introduce nondeterminism.
- Nest smaller subsets inside larger subsets. Each run starts fresh. Use the same total image budget at every scale. The effective passes equal updates × batch / training photos. Increasing size lowers repetition. A separate fixed-passes study would answer a different question.
- Validation is observed at 25%, 50% and 100%. The last EMA model alone receives the test prompts. No automatic best-checkpoint selection. Never tune on the final test outcomes and reuse them as independent evidence.
- Measure optimizer time including data waits, images per second, peak allocated GPU memory and generation time including VAE decode. Separate setup, teacher extraction and training. This is an equal-update comparison. Total wall time, GPU energy and inference latency can differ. Teacher extraction can overlap VAE encoding on a second GPU. Its measured duration cannot simply be subtracted from total preparation time. Use a separate cold run to measure the standalone cost. Downloads, scoring and storage can affect end-to-end cost.
- Report the match rate of real held-out photos against their descriptions. Low scores indicate ambiguity or a scoring-model limitation. Compare the paired generated images, cosine, signed retrieval margin, average pairwise embedding distance and held-out velocity error at t = 0.2, 0.5, 0.8. Higher diversity alone can reflect noise.

## Primary measure and decision rule

For each generated image, score eight held-out captions in a fixed group with a frozen SigLIP model. A hit requires the correct caption to beat every distractor strictly. There is no best-of-many selection. Chance is 12.5%. The relative target is B ≥ 1.5 × A. For example, 30% → 45% is a 15 percentage point gain. Above a baseline of 66⅔% the relative target becomes impossible. At zero baseline the ratio is undefined. Both cases stay visible.

The paired bootstrap resamples training seeds and eight-caption groups together across arms, using 4,096 resamples. Report the 95% percentile interval for B − A and separately for B − 1.5 A. This interval describes variability in this study. With few seeds it is approximate and cannot establish general superiority.

A research pass requires at least two sizes, three independent seeds per size, at least 256 test prompts, all planned pairs, and **every** condition below at each size.

- Real-photo retrieval at least 50%. Baseline above chance, and the candidate's interval lower bound above chance.
- At least 50% relative gain, at least five percentage points absolute gain, lower interval bound for B − 1.5 A at or above zero, and no seed with lower top-1 accuracy.
- Mean cosine and retrieval margin maintained. Velocity MSE within 2% of baseline or better. At least 95% of baseline embedding diversity.
- Mean training time at most 115% of the baseline at equal exposure. Teacher preparation is shown separately and requires review for a one-off run.

These are proposed engineering thresholds, not universal research standards. A pilot can be informative even when inconclusive. A passing score only queues human review. Confirm on fresh data and inspect blinded image pairs for prompt compliance, artifacts, visible copying and diversity before deciding whether to change any production code.
