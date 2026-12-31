# Time to 90% fidelity on one T4

## What the earlier run showed

The uploaded Kaggle report `diag-20261231-163430-29bb` recorded five passing checks. Both T4s trained on the same ten car photos for five minutes. The full experiment took 481 seconds including preparation and scoring. Each update included all ten images.

| At five training minutes | Test 1, SC-HFR | Test 2, progressive L3 |
| --- | ---: | ---: |
| Completed cycles | 960 | 1,187 |
| Average ms per ten-photo cycle | 312.66 | 252.91 |
| Training images per second | 31.98 | 39.54 |
| GPU usage | 98.0% | 98.6% |
| Approximate training energy in Wh | 5.473 | 5.477 |
| Held-out flow MSE | 1.7609 | 2.2313 |
| Four-step ms per generated image, batch two | 931.88 | 1,000.46 |
| Four-step new-prompt SigLIP margin | +2.8927 | −0.9162 |
| New prompts ranked first at four steps | 2/4 | 1/4 |

Progressive L3 processed 23.6% more images per second, including 402 cycles at a smaller resolution. Test 1 had better new-prompt logits at all three sampling budgets at five minutes. Its four-step output had higher new-prompt logit and margin than its 16-step output and took 19% less time per generated image. Eight steps had the best training-caption logit. All ten input crops were enlarged, and the examples still showed substantial blur. Four prompts and one seed give limited evidence.

The project keeps fixed SC-HFR, WSD, AM2-PC, guidance 4 and rescale 0.5. Default generation and evaluations that follow sample.steps now use four steps. Existing explicit overrides, saved models and the original comparison's 16-step reference stay in place. The ZIP has no paired pixel comparisons to original photos and no 480p runs. Single-photo time to 90% cannot be inferred by dividing the ten-image times.

## Running the new experiment

1. Use the updated server and dashboard in Kaggle. One CUDA GPU is sufficient. On a two-GPU notebook, this preset runs on GPU 0 alone.
2. In **Datasets**, scan a source with at least two distinct photos. Prefer images at least 854 × 480. In **Test → Time to 90% fidelity**, choose this source and a seed.
3. Choose the measurement interval. The default is **100 cycles**. With 200 cycles selected, five checks cover 1,000 cycles. Select **Cycle** to measure after each update. Generating and scoring after every cycle can consume most of the run.
4. Select **Run 90% Fidelity Test**. Each stage stops training when all photos reach 90%, five consecutive checks fail to improve the best score, or the stage reaches its time limit. The default limit is **one hour per stage**, including routine scoring. The worker evaluates the best checkpoint and advances to the next stage automatically. Setup, warm-up, the last check and the sampling sweep can add time. **No time limit** leaves the five-check rule and session guard active.
5. Download **Full Bundle** before closing Kaggle. Stopping early preserves completed records and the available checkpoint trace. The report contains prompts and generated images that may closely reproduce private photos. Review before sharing. Source files and experimental model weights are excluded.

## Checking progress and ending a stage

Look for **Fidelity v2** in the startup log. The dashboard checks that it is connected to a compatible Kaggle server, and the server checks the worker version before accepting progress. The launcher applies repository updates while idle. An experiment started with earlier code keeps using that code. Save its partial report before restarting the updated lab and reloading the dashboard.

The stage plan shows the current and next stages. Each completed measurement has a log entry with the cycle, measured score, best score and count of checks without improvement. The supervisor counts completed measurements independently from the saved trace. Refreshes and recurring status messages cannot increment the counter.

Click **Manually Stop** on the highlighted card in **Stage plan** or in the live row at the top of the results table. The same action appears as **Force stop & start next** in the Test toolbar. The buttons become available once a stage starts, after shared setup. The worker finishes the current GPU operation, keeps the best measured result and skips remaining sampling checks. If you stop during warm-up, it records a baseline before advancing. The stage shows **Completed manually** and the next stage starts automatically. A manual stop alone never counts as reaching 90%.

On the last stage, **Manually Stop** saves the results and prepares the report. The toolbar calls this **Force stop & finish**. **Cancel entire test** requires confirmation and stops the whole plan.

If **Manually Stop** is disabled and the page identifies an older Kaggle worker, that running worker only supports ending the entire test. Let the run finish or cancel it if you want a partial report. Download **Full Bundle**, then restart the updated lab, reload the dashboard and start a new fidelity test. Refreshing the browser alone leaves the old worker running.

## Training plan

Each method trains sequentially on the same T4 with a shared text and latent cache. Every fresh stage checks the same initial parameter hash. Test 1 finishes its stages before Test 2 begins. Each method trains on photo A at 360p and 480p independently, then on A and B together at both sizes. The optional two-photo 160p stage starts fresh. The two photos share a single network in each two-photo stage.

| Output | Test 1 | Test 2 for the first 48 training seconds | Test 2 thereafter |
| --- | --- | --- | --- |
| 360p | 640 × 360 | 384 × 216 | 640 × 360 |
| 480p | 854 × 480 | 512 × 288 | 854 × 480 |
| 160p | 284 × 160 | 168 × 96 | 284 × 160 |

The 480p and 160p paths pad the outside edges for the 8× VAE and crop away the padding before scoring. The baseline VAE round trip uses each photo's encoded mean. A low score there can help diagnose lost detail. It is a reference measurement, not a mathematical limit on the trained generator.

With continued training selected, the new two-photo model starts from the best single-photo EMA at that resolution, with fresh optimizer and schedule. Total cost includes the actual earlier single-photo run even when an earlier checkpoint was best. Turn this off for a fresh comparison. The two methods share the previous pilot's AdamW optimizer, 25-update warm-up, five-minute WSD training horizon, caption tiers, unconditional dropout and EMA. Beyond five training minutes the learning rate stays at its floor.

## Reading results

- Each successful optimizer update consumes one example of every photo. A two-photo cycle trains on two examples. Skipped FP16 updates add time and do not count toward cycles.
- Cycle zero establishes the baseline. The counter resets for each stage and whenever the lowest photo score beats its previous best at two decimal places. Equal scores and declines count toward the five-check limit. At the default 100-cycle interval, a best score of 89.41% at cycle 3,500 followed by five checks at or below 89.41% ends training at cycle 4,000. The report records a plateau, preserves the best checkpoint for evaluation and leaves the 90% milestone unreached.
- The four-step generator starts from fixed random noise. Both prompts use identical noise. The lab's pixel Composite Quality Index (CQI) scores full-size output against the corresponding RGB target, combining structure, color, edges, phase and sharpness. A score of 90 is a threshold on this index. It measures reproduction of familiar photos. Use the ten-image experiment to examine unfamiliar prompts separately.
- Each milestone uses unrounded scores and requires **every photo** to clear the threshold in the same check. The first recorded 43% and 90% observations have a preceding cycle in the trace. A miss stays unmeasured. A check at cycle zero measures initial performance.
- The best checkpoint maximizes the smaller score. The final sweep measures 1, 2, 4, 8 and 16 generation steps there. A separate four-step measurement changes the noise seed to expose fragile matches. These extra checks cannot change the four-step training milestones.
- Stage training time excludes scoring. Wall time includes scoring and other stage overhead. Shared setup, warm-up and the final step sweep are separate. The chart shows stage training seconds. The comparison ranks time and cycle counts using total training cost including parent runs, and only among stages that reached the target.
- `summary.md` contains the comparisons. `report.json` under `telemetry.fidelity` includes per-photo results, seed checks, crop hashes, resource measurements and the step sweep. `fidelity_trace.jsonl` contains the measurement history. The PNGs show each stage's best four-step images and the paired comparisons.
