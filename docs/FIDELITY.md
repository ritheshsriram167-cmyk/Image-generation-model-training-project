# Time to 90% fidelity on one or two GPUs

## Fixed SC-HFR

Test 1 is the lab’s only training method. Its configuration name is `sc_hfr_latent`. The model learns at the selected resolution from the first update. SC-HFR adjusts how it learns fine detail within that resolution.

The four-step 360p single-photo output in the archived run `diag-20261231-190005-9a07` scored 89.25% pixel CQI. That run used earlier caption and guidance settings. Its score measures reproduction of a familiar image and does not predict performance on new prompts.

## Running the fidelity test

1. Use the updated server and dashboard in Kaggle. One CUDA GPU is sufficient. With two GPUs, independent stages run in parallel. When continuation is enabled, each resolution stays on one worker. The first free worker takes the optional 160p stage.
2. In **Datasets**, scan a source with at least two distinct photos. Prefer images at least 854 × 480. In **Test → Fixed SC-HFR · Time to 90%**, choose this source and a seed.
3. Choose the measurement interval. The default is **100 cycles**. With 200 cycles selected, five checks cover 1,000 cycles. Select **Cycle** to measure after each update. Generating and scoring after every cycle can consume most of the run.
4. Select **Run 90% Fidelity Test**. Each stage stops training when all photos reach 90%, five consecutive checks fail to improve the best score, or the stage reaches its time limit. The default limit is **one hour per stage**, including routine scoring. The worker evaluates the best checkpoint and advances to the next stage automatically. Setup, warm-up, the last check and the sampling sweep can add time. **No time limit** leaves the five-check rule and session guard active.
5. Download **Full Bundle** before closing Kaggle. Stopping early preserves completed records and the available checkpoint trace. The report contains prompts and generated images that may closely reproduce private photos. Review before sharing. Source files and experimental model weights are excluded.

## Checking progress and ending a stage

Look for **Fidelity v3** in the startup log. The dashboard checks that it is connected to a compatible Kaggle server, and the server checks the worker version before accepting progress. The launcher applies repository updates while idle. An experiment started with earlier code keeps using that code. Save its partial report before restarting the updated lab and reloading the dashboard.

The stage plan shows the current and next stages. Each completed measurement has a log entry with the cycle, measured score, best score and count of checks without improvement. The supervisor counts completed measurements independently from the saved trace. Refreshes and recurring status messages cannot increment the counter.

Click **Manually Stop** on the highlighted card in **Stage plan** or in the live row at the top of the results table. The same action appears as **Force stop & start next** in the Test toolbar. The buttons become available once a stage starts, after shared setup. The worker finishes the current GPU operation, keeps the best measured result and skips remaining sampling checks. If you stop during warm-up, it records a baseline before advancing. The stage shows **Completed manually** and the next stage starts automatically. A manual stop alone never counts as reaching 90%.

On the last stage, **Manually Stop** saves the results and prepares the report. The toolbar calls this **Force stop & finish**. **Cancel entire test** requires confirmation and stops the whole plan.

If **Manually Stop** is disabled and the page identifies an older Kaggle worker, that running worker only supports ending the entire test. Let the run finish or cancel it if you want a partial report. Download **Full Bundle**, then restart the updated lab, reload the dashboard and start a new fidelity test. Refreshing the browser alone leaves the old worker running.

## Training plan

Each stage uses a single GPU. The workers start together, share photo preparation and reuse their decoders. A worker claims another independent group when it finishes. Every active card shows its GPU and has a separate stop button. Manual stop affects only that stage. Every fresh stage checks the same initial parameter hash. The experiment uses temporary weights and leaves saved projects alone.

| Stage | Training photos | Training and output size |
| --- | --- | --- |
| 1 | A | 640 × 360 |
| 2 | A | 854 × 480 |
| 3 | A and B | 640 × 360 |
| 4 | A and B | 854 × 480 |
| 5 (optional) | A and B | 284 × 160 |

The 480p and 160p paths pad the outside edges for the 8× VAE and crop away the padding before scoring. The baseline VAE round trip uses each photo's encoded mean. During shared preparation, the worker freezes the decoder and adjusts one latent at a time for up to 12 steps to reduce pixel and edge errors. It checks the original RGB crop every four steps and keeps a change only when reconstruction CQI improves. If GPU memory is insufficient, it keeps the original encoding. The report shows both reconstruction scores, any fallback and the time spent on shared preparation. A low VAE score can indicate lost detail. It does not establish an upper bound on generation quality.

With continued training selected, the new two-photo model starts from the best single-photo EMA at that resolution, with fresh optimizer and schedule. Total cost includes the actual earlier single-photo run even when an earlier checkpoint was best. Turn this off for a fresh comparison. The test uses AdamW, 25-update warm-up, five-minute WSD training horizon and EMA. Beyond five training minutes the learning rate stays at its floor.

The one- and two-photo experiment uses each photo's full prompt throughout training and evaluation. Identical prompts get distinct photo labels. Each training target is fixed, while flow noise changes every update. Every fourth update, both photos share a fresh noise draw at t = 0.999 so the model learns to distinguish the prompts near the start of generation. Sampling uses guidance 1 with only the conditional prediction. The ordinary training pipeline retains its project caption and generation settings.

## Reading results

- Each successful optimizer update consumes one example of every photo. A two-photo cycle trains on two examples. Skipped FP16 updates add time and do not count toward cycles.
- Cycle zero establishes the baseline. The counter resets for each stage and whenever the lowest photo score beats its previous best at two decimal places. Equal scores and declines count toward the five-check limit. At the default 100-cycle interval, a best score of 89.41% at cycle 3,500 followed by five checks at or below 89.41% ends training at cycle 4,000. The report records a plateau, preserves the best checkpoint for evaluation and leaves the 90% milestone unreached.
- The four-step generator starts from fixed random noise. Both prompts use identical noise. The lab's pixel Composite Quality Index (CQI) scores full-size output against the corresponding RGB target, combining structure, color, edges, phase and sharpness. A score of 90 is a threshold on this index. It measures reproduction of familiar photos. Evaluate unfamiliar prompts separately on held-out examples.
- Each milestone uses unrounded scores and requires **every photo** to clear the threshold in the same check. The first recorded 43% and 90% observations have a preceding cycle in the trace. A miss stays unmeasured. A check at cycle zero measures initial performance.
- The best checkpoint maximizes the smaller score. The final sweep measures 1, 2, 4, 8 and 16 generation steps there. A separate four-step measurement changes the noise seed to expose fragile matches. These extra checks cannot change the four-step training milestones.
- Stage training time excludes scoring. Wall time includes scoring through the last training check. The **Time** column in **Check Results** includes the final sampling sweep and saving the images. Shared preparation has its own row. The chart shows stage training seconds. Total training time and cycle counts include any prior stage whose weights were reused.
- `summary.md` contains the stage results. `report.json` under `telemetry.fidelity` includes per-photo results, seed checks, crop hashes, resource measurements and the step sweep. `fidelity_trace.jsonl` contains the measurement history. The PNGs show each stage's best four-step images.
