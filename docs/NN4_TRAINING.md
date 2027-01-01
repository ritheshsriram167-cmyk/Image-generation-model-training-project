# NN4 full-dataset training

Choose **Create New Project** for fresh NN4 weights. Check the active architecture on the Training tab before starting. Existing projects load their original model configuration and keep their checkpoints. If the lab restores an older project on launch, it stays active until you switch.

## Selection and budget

**All images** includes every scanned row by default. Under **Percentage**, each selected dataset contributes its own random sample. A 10% selection on 1,000 and 200 images draws 100 and 20 respectively. Rounding distributes remaining slots to the largest fractional shares and keeps at least one image per nonempty source in a multi-source percentage selection. Explicit minimums and caps still apply. Confirmation stores the seed, dataset versions and quotas. Reconfirm an old percentage plan to use this rule. Image-count selections use the existing count policy.

Filtering, duplicate removal and the validation split happen after selection. A cycle is a pass through the resulting shuffled training rows. Each GPU receives different positions in that shuffle. The initial number of optimizer updates is the ceiling of training rows times cycles divided by the effective batch. For 10,000 training rows, 150 cycles and two GPUs processing four images each with accumulation of one, that is 1,500,000 image presentations and 187,500 updates. A full last batch can slightly exceed the target. Use the measured images per second and ETA once training has started to judge the cost. A run of this size may need multiple Kaggle sessions.

## Model and schedule

The default NN4 U-MemDiT has 20 blocks, width 768, 12 heads, 24 memory slots and 200,482,630 trainable parameters. The 640 × 360 crop produces a 45 × 80 latent. The network pads the odd dimension internally and crops its output back. Captioning and encoding see the same crop. The trainer uses FP16 on CUDA, gradient checkpointing and automatic per-GPU batch selection. Both GPUs use the smaller viable batch. One backward call combines all losses in each microbatch. Gradient accumulation defaults to one.

AdamW warms up to 0.0001 over 5% of the planned updates rounded up, capped at 1,000 steps, then holds until 70% progress and decays to 0.000001. Validation defaults to every five passes. The finite schedule uses the training split and effective batch size. The [warmup-stable-decay analysis](https://arxiv.org/abs/2410.05192) concerns language models. These image-training settings are a starting choice.

## Caption differences

The normal SC-HFR objective still trains on every image. Within each GPU microbatch, T5 vectors identify mutually closest nonempty captions with cosine similarity between 0.70 and 0.99999, excluding near duplicates. Each pair shares a timestep and noise so the noise cancels in the difference between target velocities. A smooth L1 penalty on the predicted versus target velocity differences emphasizes noisier inputs. It uses the existing predictions. Unmatched examples retain their normal draws. With one example per GPU there are no pairs.

This is an experimental design inspired by [research on text-image alignment](https://arxiv.org/abs/2503.08250). It cannot assume that a hat is the only difference between two unrelated photos. Accurate captions and matched scenes help. Use held-out prompt pairs with identical seeds, for example “a person wearing a red hat” and “the same person with a bare head”, to evaluate attribute control. Compare prompt alignment and validation metrics as well as throughput. The Training panel reports the number of paired images in the last logged GPU 0 update. Set train.caption_delta_weight to zero before creating a new run for an unpaired baseline. Changing a checkpoint's training objective can prevent exact resume.

## Evidence from the supplied Kaggle reports

| Report | Observation | Interpretation |
|---|---|---|
| 030831-a4d3 | Session reserve interrupted the run during NN2. | No NN4 comparison was completed. |
| 085859-86ec | NN4 at 30.81M parameters reached 90.95% mean and 86.87% minimum pixel CQI on five photos. The ten-photo stage was stopped manually after 65 cycles. | These are training-image reconstruction scores. |
| 123937-bbf6 | In the ten-minute NN1 comparison, 1× completed 1,630 updates and 10× completed 271. | Single backward is the production default. This comparison did not benchmark the 200M model. |

The 150-pass budget, 200M size and 0.05 pairing weight have not been established as optimal. An arena cycle used the entire small photo set. Dividing its cycle count by the number of photos would underestimate how many times the model saw each one.
