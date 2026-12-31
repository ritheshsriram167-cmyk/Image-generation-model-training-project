# Comparing two training methods at 360p

## Running the pilot

The December 31 pilot led to a four-step AM2-PC generation default. This comparison keeps its original 16-step reference for continuity. See [Time to 90% fidelity](FIDELITY.md) for the results and the separate one-T4 experiment.

1. Use the updated project on both Kaggle and the local dashboard. Select GPU T4 ×2. Internet is needed to fetch uncached public model weights.
2. In **Datasets**, let the source finish scanning. Select a source with at least 10 distinct readable images, preferably 14 or more with enough detail for 640 × 360 crops.
3. Open **Test → 360p training comparison**. Choose the source, seed 42 and five minutes. Run the comparison. The existing lab pause and resume controls apply if a job is already active.
4. At two minutes both models pause, generate and score images, then continue from the same optimizer states to five minutes. The ten-minute option adds a third reading. Setup, downloads, warm-up and evaluation add wall time. With two GPUs running together, the five-minute training budget costs ten GPU-minutes plus overhead.
5. Download **Full Bundle**. It includes a Markdown summary, structured measurements, logs, contact sheets, and full-size generated JPEGs. It includes prompts and may contain generated copies of private subjects. Review before sharing. No original dataset files or weight tensors are included.
6. Download each model separately if needed. On Kaggle these are temporary files, outside the final project output. The lab retains the five newest diagnostic runs within the session. Download before ending it.

The optional command-line entry uses a dataset already scanned by the lab. Run it only when both GPUs are idle. The dashboard manages pausing other jobs automatically.

```sh
python -m src.train.system_test --preset prototypes --trial-source "/kaggle/input/datasets/starktony45/image-dataset/train2014" --trial-minutes 5 --trial-seed 42
```

## What changes between tests

| Test | First 48 seconds | Rest of training | Evaluation |
| --- | --- | --- | --- |
| 1, current loss | SC-HFR at 640 × 360 | Same spatial size and loss | 640 × 360 |
| 2, candidate | L3 dual-space at 384 × 216 | Same weights and optimizer, L3 at 640 × 360 | 640 × 360 |

The previous Kaggle diagnostic measured 131.0 images/s for L3 and 108.1 for SC-HFR in a short loss benchmark. The configuration used 256-pixel squares. It did not test 360p generation from fresh models. The old sampler scores compared solver output with an RK4 reference and cannot establish how well a model follows new prompts.

The idea is to spend part of the early budget on fewer image tokens. With an 8× VAE and 2 × 2 patches, the early grid contains 336 image tokens versus 920 at full size. Both use the lab's variable-grid rotary embeddings. Each resolution is encoded from the same crop. Sampling uses a 45 × 80 latent, with the transformer's internal patch padding removed before decoding.

Both start from the same randomly initialized DiT, verified by comparing parameter hashes. Neither reads the production checkpoint. Test 1 uses the default SC-HFR loss, adaptive timestep calibration, blur curriculum and periodic self-correction. Test 2 combines two changes, the L3 objective and the resolution schedule. A win would justify a separate fixed-resolution L3 experiment to isolate each contribution.

Both use one batch of ten per update, three caption lengths, 10% unconditional training, mixed precision, GPU AdamW, clipping, a short EMA ramp and a 25-update warm-up. The learning rate decays over the last 30% of the chosen training budget. These short-run settings are shared controls. A five-minute run and the five-minute point of a ten-minute run have different learning rate histories. Compare arms **within** the same run.

The launcher samples a bounded set of catalog entries, ignores exact duplicate RGB crops and prefers images that need no enlargement. The report lists how many training images needed upscaling. Sidecar text or available Hugging Face captions are used first, with Florence for missing labels. Text and VAE outputs are prepared once. Workers keep the tensors on their respective GPUs. If warm-up needs activation checkpointing, both workers use it. GPU use, power and CPU consumption are measured during training. Sampling power gives a rough energy estimate, not a billing measurement.

## Reading the evidence

- Compare the two columns for the **same time and step count**. Four, eight and sixteen AM2-PC steps use the same full-interval CFG 4 and rescale 0.5. Each step uses a batched conditional and unconditional prediction. Per-image times cover sampling and VAE decoding at batch two with text cached.
- The first ten prompts come from training. The final rows are fresh prompts, excluded from the training text tiers. All fresh rows use the same initial noise so prompt response is easier to see. The validation set uses up to four additional images and fixed noise at three times. With only ten usable images, validation error is unavailable.
- Higher SigLIP logits indicate a stronger measured image-text match. The margin subtracts the mean score of the other prompts in the same group. A faster match requires both new-prompt measures to reach Test 1 at 16 steps, positive baseline margin, lower measured latency and fewer steps. A training overrun above two seconds or missing paired scores prevents a comparison for affected readings.
- Inspect images at full resolution. In the JSON, low novel RGB spread can flag weak response to prompt changes. Very low nearest-training pixel error on 64 × 36 thumbnails can flag copying. Neither proves image quality. Individual training losses use different scales. GPU utilization below 100% can reflect useful synchronization or a bottleneck.
- For a second run, keep the seed and swap the GPUs. Then repeat with other seeds and a larger dataset before promoting any recipe. A fresh model trained on ten images can memorize examples and still fail on unfamiliar concepts. No automatic promotion happens.

### Files

`telemetry.prototypes` in `report.json` contains training traces, the paired readings, matched weights hash, crop hashes, prompts, and settings. For example, `p2_120_8_10.jpg` is Test 2 at 120 seconds with eight generation steps and the first novel prompt (zero-based row 10).

Separate SafeTensors files hold the final EMA DiT parameters. The `prototype` metadata field contains JSON with the model configuration, encoders, latent scale, output size and generation settings. These are experimental inference weights. They omit optimizer state and stay separate from the resumable project model.

## Research basis

The shared rectified-flow training path follows the framework studied by [Esser et al.](https://arxiv.org/abs/2403.03206). Early lower-resolution learning is motivated by research into [progressive generation](https://arxiv.org/abs/2405.14822). This pilot changes resolution on a single transformer and performs no teacher distillation. The two lab losses, 48-second switch and ranking rule are experimental choices. Prompt evaluation uses [SigLIP](https://arxiv.org/abs/2303.15343) as a proxy for alignment.
