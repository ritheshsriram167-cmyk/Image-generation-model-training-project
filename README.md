# Image Training Lab

Train a 256 × 256 text-to-image model on two Kaggle T4s. The denoising transformer starts from random weights by default. The captioner, text encoder, VAE and scoring networks are frozen. The launcher checks for Kaggle before importing model libraries. No pretrained weights or training data are in this repository.

## Launch the webpage from one Kaggle cell

1. Publish the **updated** files at the root of your GitHub repository. Open [Kaggle_Web_Launcher.ipynb](Kaggle_Web_Launcher.ipynb) in Kaggle or paste [START_KAGGLE.py](START_KAGGLE.py) into one Kaggle cell. Those two launchers contain identical code.
2. Select **GPU T4 x2**, enable Internet and attach data with **Add Input**. The existing GitHub URL is filled in. Change `REPO` if using a different repository. For private code, set `PRIVATE_GITHUB = True` and attach a read-only `GITHUB_TOKEN` secret.
3. Leave `DATASET_PATH = ""` for automatic discovery. To preselect a path, set `DATASET_PATH = "/kaggle/input/my-images"`. A list of multiple paths or ZIPs also works. Set `PROFILE` to `"full"` for normal training, `"lean"` for more offloading, or `"smoke"` for a 50-step check. To shorten training independently of image count, set `TRAIN_STEPS = 500` or another positive target. This is the total target including prior steps on resume. An override caps warmup at 10% of that target, with a one-step minimum. Running this cell starts the web server. No captioning or training starts automatically.
4. Run only this cell. Remove earlier file-listing loops from the notebook, including any template cell that walks `/kaggle/input` and prints every filename. One panel updates in place during setup. Click **Open Image Training Lab** after the private tunnel registers. Keep the cell running and the link private. Anyone with the complete URL can control the lab. Clear the output before sharing the notebook.
5. **Datasets** opens first. The background scanner counts supported files and sums image bytes for each source. ZIP entries use their original byte counts before ZIP compression. Select one or more cards. Use **Rescan inputs** after attaching a new dataset or **Add a mounted folder, ZIP or Hugging Face dataset** to supply a subfolder or remote ID. Avoid selecting a folder together with one of its children.
6. Select **Image count** and type `10000`, use **10%** or **20%**, enter another whole percentage or choose **All**. The initial suggestion is up to 10,000 candidates for full and lean profiles, or 200 for smoke and overfit. The explicit web choice overrides the suggested count. Percentages round down across the selected sources combined. The estimate marked ≈ becomes the actual source byte count on **Confirm selection**. This figure excludes generated crops, models and scratch caches.
7. Click **Start captioning & encoding**. Only the selected candidates enter cleaning. Verify accepted, rejected, training and validation counts and inspect the sample caption pairs. Then click **Continue to training** and **Start training**. Changing the sample requires another confirmation. Equivalent confirmed work can resume within a session.

The panel shows a moving bar during setup and discovery because the number of images is unknown. It reports the image count as the index grows, then switches to measured counts for preparation and optimizer updates. The scanner starts on the first authenticated dataset request. Specifying folders limits initial discovery to those paths. **Rescan inputs** explicitly includes all mounts. The notebook uses a small status response so it does not need to load images, logs or training history to draw the progress bar.

The quiet web launcher checks the trusted GitHub repository's `main` branch every 10 seconds while the session runs. A slow network request can delay a check. If scanning, confirming, preparing, training or generating is in progress, deployment waits. A restart replaces the displayed link. The running cell stays fixed. The launcher tries the previous revision if a new server fails before answering the local API. Only use this with a repository you trust to execute code in the notebook.

The seed in `data.sample_seed` selects unique positions uniformly from the combined inventory. A 10,000-image selection caps preparation at 10,000 candidates. With no rejections and the default 5% validation split, 9,500 images train the denoiser and 500 measure validation loss. Rejected files are not replaced. This selection limits the number of distinct source images. The optimization step count is independent, so reduce `train.steps` for short experiments and inspect validation loss for overfitting.

Scanning mounted files reads metadata and ZIP directories without decoding images. Adding a Hugging Face ID can cache its **entire source split** in temporary storage to compute totals. Use mounted images for the smallest download footprint. File counts are preliminary until content validation runs. Rescan after input changes and increment `data.revision` for replacements that keep the same names, timestamps and sizes.

## Alternative sequential notebook

1. Put the contents of this project at the root of a GitHub repository. Keep `run.py`, `configs`, `web` and `src` together. A public code repository is simplest. Keep images, credentials and private links out of Git.
2. Import [Kaggle_Training.ipynb](Kaggle_Training.ipynb) into a new Kaggle notebook. Select **GPU T4 x2**, switch on Internet and use **Add Input** to attach the image collections. Check your remaining GPU time.
3. Check `REPO` in the first code cell. For a private GitHub repository enable a read-only `GITHUB_TOKEN` in Kaggle Secrets and set `PRIVATE_GITHUB = True`. Run the cells in order. Leave `PROFILE = "smoke"` for the first pass. Pick the listed folder numbers under `SELECTED`. Set `SELECTED = []` for Hugging Face only and enter IDs under `EXTRA`.
4. Review up to 50 random caption pairs. Run the last cell to train. With a fresh smoke run, expect up to 200 candidate files, 50 successful optimizer updates, a checkpoint in temporary storage, sample images and **/kaggle/working/image-lab.safetensors**. A short run checks the software. Expect low quality after 50 updates.
5. Run the profile and subsequent cells again with `overfit` and then `full`. Save the wanted model as Kaggle output before releasing the session. Each profile or dataset writes the same output filename, replacing the previous export. Save a copy before switching if you need it.

The notebook displays images inline. Clear cell outputs and private links before sharing. The repository does not create separate preview files in Kaggle Output.

## Direct notebook commands

In a Kaggle notebook, replace the repository URL. Clone into scratch so the code stays out of Output.

```python
!mkdir -p /kaggle/temp
!git clone --depth 1 https://github.com/OWNER/REPO.git /kaggle/temp/image-training-lab
%cd /kaggle/temp/image-training-lab
!python -m pip install --no-cache-dir -r requirements.txt
!python run.py check
!python run.py list
```

Copy the exact paths from the list. The following single command finishes preparation before it starts distributed training. Repeat `--dataset` to combine sources. Quote paths that contain spaces.

```python
!python run.py all --profile smoke --dataset "/kaggle/input/your-images"
```

For a full run replace `smoke` with `full`. To pause for inspection, use `prepare` and then `train` in place of `all`, keeping all flags identical. Do not wrap these commands in torchrun. The launcher starts the two workers. Keep one controller running per session.

### Web interface

Set `WEB = True` in the notebook or run the following cell in the project directory.

```python
!python run.py ui --profile smoke --tunnel
```

Open the printed private URL. The access token moves into an HttpOnly cookie. Leave the cell running. Confirm a sample in **Datasets**, start captioning and encoding, review the captions, then use **Training → Start training**. Stop finishes the current update and saves. **Test Model** becomes available after the first checkpoint. Live requests run on worker zero between updates. Idle requests use a separate process. Logs and charts survive a browser refresh within the session. To preselect a source when launching directly, append `--dataset "/kaggle/input/my-images"`. Repeat the flag to preselect multiple sources.

`python run.py` serves the full profile on notebook loopback only. The optional `--tunnel` flag starts a [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) using a SHA-256 checked Linux binary from the [official release](https://github.com/cloudflare/cloudflared/releases/latest). Treat the URL as a password. The tunnel carries preview content and controls. Use it only if allowed for your environment. A tunnel may be blocked or may time out on long generations. The notebook workflow needs no tunnel.

## Storage and restart behavior

| Location | Contents |
| --- | --- |
| `/kaggle/input` | Original read-only mounts, including folders and ZIPs |
| `/kaggle/temp/image-training-lab` | Git clone |
| `/kaggle/temp/image-lab` | Download caches, temporary HF data, normalized images, SQLite index, captions, binary shards, previews, logs, metrics, queues and last three training checkpoints per run |
| `/kaggle/working/image-lab.safetensors` | One inference-ready EMA denoiser with architecture, model IDs, token length, profile and step in the metadata |

Only the EMA export goes into Output. The application leaves unrelated existing files alone. The default model is about 152 MiB in FP32. Allow space for checkpoints of about 610 MiB each plus one in progress. Scratch also holds pretrained weights and compressed image crops. Hugging Face datasets may require substantially more space because the source split is cached. `data.limit` caps candidates after loading the split. Mounted folders are the most predictable choice.

[Kaggle's notebook guide](https://www.kaggle.com/docs/notebooks) describes a 12-hour GPU session limit and temporary scratch space. [GPU quota guidance](https://www.kaggle.com/docs/efficient-gpu-usage) describes a variable weekly allowance. Always check the live limits and storage in your session. Set `train.max_minutes` to a conservative **training-only** budget after allowing for preparation, evaluation and saving. Zero disables the timer. The disk reserve is a guard between batches, not a guarantee that a large download will fit.

- **Process interruption, same session.** Rerun the same command, profile and selections. The index resumes committed cleaning and caption batches. Completed shards are checked and reused. Incomplete batches may repeat. The trainer resumes its newest readable checkpoint, including optimizer, scaler, EMA, successful steps and attempted batches. Data order, caption dropout, noise and times use deterministic seeds. A hard kill loses work since the last save. CUDA arithmetic can still vary.
- **New Kaggle session.** Scratch disappears. Reattach the inputs and prepare again. With temporary-only data, previous captions and latents cannot be recovered after scratch deletion. The exported model is sufficient for sampling and a new optimizer run. Attach the saved Kaggle output as an input and set `train.init_weights` to the mounted model path. This resets step and optimizer. A matching full checkpoint takes precedence.
- **Optional full training resume across sessions.** Set `train.private_repo` to a private Hugging Face model ID such as `owner/lab-checkpoints`. Enable a write-capable `HF_TOKEN` in Kaggle Secrets. The lab creates or verifies a private repository, uploads the latest full checkpoint after saves, and fetches it when local checkpoints are absent. This sends model and optimizer state, configuration and a data fingerprint. No training images, captions, token shards or dataset caches are uploaded. Leave it null to disable uploads. Reuse the same paths, profile, experiment, config and image content. A fingerprint mismatch blocks accidental continuation. Remote history can accumulate large files.
- **New experiment.** Change `train.experiment` when changing optimization, batch or split settings. Increment `data.revision` when replacing a source at the same path. This avoids reusing stale work. In-place mutations during preparation are unsupported.

## Data and training

All settings live in [configs/lab.yaml](configs/lab.yaml). A profile overrides only the named values. Defaults keep Kaggle's matched PyTorch and torchvision CUDA wheels. `check` verifies library imports, CUDA, NCCL, two GPUs and free disk before loading any weights. Use a fresh Kaggle image with PyTorch 2.6 or newer. The dependency pins are target versions, not a tested Kaggle lockfile.

| Profile | What runs |
| --- | --- |
| smoke | First 200 candidate images, 50 steps, 10 sampling steps, no KID |
| overfit | First 200 candidates, train on 100 accepted examples with augmentation and caption dropout disabled. Requires at least 101 accepted images. Uses training captions for samples. |
| full | All images, 30,000 optimizer steps, 8 images per GPU × 2 GPUs × 4 accumulation steps |
| lean | Full training with CPU AdamW, CPU T5 and CPU EMA, 4 images per GPU, 8 accumulation steps and smaller preparation batches |

The first-200 cap in the table applies to the sequential CLI. In the web interface the confirmed count wins. The overfit profile always trains on exactly 100 accepted examples and holds out the rest. Selection and run directories are independent for web and sequential jobs.

### Performance on two T4s

Use the **full** profile for throughput. Keep the cell running and open **Datasets** to check detected CPU capacity, average cores used by the preparation process, GPU utilization and throughput by stage. CPU utilization is process CPU time divided by elapsed time. GPU utilization is sampled every five seconds. The stage averages include model startup and cache checks. The progress bars show how many items were processed, including rejections.

| Setting in `configs/lab.yaml` | Default | Behavior |
| --- | --- | --- |
| `performance.clean_workers` | 0 | Auto-detect CPU affinity and container quota. Four available cores give four cleaning workers. Automatic mode caps at eight. Set a smaller number to reduce peak RAM. |
| `performance.prep_gpus` | 2 | Run one Florence replica per available GPU, release both, then do the same for VAE encoding. Set to 1 to limit preparation to GPU 0. Training still follows `train.gpus`. |
| `data.caption_batch`, `data.vae_batch` | 8, 16 | Starting images per GPU in the full profile. Each GPU can reduce its own batch after a CUDA memory error. |
| `performance.prefetch` | 2 | Queue CPU microbatches ahead of training on each rank. Use 0 for synchronous reads. |
| `performance.shard_cache_mb` | 256 | Target memory budget per rank for mapped shards, with a minimum of one shard and a maximum of 512. |

The mounted filesystem can limit scanning and cleaning. These stages use the CPU, so idle GPUs are expected. Cleaning checks duplicates in input order and commits up to 64 images together. Preparation reads caption pairs in shards and preloads upcoming crops. During training, pinned transfers and CPU EMA updates overlap other work where possible. Checkpoints and evaluation wait for the latest EMA. The **lean** profile can help with VRAM pressure at the cost of extra CPU work.

### Memory controls and recovery

- `train.ema_cpu` stages weights in reusable pinned host buffers on GPU training runs. `train.optimizer_cpu` keeps AdamW master weights, moments and updates on CPU. Each worker unscales and clips the synchronized GPU gradients first. CPU optimizer offload trades throughput and host RAM for GPU memory. It is enabled in lean mode. Both profiles retain the same effective batch of 64 for full training.
- `train.text_cpu` runs the frozen text encoder on CPU. `train.text_cache_mb` bounds cached embedding tensor bytes per worker. A zero budget disables caching. Only non-padding positions are encoded up to the longest prompt in a batch. The cache lives in RAM and resets on restart.
- Florence uses the [detailed caption task](https://huggingface.co/florence-community/Florence-2-base) and retries a poor result once with the concise caption task. Change `data.caption_beams` or `data.retry_captions` to tune this. Florence and VAE preparation automatically reduce the image batch after CUDA out-of-memory errors. A single image that still exceeds memory stops the job with a resume message.
- Training shows peak PyTorch tensor memory per GPU in GiB and average images per second since the current start, including time spent evaluating and saving. Training never silently changes the optimization batch. If it exceeds memory, try lean mode or reduce the batch and increase accumulation.
- [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) must be reachable from the notebook. The launcher verifies the [pinned cloudflared binary](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.2) before executing it and attempts up to three connections. It never exposes an unauthenticated session. If the notebook network blocks the tunnel, use the sequential notebook.

Choose a single coherent subject or style first. The loader recursively scans JPEG, PNG, WebP, BMP, TIFF, GIF and AVIF files and images inside ZIPs. It reads archive members directly. Animated formats use the first frame. Add absolute paths under `/kaggle/input` or use `owner/dataset` for a Hugging Face dataset with a standard image feature. Adjust `data.hf_split` and `data.hf_column` for non-default names. A private dataset needs an enabled read token. Arbitrary tabular schemas, nested archives, video and dataset scripts are outside this loader.

1. Normalize orientation, convert to RGB, center crop and resize. Reject unreadable, tiny, oversized and extreme-aspect images. Filter duplicates using a 64-bit difference hash plus a color thumbnail. Similarity filtering is heuristic. Inspect counts before a long run.
2. [Florence-2](https://huggingface.co/florence-community/Florence-2-base) captions each cleaned image using its detailed task. Empty and repetitive outputs are rejected. The captioner is released before encoding.
3. [T5-small](https://huggingface.co/google-t5/t5-small) converts detailed and short captions into **binary int32 token IDs**, padded or truncated to 77 positions. Training uses these IDs directly. [The frozen VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) encodes each image to a 4 × 32 × 32 latent with its configured scaling factor. Shards hold FP16 latents, IDs and flip eligibility. Count and shape checks gate readiness.
4. Preparation exits before two DDP workers start. A randomly initialized 39,818,000-parameter DiT learns rectified flow from noise to image latents. It uses cross-attention, logit-normal timesteps, PyTorch SDPA with Flash SDP disabled, FP16 gradient scaling, activation checkpointing, AdamW, warmup, cosine decay and gradient clipping. Frozen T5 runs in FP32. EMA lives on CPU between evaluations by default. The VAE and scorers return to CPU after use.
5. Caption dropout enables classifier-free guidance. Short captions improve coverage of concise requests. Flip augmentation skips obvious direction, lettering and number cues. Set `flip_prob` to zero for typography, diagrams and direction-sensitive content. Captions can miss visible text.

## Measuring quality

A single accuracy percentage would be misleading. Compare the same prompts and seeds on every run. Set domain-specific `eval.prompts` before starting. Review the 100-image learning check before committing to a long run. Underfitting or wrong captions deserve investigation even if training loss falls.

| Measure | Interpretation |
| --- | --- |
| Training loss | Velocity prediction MSE, averaged over both GPUs and accumulation |
| Validation loss | EMA velocity MSE on a fixed held-out subset with the same noise and times |
| [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) | Mean sigmoid of matched image–prompt logits. Higher means stronger model-estimated matching for those prompts. |
| KID | Unbiased polynomial MMD on torchvision Inception-v3 features for held-out real images and generations from their captions. Lower is usually better. Small samples are noisy and may give negative estimates. Compare only with this implementation and the same settings. |

By default validation, fixed samples and prompt scoring run every 500 steps and at normal completion. KID runs at checkpoint multiples of 2,500 with up to 100 held-out images. The first KID run fetches torchvision weights on Kaggle. Zero disables it. Optional scoring failures appear in logs. Historical scores stay visible until replaced. Graceful stops prioritize saving and skip evaluation. A checkpoint is saved before evaluation so a scoring or decoding failure does not discard training progress.

## Use the exported model

Run from the project in a two-T4 Kaggle session. Point `--weights` at the current export or an attached earlier model. The frozen T5 and VAE IDs are embedded in the export and fetched into scratch when needed.

```python
!python run.py sample --weights /kaggle/working/image-lab.safetensors --prompt "a mountain lake at sunset" --steps 30 --guidance 4 --seed 42
from IPython.display import Image, display
display(Image(filename="/kaggle/temp/image-lab/sample.png"))
```

Compare guidance values around 2–5 and 20–50 steps with a fixed seed. Changing one setting per experiment makes comparisons easier. The raw DiT needs the sampler in this repository.

## Checks and troubleshooting

- Run `python -m pytest -q` in an environment with the dependencies already installed. Tests use temporary synthetic images, stand-in encoders and a tiny DiT. The two-process test uses CPU Gloo. The page test runs when Chrome is present. Tests do not request pretrained weights.
- If memory runs out, lower `caption_batch` or `vae_batch` for preparation. Try `lean` for training. Lower `train.batch` and raise `accumulate` together to preserve the effective batch. Choose a new experiment after changing training settings.
- Check data paths with `list`. Check rejection reasons in the manifest. A source with fewer than two usable images cannot support a holdout.
- If startup fails, check Internet, available quotas, GPU selection and the exact package import error. Relaunch in a fresh notebook image if you previously replaced the CUDA wheels.
- When a controller is forcibly killed, confirm the previous GPU processes have exited before relaunching. For a normal stop use the UI Stop button or interrupt the foreground command once and wait for the save.
