# Image Training Lab implementation and acceptance brief

Build a GitHub-ready, Kaggle-only training application. The operator supplies unlabeled image datasets through Add Input or a Hugging Face ID. Keep installation, downloads and model execution inside Kaggle. The developer machine may use existing packages for isolated synthetic tests. Provide one configuration file, an importable notebook, a sequential CLI and the existing light blue web application.

## Storage contract

- Mounts under /kaggle/input are read-only. Clone the project under /kaggle/temp. Redirect dependency, model, image and dataset caches, previews, logs, metrics, generated images, queues and resumable training snapshots to scratch.
- Write one atomic EMA safetensors export to /kaggle/working, including model architecture, source model IDs and token length as metadata. Preserve unrelated user files.
- Reuse verified local work after interruptions. State clearly that deleted scratch cannot be resumed. Allow initialization from an attached EMA export and opt-in private checkpoint sync for full optimizer recovery. Never sync training data. Use Kaggle Secrets for credentials.

## Required sequence

1. Check GPU count, CUDA imports, free disk and remaining session budget. Discover mounted image folders, subfolders and ZIPs. Accept multiple selections and compatible Hugging Face image columns. Preserve a stable input order.
2. Correct orientation and color, reject unusable images and near duplicates, resize and center crop to 256. Track each rejection reason. Caption only clean images with frozen Florence-2-base in detailed mode. Detect empty and repetitive text. Save progress and release the captioner.
3. Encode full and shortened text with google-t5/t5-small into binary integer token IDs, max length 77. Encode image latents with stabilityai/sd-vae-ft-mse using its configured scale. Verify aligned shapes, finite values, counts and shard presence before declaring readiness. Display up to 50 random image-caption pairs.
4. Start two T4 workers only after preparation exits. Train a new DiT with 2 × 2 patches, width 384, depth 12, six heads, timestep conditioning and text cross-attention. Report the actual parameter count. Use rectified flow, logit-normal times, DDP, FP16 scaling, SDPA, accumulation, checkpointed activations, clipped gradients, AdamW and a warmed-up learning rate. Offload EMA by default and support CPU T5. Keep all pretrained components frozen.
5. Use a seeded holdout, caption dropout, short-text mixing and conservative flips. Save full training state every 500 updates and on controlled stop. Keep three recent snapshots per run. Sample with EMA and classifier-free guidance. Support configurable sampling steps, guidance and seed. Report validation MSE, fixed-prompt SigLIP and occasional KID with explicit sample counts. Preserve failures and missing scores honestly.

## Operator experience

Supply an importable one-cell Kaggle web launcher. The cell clones the GitHub project to scratch, accepts optional preselected paths, checks the environment and opens an authenticated temporary web tunnel. Display its private URL after registration. Do not start training or captioning when launching the webpage.

On the Datasets page, scan mounted image folders and ZIP directories in the background. Report source counts and bytes, selected totals, and the size of the proposed subset. Support a refresh, manual input paths, whole percentages, absolute counts such as 10,000 and an all-images option. Sample uniformly without replacement using a repeatable seed. Require separate confirmation and preparation actions. Bind both workers, caches, checkpoints and readiness checks to the same confirmed subset. Report how many images survive cleaning and how many remain for training after the validation split. Reject stale or overlapping selections.

Retry invalid captions once. Reduce caption and VAE batches on GPU memory errors. Include optional CPU AdamW, CPU T5 with bounded caching, staged EMA transfers, real memory readings and throughput. Verify optimizer equivalence and recovery, profile settings, input selection and frontend controls with offline tests. Record any untested GPU or network paths.

Retain the Training, Datasets and Test Model pages and API field names. Show counts, stage progress, time estimates where measurable, free space, resource use, sample pairs, metrics and logs. Enforce readiness on both client and server. Invalidate the start button when selection changes. Serialize GPU jobs, queue live requests at update boundaries and allow testing after a stop. Bind to loopback by default and offer an explicit authenticated temporary tunnel. Avoid demo data in live views.

## Acceptance

- Test cleaning, invalid captions, partial preparation recovery, shard repair, selection gates, token-based access, log cursors and page state offline. Verify training and sampling math on a small network. Test restart and output isolation.
- On Kaggle, run a smoke profile over 200 input candidates for 50 successful updates, verify the checkpoint, export and real decoded samples, then test graceful restart. Validate both GPU processes and memory consumption.
- Run a separate 100-example learning check. Inspect captions, memorization and held-out loss before a full experiment. Log changes and use fixed comparisons. Never claim a guaranteed accuracy gain or GPU test without evidence.
