# Image Training Lab v2

The lab trains with **Fixed SC-HFR** at the selected project resolution. The configuration key is `train.loss_type: sc_hfr_latent`. The training page and new projects use this method automatically.

On one or two T4s, open **Test → Fixed SC-HFR · Time to 90%**. The [fidelity guide](docs/FIDELITY.md) covers the one- and two-photo stages, the five-check stop rule, manual advance and four-step scoring. Test weights stay separate from project models.

See the [training research review](docs/RESEARCH_CHANGES.md) for scheduling and checkpoint compatibility and the [schedule forecast script](research_schedule.py) for a training time estimate.

The lab trains a text-conditioned diffusion transformer from scratch. New projects default to NN4 U-MemDiT (about 200.5M parameters), 640 × 360 pixels and 150 passes over the training split. Other selectable sizes are square. Existing projects retain their saved model and frame geometry. See the [NN4 training guide](docs/NN4_TRAINING.md) for the selection rules, update budget and experimental caption pairing. The pipeline uses frozen Florence-2 captions, T5-small embeddings, SD-VAE latents, SigLIP prompt scores and Inception KID. Use the dashboard or the same controller in headless mode. The tiny CPU profile uses stand-ins.

If you previously prepared three caption tiers with `dual_florence_pass: true`, prepare the dataset again to replace potentially mixed caption levels. New preparations use a separate cache key for this mode.

**Start with a fresh scratch directory for this revision.** Preparation schema 2 includes the source inventory, selection and a checksum ledger. See [verification, migration and rollback](docs/VERIFICATION.md) before opening existing runs. [Performance](PERFORMANCE.md) gives measured CPU results, schedule options and the outstanding two-T4 tests. [Architecture](ARCHITECTURE.md) describes the files, API and recovery rules.

## Offline checks

Use Python 3.11+ with PyTorch and the project dependencies available. Tests were run with Python 3.12 on Windows. Run these commands from the v2 directory. This example creates a separate, disposable lab and uses only synthetic data.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:LAB_TEST_ROOT = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
python -c "import os,yaml,pathlib,benchmark; from src.config import load_config; p=pathlib.Path(os.environ['LAB_TEST_ROOT']); c=load_config(tiny=True); c['storage'].update(scratch_dir=str(p),backup='none'); benchmark._generate_synthetic_images(p/'inputs'/'demo',16,64); (p/'test.yaml').write_text(yaml.safe_dump(c))"
python run.py --tiny --config "$env:LAB_TEST_ROOT/test.yaml" --headless --dataset "$env:LAB_TEST_ROOT/inputs/demo"
python benchmark.py --tiny --scratch "$env:LAB_TEST_ROOT"
python -m pytest -q -p no:cacheprovider tests --tb=short
```

For a local UI run `python run.py --tiny --config "$env:LAB_TEST_ROOT/test.yaml"`. Open the printed loopback link privately. Stop the server before starting a second controller. Keep the token out of logs shared with others. Confirm a subset in Datasets, then prepare and train. Refresh restores the confirmed controls. The CLI reuses the matching confirmed plan. If a selection conflicts, confirm the intended version again or use a fresh root.

## Kaggle launcher

The intended accelerator is T4 ×2. Use a clean session with the v2 source directory under `/kaggle/temp/image-training-lab-v2` and inputs under `/kaggle/input`. Use a separate environment from the offline example. Only enable network access, downloads, uploads or a tunnel with authorization. Keep Kaggle's matching PyTorch and torchvision wheels.

```bash
cd /kaggle/temp/image-training-lab-v2
python -m pip install --no-cache-dir -r requirements.txt
LAB_V2_GPU_COUNT=2 python -u tests/gpu_check.py
```

The smoke script bootstraps its project root without PYTHONPATH. It requires the device count, a common finite smoke batch with 10% memory headroom, helper inference and the requested multi-GPU NCCL reduction. A single-device check uses `LAB_V2_GPU_COUNT=1`. This setting controls the check only. Production training uses all visible devices. Confirm full-workload memory separately.

[START_KAGGLE.py](START_KAGGLE.py) and the [one-cell notebook](Kaggle_Web_Launcher.ipynb) use the same launcher. They fetch the configured repository’s `main` branch, install dependencies and start the lab. Use `LAB_REPO_URL` to select a different trusted repository. The default connection uses the local Jupyter bridge. When updating the Secrets reader, update both the notebook cell and the repository it fetches. The startup log shows the checkout revision and warns if the new reader is missing.

```bash
python run.py --headless --config configs/default.yaml --dataset /kaggle/input/your-images
python run.py --compare-beams --bench-ngram
```

Local inputs must be inside `data.input_root` or the scratch data directory. You may also supply a supported Hugging Face dataset ID. Repeat `--dataset` for multiple inputs. The beam check reports its actual sample size and crop source.

## Hugging Face checkpoint storage

Connect a private model repository with a write token in **Projects & HF Hub**, or supply `HF_TOKEN` and optionally `HF_REPO_ID` at launch. The Kaggle launcher reads secrets once per session. Reconnecting uses the cached credentials. Enable `ENABLE_NOTIFICATION_SECRETS` in the launcher to include optional alert credentials.

When no token is available in the environment, the launcher requests `HF_TOKEN` once before the other Kaggle labels. It checks `HF_REPO_ID` next. A missing, denied or interrupted lookup is shown in **Projects & HF Hub**. Enter the token there or attach it before the next launcher run. **Scan HF Projects** refreshes the repository using the current connection and does not repeat the token lookup.

Choose **Open** or **Open details** to inspect the latest saved step, training cycle, data position, stop reason when recorded, available checkpoints, final exports and recent training log. The storage check is read-only. It reports retired objects still present and shows when a check could not be completed. **Refresh details** repeats the inspection without restoring model weights. An interrupted session may have no recorded stop reason.

Each project keeps the newest **three checkpoint versions** by default (`storage.hf_keep_versions`). Uploads and startup retention scans remove retired paths under `project-<id>/models/` and permanently purge their unused large-file objects. **This deletion is irreversible.** The lab retains final exports, progress, logs, specs, calibration, and graphs.

To clean previously retired weights even when only three checkpoints are visible, choose **Reclaim HF storage**. This scans all lab projects on the connected private repository without changing local files. **Clean HF + local** also applies the configured local retention policy.

The cleanup checks live branches, tags, pull requests and conversion refs before requesting [permanent large-file deletion](https://huggingface.co/docs/huggingface_hub/v0.36.0/en/package_reference/hf_api#huggingface_hub.HfApi.permanently_delete_lfs_files). An object shared with a live file stays in storage. The retention log reports the total size of objects confirmed absent after deletion. This can differ from the account quota change. [Hugging Face storage accounting](https://huggingface.co/docs/hub/storage-limits) includes other repositories and references. If the log reports incomplete verification, check the token permissions and run **Reclaim HF storage** again after any other repository writers have finished.

## Storage, Random Subsets & Lab Timer and Recovery

On Kaggle, prepared datasets, caches, logs and temporary recovery checkpoints stay under `/kaggle/temp`. The **Datasets** tab defaults to fresh random sampling on every confirm (`random_each_time: true`), so selecting `10%` pulls a brand-new random 10% uniformly across the entire dataset (never the first 10%). **SC-HFR Latent** (`sc_hfr_latent`) adds the hierarchical multi-scale Sobel/Laplacian/progressive-FFT/FP32-SSIM loss, coarse-to-fine curriculum, reflective self-correction pass, and calibrated 16-bin timestep weighting.

Training has no local time limit by default (`session.max_hours: 0`, `SESSION_MAX_HOURS = 0.0`). Kaggle may still terminate the session. Replace older launcher cells that force a three-hour budget. To plan a pause, set a positive launcher hour limit or provide `session.remaining_seconds`. Set `SESSION_MAX_HOURS = None` to use the project hour limit. The budget starts at backend startup and includes preparation. The lab reserves at least 15 minutes by default for saving and handoff. The dashboard counts down to the pause. Keep a verified backup outside temporary storage before leaving a run unattended.

A timed pause or graceful backend shutdown during training can resume at the next startup with the same project, saved lab state, confirmed selection, prepared data and compatible checkpoint. Manual stops stay stopped. For older runs, choose **Resume training** with the original selection. A new Kaggle session may require restoring the project checkpoint and preparing the identical subset again. Selecting a new random subset changes the data.

The trainer uses one worker per visible GPU. It retries transient worker failures within `server.max_worker_restarts` (default 3). The GPUs share the smaller safe batch size. When the probe cannot fit the EMA weights alongside training, the trainer retries sizing with EMA on CPU. The lean profile explicitly offloads the optimizer too. Preserve the same optimizer and GPU count when resuming.

Copy [the full YAML](configs/default.yaml) before tuning. Set `session.remaining_seconds` to the budget left after environment setup. A null value starts the configured timer at runtime setup.

Outside Kaggle, give each deployment a private `storage.scratch_dir`. The following backup settings apply.

* `none` disables uploads. Tiny mode maps `auto` to `none`.
* `working` uses `storage.output_dir` or the default output directory.
* `hf` requires the private data and model repository IDs plus HF_TOKEN. `kaggle` requires KAGGLE_API_TOKEN or the username and key pair. Supply credentials using the environment or Kaggle Secrets.
* `auto` selects a configured destination independently for data and model, preferring HF, then Kaggle, then working. Failure keeps pending work at the original destination. Retry using the dashboard. A completed training run alone does not guarantee a durable upload.
* For a fresh recovery set `storage.restore_run_id` to the exact data run ID. Retain the original helper revisions, training recipe, input paths and the original output destination. Stop if verification or source identity fails. See the [recovery guide](docs/VERIFICATION.md).
