# Image Training Lab v2

See the [training research review](docs/RESEARCH_CHANGES.md) for the corrected L3 and L6 formulas, schedule changes, checkpoint compatibility and [schedule forecast script](research_schedule.py). The new loss revisions require a separate training run when an existing checkpoint uses an earlier recipe.

The lab trains a text-conditioned diffusion transformer from scratch. The default is 256 × 256. Each project uses a fixed square size of 128, 192, 256, 320, 360, 384, 480 or 512 pixels per side. The pipeline uses frozen Florence-2 captions, T5-small embeddings, SD-VAE latents, SigLIP prompt scores and Inception KID. Use the dashboard or the same controller in headless mode. The tiny CPU profile uses stand-ins.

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

[START_KAGGLE.py](START_KAGGLE.py) and the [one-cell notebook](Kaggle_Web_Launcher.ipynb) run the same commands. `LAB_V2_REPO_URL` optionally supplies your repository. The launcher installs dependencies, runs the smoke check by default and then passes `LAB_V2_ARGS` to run.py. The default `--tunnel` opens an authenticated temporary Cloudflare link. Set the variable to an empty string for loopback or supply headless arguments. Review storage before launch.

```bash
python run.py --headless --config configs/default.yaml --dataset /kaggle/input/your-images
python run.py --compare-beams --bench-ngram
```

Local inputs must be inside `data.input_root` or the scratch data directory. You may also supply a supported Hugging Face dataset ID. Repeat `--dataset` for multiple inputs. The beam check reports its actual sample size and crop source.

## Remembering Google Drive

In **Projects & Drive**, save the OAuth settings and approve offline access once. Reopening the same lab restores the Drive connection. Changing the backup folder or auto-sync setting keeps the sign-in. With Drive connected, the browser remembers access to this running lab for 30 days. Anyone using that browser profile can reopen the lab. **Disconnect** removes the saved Google tokens and resets this browser to session-only access. It leaves existing Drive files intact.

Google credentials stay in the server's private `.secrets` directory inside the workspace scratch directory. Keep that directory private and out of shared archives. Restarting the server requires its new private link. It can reuse Drive authorization if the same scratch directory survives. A new Kaggle runtime clears temporary storage and requires a fresh sign-in. Google can also expire or revoke access. [Google's refresh token rules](https://developers.google.com/identity/protocols/oauth2#expiration) cover the seven-day limit for external apps in Testing that request Drive access.

## Storage and stopping

On Kaggle, the lab keeps prepared datasets, caches, logs and recovery checkpoints under `/kaggle/temp`. It writes the final SafeTensors file to `/kaggle/working` when training finishes. Project checkpoints can also sync to a connected Google Drive when auto-sync is enabled. Open **Models** to see the file size and download the final EMA weights. The file includes the model settings and identifies the separate text encoder and VAE needed for generation. Save the output before ending the session. Temporary checkpoints expire with the session and cannot be recovered from the inference file.

Copy [the full YAML](configs/default.yaml) before tuning. Set `session.remaining_seconds` to the budget left after environment setup. A null value starts the configured timer at runtime setup.

Outside Kaggle, give each deployment a private `storage.scratch_dir`. The following backup settings apply.

* `none` disables uploads. Tiny mode maps `auto` to `none`.
* `working` uses `storage.output_dir` or the default output directory.
* `hf` requires the private data and model repository IDs plus HF_TOKEN. `kaggle` requires KAGGLE_API_TOKEN or the username and key pair. Supply credentials using the environment or Kaggle Secrets.
* `auto` selects a configured destination independently for data and model, preferring HF, then Kaggle, then working. Failure keeps pending work at the original destination. Retry using the dashboard. A completed training run alone does not guarantee a durable upload.
* For a fresh recovery set `storage.restore_run_id` to the exact data run ID. Retain the original helper revisions, training recipe, input paths and the original output destination. Stop if verification or source identity fails. See the [recovery guide](docs/VERIFICATION.md).
