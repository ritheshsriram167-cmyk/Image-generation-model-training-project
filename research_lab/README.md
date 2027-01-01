# Fixed SC-HFR research lab

The isolated notebook compares two training recipes using the same 12-block T4-DiT-v2 generator. **A** uses Fixed SC-HFR. **B** adds early supervision from a frozen DINOv2 teacher and removes it before halfway through training. B is an experiment. No training result is included here.

## First run on two Kaggle T4s

1. Create a fresh Kaggle notebook and import **SC_HFR_Research.ipynb**. The file contains the full research source. Select GPU T4 × 2, enable Internet for public model and wheel downloads, and attach one image dataset. Leave the production notebook closed so the research workers have the GPUs to themselves.
2. Use a folder of loose JPEG, PNG, WebP, BMP or TIFF files. If several datasets are attached, set `DATA` to the exact image folder in the first cell. For example, use `DATA = "/kaggle/input/my-photos/images"`. Extract archives separately before use. The lab reads the dataset without modifying it.
3. Leave the **Test area** defaults and choose **Run All**. For the first pair, one GPU trains A while the other trains B. Each free GPU then takes the next available trial, even if its partner is still training. With one GPU the runs are sequential. The private setup cell writes the source and pinned packages to Kaggle temporary storage. No project checkout, dashboard, secrets or cloud backup account is required.
4. Review the progress log, the paired pictures and **Download research report ZIP**. Save that ZIP before leaving the session and share it for analysis. The compact version contains the HTML report, anonymous scores, learning curves as tables and compressed generated previews. The full archive in the temporary run directory also contains generated PNGs. Do not send the private cache or checkpoints.

| Setting | First pilot | Confirmatory study |
| --- | --- | --- |
| Training photos per subset | 512 | 1,024 and 4,096, nested |
| Validation and test | 64 each | 256 each |
| Minimum eligible photos | 640 | 4,608 |
| Training seeds | 42 | 42, 1337, 2027 |
| Updates per method, size and seed | 2,000 | 10,000 |
| Batch | 4 | 4 |
| Output | 640 × 360 | 640 × 360, then repeat separately at 854 × 480 |
| Sampling | 4 steps | 4 steps |

The first pilot is a feasibility check. Two thousand updates from random weights may still produce poor images. Run the confirmatory study only after reviewing the pilot. Use independent data for final confirmation if you have used the pilot outcomes to tune B. In the settings cell set `SIZES = [1024, 4096]`, `HOLDOUT = 256`, `UPDATES = 10000`, `SEEDS = [42, 1337, 2027]` and a fresh run name. Use a new, untouched dataset and freeze the split seed. Study 480p with its own run name. The VAE uses 856 pixels internally at 480p and crops one column on each side for export.

### Captions and the split

Prefer accurate descriptions of the visible content. A root-level `metadata.csv`, `captions.csv` or `metadata.jsonl` can map relative paths in `file_name`, `filename` or `image` to `text`, `caption` or `description`. Alternatively, give each photo a matching `.txt` or `.caption` sidecar. If both exist, metadata wins. BLIP describes remaining photos once unless AUTO_CAPTION is disabled.

The lab requires enough distinct prompts for both held-out sets. It skips unreadable images, matching thumbnail hashes and reserved captions, so allow extra images. Caption identifiers include normalized text and truncated tokenizer outputs. A folder with five repeated class labels cannot support 128 distinct evaluation prompts. A low real-photo retrieval score is a warning about captions, distractors or the scoring model. The thumbnail filter cannot exclude all similar photos. For stronger studies, separate related photos such as near-identical video frames by source before supplying data.

### Long runs and privacy

- The two GPUs share the preparation work. The VAE encodes on the first while the vision teacher runs on the second. The workers load their scoring models at the first validation point and keep them for later trials. Every trial creates fresh trainable weights, EMA, optimizer and calibration unless resuming its own checkpoint.
- All scratch files are under `/kaggle/temp/schfr-research/`. There are no writes to the production lab, Kaggle working directory, Drive, MEGA or model history. A private file lock prevents simultaneous launches of this lab. Use a fresh run name for changed settings.
- Interrupt the paired training cell once to request a pause. Wait for both workers to finish the current operation. Set RESUME to True and rerun the settings and training cells. The same temporary filesystem and settings are required. Selection can finish before a pause is observed. During encoding, the lab records completed blocks of 512 images. During training, each arm saves a checkpoint at five-minute intervals and measurement boundaries. A hard interruption can lose work since the last save.
- A Kaggle session reset can erase all temporary data. For longer studies, run one seed per session with all the requested sizes. Download each completed ZIP. The optional last cell can combine the results. It rejects conflicting records, different software, splits or budgets. Combining evidence cannot recover discarded weights. To use the last cell alone, first run the setup cells with REPORT_ONLY set to True, skip the training and download cells and supply REPORTS.
- The training cache uses approximately 155 KiB per 360p training photo or 199 KiB at 480p, plus models, holdouts, downloads and optimizer checkpoints. Allow several GiB for downloads and roughly 1 GiB per completed pair for checkpoints. If memory is tight, start a fresh run with BATCH set to 2 and GRADIENT_CHECKPOINTING enabled. Keep the settings identical for A and B.
- Reports exclude raw photos, file paths, credentials, model weights and caption text by default. SHOW_PROMPTS_IN_REPORT includes the preview captions if explicitly enabled. Review generated images before sharing because a trained model can reproduce details of its inputs. To inspect the private prompts locally, consult the second HOLDOUT rows of the temporary manifest.

## Command line alternative

Use the Kaggle CUDA Python environment with NumPy, Pillow, PyTorch and torchvision already installed. Install the listed packages in an isolated environment if running outside the notebook. Run from the research_lab directory.

```bash
python -B launch.py --run pilot01 --data /kaggle/input/my-photos
python -B launch.py --run pilot01 --pause
python -B launch.py --run pilot01 --data /kaggle/input/my-photos --resume
python -B launch.py --run pilot01 --report-only
```

Example of one seed of the scaling study, followed by the offline combination command after collecting three reports.

```bash
python -B launch.py --run scale42 --data /kaggle/input/confirmation --sizes 1024 4096 --holdout 256 --updates 10000 --seeds 42
python -B combine.py seed42.zip seed1337.zip seed2027.zip --out combined.json
```

See [Research protocol](RESEARCH.md) for the hypothesis, formulas, limitations and predeclared decision criteria.
