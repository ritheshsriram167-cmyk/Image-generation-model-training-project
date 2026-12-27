# Image Training Lab verification report

## Findings and changes

| Area | Finding | Change |
| --- | --- | --- |
| Web startup | Dataset arguments were ignored in UI mode. A tunnel could print a link before the connection was registered. | Preselect optional paths and start the input scan automatically. Wait for registration and forward the private link into the notebook. Verify the binary checksum and retry disconnected tunnels. |
| Dataset size | Folder names alone gave no indication of how many image files or bytes they contained. | Build a background SQLite index under temporary storage. Include ZIP image entries without extracting the archive. |
| Sampling | The original file limit could take every candidate from the first source. | The web interface samples a seeded subset of the combined inventory. It validates whole percentages, absolute counts, scan revisions and nested paths. |
| Readiness | Dataset IDs alone could not distinguish two subsets. | Preparation and training require the current confirmation ID. Both workers read the same snapshot. Changing source metadata, subset, validation split or distributed batch settings separates relevant caches or runs. |
| Captioning | Poor captions were discarded after one attempt. A GPU batch allocation failure stopped preparation. | Normalize common caption artifacts, retry invalid text once and shrink the current caption or VAE batch on CUDA OOM. Validate token ranges and latent shapes. |
| Training memory | AdamW state always occupied accelerator memory. CPU EMA did many synchronous transfers. | Lean mode runs AdamW on CPU and reuses CPU weights for EMA. Normal mode stages EMA copies through pinned memory. Frozen text encoding trims padding and CPU mode caches repeated embeddings with a byte budget. |
| Monitoring | Throughput, peak memory, training counts and holdout counts were missing. | Display all four. The launcher accepts a total optimizer step target independent of sample count. |

## Local evidence

Ran `python -m pytest -q` on Windows with the already installed CPU PyTorch runtime. Sixteen tests passed. The local Starlette test client issued one deprecation warning about its HTTP test transport. No model or training dataset was downloaded.

- Authenticated Chrome and a real loopback FastAPI server exercised scan, confirmation and invalidation without launching a GPU worker. Separate UI tests checked the 10% and 20% shortcuts, 10,000 count entry, preparation readiness and checkpoint gating.
- Tested a 100,000-record synthetic inventory split between two sources. Both 10% and count 10,000 produced the same 10,000 distinct positions. The 20% case returned 20,000. Recomputed selected byte totals matched. These were metadata records, not 100,000 decoded photographs.
- Verified folder and ZIP scanning, rejection rules, caption interruption, missing-shard recovery, stale requests, simulated out-of-memory recovery, caption retries and text cache eviction.
- Checked CPU AdamW against PyTorch AdamW through save and reload. Exercised two-process Gloo training with CPU optimizer offload, a separate 50-update tiny-model restart test over 200 synthetic candidate files and isolation of the exported weights. Pretrained components were replaced by small test doubles.
- Ran a separate full-size 39,818,000-parameter DiT CPU forward, backward, gradient clip and AdamW step. Verified finite output of shape 1 × 4 × 32 × 32 using synthetic latent and text tensors.
- Validated both notebook formats, the launcher cell and startup command construction. The public connection and repository clone were simulated. Reviewed the Datasets layout at desktop and phone widths.

## Remaining live checks

An Internet-enabled Kaggle T4 ×2 session is required to establish actual package compatibility, public tunnel availability, credential access, Florence caption quality, VAE encoding, NCCL synchronization, CUDA memory consumption, mixed-precision behavior, throughput and generated-image quality. Private checkpoint synchronization also requires an opted-in remote. These paths have not been verified on Kaggle.

Start with the smoke profile and 200 candidates. Inspect caption pairs, training and validation counts, GPU memory readings, loss, the first decoded sample and the single output model. Test Stop and resume during a longer run. Use the 100-example learning check before comparing domain-specific full runs with fixed prompts and seeds. No accuracy gain is inferred from local software checks.
