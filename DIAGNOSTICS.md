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

## Performance diagnosis

The former cleaner decoded, hashed and wrote each image on one thread and committed each result separately. Florence and the VAE used one default CUDA device. Training fetched random input shards on the compute thread. Dashboard polls repeatedly transferred chart history, checked all shards and ran a GPU query on the HTTP event loop.

- A local CPU comparison used 192 synthetic RGB JPEGs, 768 × 512, quality 88, generated with NumPy seed 100. Timing included cleaning and database commits, excluding image generation and indexing. The original took 9.22 seconds. Four-worker runs took 2.12 and 1.62 seconds. The SHA-256 digest of ordered IDs, rejection reasons and crop hashes matched across runs. This small workload measures local disk and CPU performance only.
- A synthetic one-million-row SQLite catalog took 7.20 seconds to build from generated metadata. Confirming a seeded sample of 10,000 took 0.047 seconds with about 1.15 MiB of Python allocations in a separate traced run. The retrieved sample had 10,000 distinct rows and matching byte totals. Confirming 10% and 90% took 0.31 and 0.33 seconds. These figures exclude remote storage and image decoding.
- The dashboard caches successful preparation checks for up to 30 seconds. Starting training still verifies all shards. A partial cleaning transaction may repeat up to 64 files after an interruption. Completed captions and verified shards remain reusable.

## Local evidence

Ran `python -m pytest -q` on Windows with the already installed CPU PyTorch runtime. All 26 tests passed. The performance suite covers concurrent cleaning, two simulated devices, memory backoff, prefetched microbatches, EMA synchronization, random access to caption pairs, checkpoint fingerprint compatibility and chart caching. The local Starlette test client issued one deprecation warning about its HTTP test transport. No model or training dataset was downloaded.

- Authenticated Chrome and a real loopback FastAPI server exercised scan, confirmation and invalidation without launching a GPU worker. Separate UI tests checked the 10% and 20% shortcuts, 10,000 count entry, preparation readiness and checkpoint gating.
- Tested a 100,000-record synthetic inventory split between two sources. Both 10% and count 10,000 produced the same 10,000 distinct positions. The 20% case returned 20,000. Recomputed selected byte totals matched. These were metadata records, not 100,000 decoded photographs.
- Verified folder and ZIP scanning, rejection rules, caption interruption, missing-shard recovery, stale requests, simulated out-of-memory recovery, caption retries and text cache eviction.
- Checked CPU AdamW against PyTorch AdamW through save and reload. Exercised two-process Gloo training with CPU optimizer offload, a separate 50-update tiny-model restart test over 200 synthetic candidate files and isolation of the exported weights. Pretrained components were replaced by small test doubles.
- Ran a separate full-size 39,818,000-parameter DiT CPU forward, backward, gradient clip and AdamW step. Verified finite output of shape 1 × 4 × 32 × 32 using synthetic latent and text tensors.
- Validated both notebook formats, the launcher cell and startup command construction. The public connection and repository clone were simulated. Reviewed the Datasets layout at desktop and phone widths.

## Remaining live checks

An Internet-enabled Kaggle T4 ×2 session is required to establish actual package compatibility, public tunnel availability, credential access, Florence caption quality, VAE encoding, NCCL synchronization, CUDA memory consumption, mixed-precision behavior, throughput and generated-image quality. Private checkpoint synchronization also requires an opted-in remote. These paths have not been verified on Kaggle.

Start with the smoke profile and 200 candidates. Inspect caption pairs, training and validation counts, GPU memory readings, loss, the first decoded sample and the single output model. Test Stop and resume during a longer run. Use the 100-example learning check before comparing domain-specific full runs with fixed prompts and seeds. No accuracy gain is inferred from local software checks.
