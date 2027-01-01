# Test startup and GPU scheduling

This is a source-level diagnosis. Durations and memory use depend on the attached dataset, Kaggle session, cached models and GPU availability. No measured speedup is assumed.

## What changed

| Test | Previous source of delay | Current behavior |
| --- | --- | --- |
| Fixed SC-HFR fidelity | A dedicated process prepared inputs and exited. The next two processes had to initialize CUDA and load decoders again. The 160p job always waited for the 360p chain. The photo selector could raise an exception on a third suitable photo. | The preparing worker keeps its decoder. A second GPU loads its decoder concurrently and helps refine latents. Continued stages share a worker by resolution. Independent stages use the next free worker. Selection stops once it has the requested distinct native-size photos. |
| 360p network arena | A new interpreter, CUDA context and VAE were loaded for each group of architectures. Plot generation preceded training. | One persistent worker per selected GPU claims groups of stages. The scaling chart is saved after the measurements. |
| Backward passes | Both arms waited for a separate preparation process. The dashboard displayed only one active arm. | The two workers cooperate on preparation and then train their own arm on the same prepared data. Both stages are visible and independently stoppable. |
| All-in-One | Version collection imported large Python modules. Per-device hardware measurements were serialized. Report generation recompressed PNGs. | Package versions come from installed metadata. The GPU probes run concurrently. The bundle stores already compressed images directly and becomes available after the ZIP is closed. |
| GPU and pipeline | The GPU inventory could block on two slow system commands. DataLoader probes had no batch timeout. | A single bounded inventory query, per-device benchmark workers, separate two-GPU stress and NCCL checks, and a timeout on multiprocessing reads. Worker-count sweeps stay separate to avoid measuring interference between configurations. |
| Architecture and optimizer | Both benchmark times were reported as the longer of the two. Other checks delayed their launch. | The two comparisons start after environment and path resolution. They get separate timers and isolated initialization seeds. |
| Generation | Sampler and guidance configurations ran one by one on GPU 0. | Two matching GPUs share a queue of configurations, using the same weights, initial noise and reference. Results retain plan order and record their device. The reference and decoder comparisons remain shared. |
| Quick health check | Importing ML packages and the plotting stack added startup and completion work. | The inventory reads version metadata. Plotting is loaded only for results with comparison charts. |
| Standalone research notebook | Each pair waited for its slower arm. Each new job loaded its own evaluator before training. | Two GPUs can overlap VAE and teacher encoding. Free workers claim the next independent trial. Each worker loads scoring models at first validation and reuses them. Only completed matched pairs enter reports. |

## How scheduling works

The dashboard runs one diagnostic suite at a time. Within a suite, each GPU runs one training stage at a time. A continued stage needs the earlier weights from its own resolution or architecture. That dependency stays together. The two-GPU collective test owns both devices until the measurement finishes.

A single visible GPU uses the same plan sequentially. The largest 5 GB model uses CPU-offloaded optimizer state. Its two-worker mode requires at least 56 GiB of reported available host RAM, a conservative allowance for two sets of weights, optimizer buffers, EMA and snapshots. The standard smaller models do not use this host-memory limit. A cold model download, shared preparation or a final dependent stage can leave one GPU waiting.

The dashboard shows the active worker for each stage. **Manually Stop** applies only to the selected stage. **Cancel entire test** stops the full run. A finished stage cannot be substituted for a newer stage by a delayed request.

## Reading a new diagnostic bundle

- In report.json, telemetry.phase_seconds records elapsed time per check, including the full experiment as one phase.
- The fidelity or arch_arena section of telemetry includes worker_seconds. Times are seconds since the diagnostic runner started. first_status captures the first worker update, first_stage captures a selected training stage and first_update_observed captures the first reported nonzero cycle. These observations are limited by the supervisor polling interval.
- inputs.elapsed_s measures shared photo preparation. Each completed row identifies the GPU slot and records training and wall time. Individual GPU durations overlap, so adding them can exceed elapsed wall time.
- Generation sampler rows include device and per-image timing. Compare the same resolution, test settings and cache conditions across runs. The notebook has a separate report with preparation, teacher and training times. Teacher work can overlap VAE work.
- Time spent safely pausing a previous training job occurs before the runner starts. Uncached model downloads and remote dataset access still depend on network availability.
