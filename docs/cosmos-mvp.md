# Cosmos correction MVP

The experiment tests whether correcting predicted future camera features changes robot commands and improves task success. Cosmos Policy stays frozen. A shared MLP learns a residual for the wrist and main camera tokens immediately before the final denoising evaluation.

The backend uses NVIDIA Cosmos Policy LIBERO at source revision `18a2accadf4e7a3531e56754102af5a24d2316da`. The MLP has widths 2048 → 64 → 2048, a GELU activation, and a zero-initialized output layer. The same weights serve both camera views and every task. Adam updates only the MLP, with learning rate `1e-4`.

## Training and evaluation

Each query produces 16 seven-dimensional robot commands and predicted wrist and main camera images at the end of those commands. The simulator executes the commands unchanged. The loss compares the predicted future image latents with latents encoded from the actual endpoint cameras. The first four denoising evaluations stay detached. Training replays the fifth evaluation with gradients through the frozen network into the MLP.

The native LIBERO tasks are:

- Pickup: pick up the alphabet soup and place it in the basket, with a 280-command horizon.
- Push: push the plate to the front of the stove, with a 300-command horizon.
- Drawer: open the middle drawer of the cabinet, with a 300-command horizon.

Pickup includes placement in the basket. Each outcome uses LIBERO’s native task success predicate. These predicates belong to this Cosmos experiment. The separate Praxis study retains its own protocol.

The three training regimes are pickup plus push, pickup alone, and push alone. Each source task contributes 20 training initial states and five validation initial states. Every task has 25 assigned test initial states. Drawer states appear only in the test split. Cosmos Policy pretraining includes the LIBERO suites, so task transfer refers to tasks held out from MLP development.

Each regime runs with MLP initialization seeds 0, 1 and 2. The sampling seed stays at 195. Training attempts at most 128 updates per fit, spread over the source tasks and their full episode horizons. Early success can reduce the number of completed updates. Source validation selects the lower-loss checkpoint from the halfway and final checkpoints. The run records the actual update count and validation loss.

The three adapter seeds reuse the same test scenes. Analysis treats those observations as repeated measurements of the same scenes. The fixed pilot sample supports an initial estimate. Uncertainty and possible performance ceilings remain visible in the results.

## Measurements and media

The primary outcome is the paired change in native first-attempt task success. Reports include successes in both conditions, failures in both conditions, rescued failures and lost successes. Each pair starts from the same simulator state and camera observations. Each condition then executes its own generated commands.

Forecast measurements include future image latent mean squared error and normalized robot-state mean squared error. The training loss uses image latent error. Robot-state error remains a separate measurement. Complete 16-command endpoints receive forecast scores. The paired summary compares each scene over the same number of complete endpoints. Separate summaries expose the first chunk, whose input observation matches across policies, and each full rollout, whose trajectory can differ across policies. Early terminal outcomes remain in success counts, with incomplete forecast horizons explicitly censored.

Each episode saves commands, simulator states, inputs, predicted camera images, actual endpoint images and an execution video. Paired PNGs and endpoint movies show frozen and corrected forecasts alongside their corresponding executions. Cosmos predicts endpoint images. The endpoint movie displays those successive forecasts at a labeled presentation rate. The execution video contains the simulator’s actual sequence.

## Execution and continuation

1. Run `cluster/setup_cosmos.sbatch` on a CPU allocation to install the locked CUDA 12.8 environment, stage pinned model files and scene assets, and verify the task definitions.
2. Submit `cluster/run_cosmos.sbatch` with a dependency on successful setup and an absolute `COSMOS_SOURCE` pointing to the deployed source snapshot.
3. Read the hardware report and `pilot/qualified.json` to verify rendering, zero-residual parity, exact final-step replay, finite gradients, frozen pretrained weights and changed commands after an MLP update.
4. Read `selection.json`, `results.json`, and the saved paired media as training and evaluation progress.

Each GPU request uses one supported card, eight CPU cores and 32 GiB of host RAM. The initial release requests an L40S. The additional A6000 release requests an NVIDIA RTX A6000 and retains that GPU type across automatic continuations. Each allocation requests up to four hours, with a one-hour minimum for backfill. The actual GPU memory requirement remains a measured property of the first native run. The A6000 run uses its own initial checks, training, frozen baseline and evaluation. Each run trains and evaluates on its assigned GPU type.

The launcher starts with the combined-source seed-zero fit and evaluates transfer to drawer first. It then proceeds through the remaining tasks, regimes and seeds. A clean timed pause saves completed action sequences. The host launcher submits a continuation only when the current allocation reports a clean pause and saves new sequences. An execution error or an allocation with no new completed sequence stops automatic continuation for inspection.

The additional A6000 launcher starts by loading the host CUDA driver. A small GPU test checks native BF16 support, FlashAttention forward and backward execution, and compilation and execution of a CUDA 12.8 kernel. A classified insufficient-driver or unsupported-PTX error permits a separate compatibility-library attempt. Driver mismatch and unsupported-device errors stop the run. The selected library path, GPU UUID, model name and compute capability must match the successful probe before the full model loads. Passing the small GPU test establishes basic runtime compatibility. The full Cosmos pilot then measures prediction replay, the MLP update and model memory.

The initial A6000 submission supplies `--gres=gpu:A6000:1 --job-name=nndl-cosmos-a6000`, `COSMOS_GPU=a6000`, its new absolute `COSMOS_SOURCE`, and `COSMOS_OUTPUT=$NNDL_ROOT/cosmos/runs/mvp-v1-a6000`. Each GPU type retains its own output directory.

On December 10, 2026, A6000 job `14346323` received an allocation on `ins086` at 07:56:08 Eastern and failed after 27 seconds during container creation. Apptainer's `--nv` option and the launcher's manual graphics-library mounts both targeted its internal library directory. The duplicate `libEGL.so.1` mount stopped startup before model loading. Manual graphics libraries now mount under `/opt/cosmos-host-libs`. The library search path keeps Apptainer's driver libraries first.

The repair passes 74 local tests, including regression tests that reproduce the original collision. CPU job `14346484` entered the actual container with `--nv`, loaded eight graphics dependencies and imported OpenCV on `ins051`. The CPU check completed successfully with GPU execution disabled. CUDA computation and GPU rendering still require a GPU allocation.

A6000 retry `14346490` uses `releases/mvp-a6000-mountfix-20261210-0b1f6f9ca873`. Pending L40S job `14346260` keeps its ID and waiting history through a host-only environment redirect specific to that job. The December 10 audit points that redirect to the same immutable source used by the running A6000 job. The redirect explicitly selects `COSMOS_GPU=l40s` and the separate `mvp-v1` output directory. Both jobs now use the native-first CUDA probe and classified compatibility fallback. The recovery record, original L40S environment and runtime-update record are retained under `cosmos/logs/recovery-14346323/`. Recorded queue comparisons verify that the repairs preserve the existing submission times, eligibility times, priority values and resource requests.

The original local launcher tests substituted a command-recording stub for Apptainer. The CPU setup command omitted `--nv` and disabled MuJoCo rendering. Those checks covered argument construction, dependency installation and data staging. They left the interaction between manual graphics mounts and automatic NVIDIA mounts untested. Every future launcher release requires an actual compute-node container-entry check using its production mount arguments, followed by its native GPU pilot when allocated.

The A6000 retry started at 08:52:24 Eastern on December 10 with a one-hour allocation. By 09:00, it had passed native CUDA kernel execution, BF16 attention forward and backward, EGL rendering and complete checkpoint loading. Its native pilot also verified zero-adapter parity, exact forward replay and finite adapter gradients. The pretrained weights stayed frozen, and an adapter update changed a generated command. Ten completed training episodes contained 23 optimizer updates. These training observations establish execution. Held-out comparisons establish correction effectiveness.

Three GPT-6.2 Astra reviews checked the deployed launchers, 18 pinned NVIDIA source files, the model adapter, simulator, task allocation, media, checkpoints and continuation. An independent reduced-plan test covered all three regimes and seeds with ten forced interruptions. Its 650 saved JSON records matched an uninterrupted run. Deadline and SIGTERM tests saved the current action chunk and returned the intended pause code. Native source validation, final checkpoint selection, paired test evaluation, a real cross-allocation resume and execution on L40S hardware still require observation.

The repeated pilot starts produced matching forecast and command arrays. Their gradient norms differed slightly, so exact backward reproducibility remains unverified. The saved `executed_actions` array records commands passed to the simulator. Simulator states and images record the resulting motion. Recomputing latent losses requires the pinned model and saved observations because action-chunk archives omit the replay latents. Normal restart checks rely on atomically committed completion records. Before declaring the full study complete, final analysis must verify all nine checkpoint selections and nine completed result summaries. Each fit must contain 75 matched test scenes and the referenced media.

All continuations use the same run directory and source snapshot. Resume verifies simulator replay, model input hashes and source hashes before continuing. Existing Praxis and inference requests retain their own IDs and configuration.

## Output locations

The L40S run directory is `$NNDL_ROOT/cosmos/runs/mvp-v1`. The A6000 run directory is `$NNDL_ROOT/cosmos/runs/mvp-v1-a6000`.

- `status.json` records initialization, running, paused, failed or complete status.
- `hardware/probe_<id>_<mode>.json` records the A6000 release’s CUDA and BF16 startup tests for each driver attempt.
- `hardware/job_<id>.json` records the GPU, driver, libraries, renderer, memory and allocation outcome.
- `hardware/continuation_<id>.json` identifies an automatically submitted continuation.
- `manifest.json` locks the plan, state allocation, model files and experiment source hashes.
- `pilot/qualified.json` records the initial integration checks.
- `<regime>/seed_<seed>/selection.json` records source-only checkpoint selection.
- `<regime>/seed_<seed>/results.json` records paired test outcomes and completion counts.
- `<regime>/seed_<seed>/test/<task>/<state>/` contains corrected execution, paired endpoint images, comparisons and records. The shared frozen executions are under `stock/test/`.

The setup and implementation checks establish engineering readiness. Research findings require completed GPU measurements, including comparisons and uncertainty estimates. The 128-update cap is a pilot configuration whose learning curves must be reported when interpreting results.
