# GPU execution plan

Use Insomnia for every cluster step. The commands assume an existing GPU allocation and the staged project runtime. Give each attempt a new output directory. This preparation leaves existing queue requests unchanged.

## Processor dependencies

| Work | Processor and reason |
| --- | --- |
| Scene construction, robot dynamics, labels, split checks, metrics and bootstrap analysis | CPU. MuJoCo advances the robot and objects. The data utilities operate on saved arrays. |
| Camera rendering | A graphics context. The Mac renders local checks. Cluster collection uses NVIDIA EGL alongside inference. |
| Native Praxis collection | CUDA GPU. The text encoder, video encoder, joint generator and video decoder load the released weights and generate a video–command pair. |
| Adapter training | CUDA GPU. The MLP receives parameter updates while differentiation passes through frozen Praxis, the video decoder and the frozen tracker. Intermediate activations consume device memory. |
| Whole-frame control training | CUDA GPU. The same MLP and frozen generator use RGB mean squared error as supervision. |
| Transfer evaluation | CUDA GPU for generation, CPU for physics and numerical analysis. Each adapter keeps its learned weights fixed. |

Measure inference and backward peak memory separately on the allocated device. Trainable parameter count alone cannot establish the memory requirement. The current integration uses one CUDA device. Independent regimes and seeds can run on separate GPUs. Spanning one model across several GPUs requires a separate sharding implementation and validation.

## Preparation before allocation

1. Hydrate and synchronize the research package, scripts and assets to the existing cluster source directory.

   The cluster root is `/insomnia001/depts/edu/users/aa5886/nndl-world-models`. Its source directory is `source`. Preserve upstream commit `2042edf6f5512294f9242636ee1ce235153b96f0`. Verify file contents after transfer. Local iCloud placeholders can report a file size while returning empty content. Preserve the cluster's existing `cluster/environment.sh` until its local contents are readable and compared.

2. Record immutable identifiers for the DROID weights, VAE, text encoder and research source.

   Use verified content digests or actual immutable artifact revisions. `--checkpoint-id` identifies the model weights. `--scene-revision` identifies the environment code and settings. Reuse these identities in checkpoints and records.

3. Assign scene families and source start IDs before collection.

   A family contains the scene and its alternate sampling seeds and views. The lift-only run selects settings from lifting families, the push-only run from pushing families, and the joint run from both sources. Reserve drawer interaction records for test evaluation. A source attempt that contacts or moves the fixture retains its record and fails the source-cohort eligibility check.

## G1: Inspect the released model's paired video

1. Inside the GPU allocation, set the project location and check the runtime.

   ```sh
   export NNDL_ROOT=/insomnia001/depts/edu/users/aa5886/nndl-world-models
   cd "$NNDL_ROOT/source"
   bash cluster/setup_praxis.sbatch preflight
   ```

   The check covers CUDA 13 initialization, BF16 computation, native attention/convolution dependencies and an EGL rendering context. The existing hardware assertion expects Hopper, compute capability 9.x. An alternative GPU needs a reviewed dependency path and a separate native check. Loading the complete model then establishes whether inference fits in memory.

2. Run the released simulation recorder.

   ```sh
   bash cluster/setup_praxis.sbatch record
   ```

   The output directory is `runs/pair-$SLURM_JOB_ID`. Its `paired.mp4` places the imagined exterior view beside the simulator view before each corresponding command. The archive also contains post-command observations. Audit the timestamp convention against those observations and the native decoding code. Give a rerun a new `--output` directory.

   Completion requires a playable video, finite commands, a complete executed prefix and an explained timestamp mapping. `python scripts/verify_praxis_pair.py EPISODE_DIRECTORY` checks saved episode consistency on the CPU. The original-scene demonstration supplies an integration reference. G4 checks the new staged transfer environments.

## G2: Capture one native replay fixture

1. Set the staged model paths and capture a prediction call.

   ```sh
   export DROID_CHECKPOINT="$NNDL_ROOT/models/praxis-1-droid"
   export VAE_WEIGHTS="$NNDL_ROOT/models/wan/Wan2.2_VAE.pth"
   export TEXT_ENCODER="$NNDL_ROOT/models/Qwen3.5-2B"
   mkdir -p "$NNDL_ROOT/runs/correction-check-$SLURM_JOB_ID"
   export SOURCE_FIXTURE="$NNDL_ROOT/runs/correction-check-$SLURM_JOB_ID/source.pt"
   bash cluster/run_research_gpu.sbatch capture \
     --config vendor/praxis-1-oss/configs/sim_droid.yaml \
     --set "model.checkpoint=$DROID_CHECKPOINT" \
     --set "model.vae_weights=$VAE_WEIGHTS" \
     --set "model.text_encoder=$TEXT_ENCODER" \
     --seed 0 --fixture "$SOURCE_FIXTURE"
   ```

   The fixture saves model inputs, sampler settings, attention backends, video latents, decoded video and returned commands. An executed training trajectory requires G4.

   The research path uses BF16, the reference video decoder, Triton attention and sequential uncached sampling with action CUDA graphs disabled. Frozen and adapted research comparisons share these settings. G1 uses the existing released-model recorder configuration.

## G3: Check identity, gradients and command influence

1. In a fresh process, check the saved fixture.

   ```sh
   bash cluster/run_research_gpu.sbatch check \
     --checkpoint "$DROID_CHECKPOINT" \
     --vae "$VAE_WEIGHTS" \
     --fixture "$SOURCE_FIXTURE"
   ```

   The check verifies six native source-module hashes against the pinned commit. The zero-output adapter must reproduce the collected latent, normalized action, RGB, Cartesian poses and gripper commands. A same-seed replay must reproduce those values again.

   A pixel-based diagnostic objective must produce finite, nonzero MLP gradients through the frozen computation. A reproducible MLP perturbation must change the video and at least one returned pose or grip value after clipping and conversion. The diagnostic reports forward and backward peak CUDA allocation. The actual trajectory objective receives its own check in G5.

   If equality, gradients or memory checks fail, diagnose the failing stage before large-scale collection. Preserve the fixture and observed error. Record every execution-path change and repeat the affected native comparison.

## G4: Collect native attempts in the new environments

1. Inspect the observed exterior tile and designate the instructed object's query point before sampling.

   The CPU preview accepts the actual checkpoint's `config.json` and exports a self-contained image picker. Run it in the prepared local environment:

   ```sh
   python scripts/preview_transfer_query.py \
     --checkpoint-config /path/to/praxis-1-droid/config.json \
     --task lift --scene-seed 0 --output /path/to/new/start.html
   ```

   Open the HTML file and click the target. The picker returns `--query-xy X Y` in the reporting tile's coordinates. The original exterior camera renders 512 × 288. Praxis applies a crop and resize. The collector stores the transform. Future execution positions supply labels after the commands execute.

2. Collect one source decision from the native model.

   ```sh
   : "${BACKBONE_ID:?Set the verified immutable model identifier.}"
   : "${SCENE_REVISION:?Set the verified environment revision.}"
   : "${QUERY_X:?Set the inspected horizontal coordinate.}"
   : "${QUERY_Y:?Set the inspected vertical coordinate.}"
   bash cluster/run_research_gpu.sbatch collect \
     --config vendor/praxis-1-oss/configs/sim_droid.yaml \
     --set "model.checkpoint=$DROID_CHECKPOINT" \
     --set "model.vae_weights=$VAE_WEIGHTS" \
     --set "model.text_encoder=$TEXT_ENCODER" \
     --task lift --split train --scene-seed 0 --sampling-seed 0 \
     --family-id lift-development-000 --start-id lift-development-000-s0 \
     --checkpoint-id "$BACKBONE_ID" --scene-revision "$SCENE_REVISION" \
     --query-xy "$QUERY_X" "$QUERY_Y" --forecast-phase pre \
     --output "$NNDL_ROOT/runs/lift-development-000-$SLURM_JOB_ID"
   ```

   Replace identifiers using the locked source family map. Audit `pre` against native timing evidence before locking the phase. Repeat on pushing with its own observed query and source allocation. A completed generation record contains forecasts, commands, execution observations, object positions, visibility, contact and outcomes. A generation failure preserves its allocation and failure evidence with empty output arrays.

   Confirm that Praxis moves the named object during the forecast interval. The primary scripted lifting control grasps in that interval and raises during the continuation, producing approximately 0.4 pixels of native-interval block motion. The separate lift-motion diagnostic establishes that visible lifting fits within 21 commands. Native trials determine whether Praxis supplies the required learning signal. Declare source-only benchmark revisions before target evaluation.

## G5: Verify replay and qualify the training tracker

1. Restore the source record with matching physics and rendering settings.

   ```sh
   python scripts/replay_transfer_scene.py /path/to/record \
     --verified-output /path/to/new/scene-verified-record
   ```

   The checker advances physics on the CPU and uses a graphics context to compare images. It compares starting observations, projection, executed frames, positions, ticks and continuation outcome. Exact RGB replay requires equivalent rendering hardware and configuration. Check cluster-collected records on the matching NVIDIA EGL stack. The local rendered checks establish Apple-M4-to-Apple-M4 replay. A verified copy marks scene replay complete. Sampling replay remains a separate requirement.

2. Reproduce the native forecast and commands from the saved model inputs and sampling state.

   Compare both camera forecasts and every returned command. The native record replay bridge now reconstructs the saved operands and compares latent video, sampled actions, both RGB cameras and Cartesian commands. Run `cluster/run_research_gpu.sbatch replay-record` with `--record`, `--checkpoint`, `--vae`, `--adapter`, `--backbone-id`, `--regime` and a new `--output` path. Promote sampling status only after the numerical check succeeds. The current native collector marks sampling reproduction incomplete.

3. Qualify a frozen differentiable tracker on source development videos.

   The tracker takes the observed target query and floating imagined RGB, then returns one differentiable (x,y) coordinate per forecast time. Compare the positions with independent annotations. Test disappearance, occlusion, distractors and controlled translations. Require useful finite gradients when the imagined target disappears. Lock the tracker version, preprocessing and query rules within each source regime.

   The implemented candidate is frozen CoTracker3 offline. Its official checkpoint passes a CPU image-gradient diagnostic and sparse simulator center-readout checks. Qualification against projected object centers in actual imagined videos remains pending. A tracked surface point and the projected center can separate under object rotation, so the source audit must measure this mismatch. A GPU produces actual Praxis forecast examples. Tracker interfaces and annotation preparation can proceed on the CPU. The callback must return coordinates measured from floating RGB before conversion to uint8. The native backend connects collection, saved-record replay and the one-update coordinator. The experiment driver requires source-specific phase, tracker and replay measurements bound to the declared code, weights and settings.

## G6: Complete one update from executed source data

1. Initialize a zero-output adapter on the CPU.

   ```sh
   python scripts/init_corrector.py --regime LP --seed 0 \
     --backbone-id "$BACKBONE_ID" \
     --output /path/to/new/adapters/lp-seed0-revision0.pt
   ```

   Choose the output inside the allocated run directory. The default MLP has dimensions 3,072 → 64 → 3,072 and 396,352 trainable parameters. Width 64 remains a source-validation choice.

2. Call `train_fresh_batch` with the verified replay callback and a fresh balanced source allocation.

   The coordinator checks identities, families, replay and unused execution IDs. It accumulates one scene's gradients at a time, updates the MLP and publishes the next revision. An allocation with zero eligible frames consumes its records and preserves optimizer state. The callback API appears in [the corrector documentation](corrector-implementation.md).

   Verify changed MLP weights, unchanged backbone weights, a finite loss and a reloadable checkpoint. Collect the next attempts with the new revision. Confirm that a second use of the old allocation fails. Measure elapsed time and peak memory for collection, decoding, tracking, replay and backward computation. The experiment driver now publishes adapter, optimizer and consumption ledger together, recovers interrupted executions, and selects checkpoints from source validation. The native entry point is `scripts/run_transfer_experiment.py --plan PLAN.json --run-dir RUN --native-backend nndl_research.native_backend:make_backend`. Supply measured source qualification artifacts before this entry point can begin native training.

## G7: Run source pilots and repeated training

1. Establish scene variation and begin with the proposal's 16 development families per source task.

   The opt-in `source-v1` environments use four target regions per source task, ±22 mm position draws, separated distractor layouts and ±15° approach yaw. The legacy scheme preserves the original demonstration. All 32 predeclared source development scenes pass their positive/negative controls and exact physical replay. Pass `--scene-scheme source-v1` to the collector and point picker, then lock the family map before native collection. Inspect motion, coverage, failures and learning curves during the native pilots. Each single-source regime uses its own source evidence for learning choices. Declare width, learning rate, update count and source-only checkpoint selection after these pilots. Match total allocated source executions across regimes. Joint updates divide their allocation equally between lifting and pushing.

2. Train lift-only, push-only and joint correction with three training seeds each.

   These conditions produce nine trajectory-trained adapters. Run the whole-frame supervision control with the same declared allocation and selection protocol. Its RGB loss is implemented. Implement and audit the successful-command action head using its declared labels and candidate pool. An action-space residual comparison requires its own fixed specification before an intervention-location claim.

   Every update uses executions from the current adapter revision. Each checkpoint's source validation uses its own commands and outcomes from matched allocated starts. Source validation selects checkpoints. Retain the proposal's shuffled-target and zero/disabled-adapter controls.

## G8: Evaluate transfer and analyze evidence

1. Freeze the selected checkpoints and evaluate every method on the locked lifting, pushing and drawer test families.

   Each method receives the same initial state, observation prefix, instruction and sampling seed, then executes its own commands once. The joint adapter's drawer result is the primary third-task transfer comparison. Lift-only to pushing and push-only to lifting measure directional transfer. Target interactions stay outside adapter fitting and model selection.

2. Compute paired success effects and independently measured forecast metrics.

   Report success, rescued baseline failures, lost baseline successes, target coverage, average and final displacement error, and the declared missing-target penalty. Report object movement, contact and unsupported frames. Use paired scene-family bootstrap intervals and show every training seed. Physics and saved-record analysis run on the CPU. The complete paired test population supports the research claim.
