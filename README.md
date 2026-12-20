# Correcting world-model predictions of object interactions

Ayo Adetayo and Anh Nguyen · Columbia University · COMS W4776, Fall 2026

## Motor correction on nine Runway tasks

A change in a motor's response can spoil a motion that succeeds under ordinary conditions. We use a recurrent network to estimate the offset and damping of each joint from a previous movement. A controller adjusts the motor targets after inverse kinematics while the Praxis weights and recorded action plan stay fixed.

On 108 layouts under altered mechanics, the controller completes 2,441 of 3,888 trials. The same plans with uncorrected commands complete 2,147. Correction turns 533 failures into successes and 239 successes into failures. The gain averages 7.56 percentage points across the nine tasks. A 95% bootstrap interval spans 4.47 to 10.75 points when we resample both the practice histories and target layouts.

The [paired measurements and analysis](measurements/praxis/motor/README.md) reproduce these results with NumPy. The [experiment guide](experiments/praxis_experience/README.md) also describes the comparison with local calibration, the unchanged-arm control and the independent checks.

## Earlier experiments on video prediction

We train a residual MLP inside frozen Praxis-1 on prediction–execution discrepancies from lifting and pushing. We test whether that training improves forecasts and first-attempt completion on tasks held out from adapter development. Each attempt starts from a staged manipulation decision. The experiment includes lift-only, push-only and joint training, followed by fixed-checkpoint evaluation on lifting, pushing and drawer opening.

The MLP changes the current future-video tokens before the shared encoder processes them. The frozen model then produces video and robot commands. During training, the simulator executes those exact commands and supplies the target object's projected positions. A frozen visual tracker supplies differentiable positions from the imagined video. Updating the MLP requires fresh collection at the new adapter revision because its generated commands can change.

## Research update on December 20, 2026

The [measurement tables](measurements/praxis/README.md) pair the two H100 runs across 88 initial scenes and separate video and action sampling across 18 tasks. The tables also trace each timing correction to its calibration movement and each grasp to its simulator commands.

The H100 pilot updated a 3,072 → 64 → 3,072 residual MLP using 42 visible frames from a lift and a push. Its output layer starts at zero. The first step changed all 199,680 output weights and biases. The 196,672 input weights and biases stayed fixed, as expected from the zero output layer. The repeat used the original lift scene. Both grasps passed a scripted raise that began after the 21 Praxis commands. Testing transfer requires fresh scenes and held-out tasks.

The [experience experiments](experiments/praxis_experience/README.md) separately test whether observations from a previous movement improve predictions for another task. They include direct delay estimation, a shared linear scorer, a nonlinear scorer and physical replay of command adjustments. These experiments measure short-horizon prediction and execution fidelity.

## Implementation status on December 9, 2026

| Component | Implemented capability | Remaining evidence |
| --- | --- | --- |
| [Task environments](docs/task-environments.md) | Lifting, pushing and a passive articulated drawer; cameras, contacts, outcomes, saved-state resets and scripted controls. | Native Praxis behavior and adequate object motion within its forecast interval. |
| [Paired data pipeline](docs/training-data.md) | Command/forecast records, physics labels, split validation, execution accounting, scene replay and paired metrics. | Native CUDA sampling checks and independent forecast-label audit. |
| [Correction MLP](docs/corrector-implementation.md) | Masked residual, native record replay, source-balanced losses, checkpoints and one-update coordinator. | CUDA gradients, command influence, memory measurements and center-readout qualification. |
| [GPU execution plan](docs/gpu-execution.md) | Separate capture, native check and collection commands with explicit completion conditions. | Execution on an allocated Insomnia GPU. |
| [Autonomous study](docs/experiment-driver.md) | Nine source fits, source-only checkpoint selection, paired transfer evaluation and incremental outcome/media publication. | Completed native GPU fits and held-out results. |

The local tests use small tensors, scripted controls and synthetic policy outputs. Rendered tests exercise actual MuJoCo physics and camera images. Native model inference and adapter training remain GPU work. The autonomous worker connects source collection, exact replay checks, adapter updates, source validation and paired task evaluation. It verifies measured machine checks and proceeds without human annotation files. Simulator state supplies task-success measurements. Frozen CoTracker3 supplies differentiable point tracks and separately labeled forecast-error proxies. Independent object identity, visibility and projected-center accuracy remain measurement-validation work. The independently reviewed execution mode retains its separate evidence requirements.

The initial schedule uses three source regimes and three initialization seeds. Each fit receives up to 128 training executions and evaluates 32 held-out families per task. Each selected checkpoint begins evaluation immediately, and every completed pair saves outcomes and before-and-after media. These counts define the initial experiment; convergence, statistical precision and native runtime require measurement.

## Run the local checks

1. From the project root, clone Praxis and check out the revision recorded in [upstream.json](upstream.json).

   ```sh
   git clone https://github.com/runwayml/praxis-1-oss.git vendor/praxis-1-oss
   git -C vendor/praxis-1-oss checkout --detach 2042edf6f5512294f9242636ee1ce235153b96f0
   ```

2. Create a Python 3.12 environment and install the CPU dependencies. The requirements file installs the simulator from the Praxis checkout.

   ```sh
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-cpu.txt
   python -m pip check
   ```

3. Set the source and cache paths, then download the robot models. The simulator checks each file against its pinned SHA-256 hash and reuses verified copies on later runs.

   ```sh
   export PRAXIS_SOURCE="$PWD/vendor/praxis-1-oss"
   export PYTHONPATH="$PWD:$PRAXIS_SOURCE:$PRAXIS_SOURCE/packages/praxis-sim/src"
   export PRAXIS_SIM_CACHE="$PWD/.runtime/cpu-assets"
   python -c 'from praxis_sim.assets import ensure_assets; print(ensure_assets(download=True))'
   ```

4. In the same shell, run the integration suite and physical controls.

   ```sh
   python -m pytest tests -q
   python scripts/check_environments.py --seed 0
   python scripts/check_environments.py --seed 0 --render
   python scripts/check_environments.py --lift-motion-diagnostic --render
   ```

   Rendered checks require a working graphics context. Physics runs on the CPU. The local renderer uses the Mac graphics system. Praxis inference uses the cluster's CUDA runtime.

The opt-in `source-v1` scheme adds four target regions, ±22 mm position draws, varied distractors and ±15° approach yaw. The [experiment driver](docs/experiment-driver.md) documents the resumable cycle and qualification evidence. The [tracker implementation](docs/tracker-implementation.md) records source pins and CPU measurements.

## Inspect the task controls

Each row shows a scripted development control at its starting pose, after the 21 commands, and after the task's evaluation continuation. The lifting continuation raises the hand. The pushing and drawer continuations hold the final actuator targets while the scene settles.

![Scripted lifting, pushing and drawer controls](docs/assets/task-controls.jpg)

[View the animated controls](docs/assets/task-controls.webp). These controls establish reachable geometry, labeling and replay. Native Praxis trials supply the model results.

## Transfer comparisons

| Adapter fitting data | Lift test | Push test | Drawer test |
| --- | --- | --- | --- |
| Frozen Praxis | Paired reference | Paired reference | Paired reference |
| Lift only | New source scenes | Held-out task | Held-out task |
| Push only | Held-out task | New source scenes | Held-out task |
| Lift and push | New source scenes | New source scenes | Primary third-task transfer |

Each adapter keeps the same learned weights across its test columns. Source validation selects training settings and checkpoints. Held-out evaluation uses independently assigned scene families. The transfer claim concerns our additional adapter training. Original Praxis pretraining exposure requires separate documentation.

The current worker schedules the trajectory-trained MLP and its paired frozen reference. The agreed controls include a whole-frame RGB MLP and a successful-command action head with declared supervision. The RGB loss exists as a helper; its complete training and evaluation path remains open. The action head, shuffled-trajectory fits, doubled joint exposure and source-only width comparisons also remain implementation or execution work. Strong claims about intervention location require a specified action-space residual comparison. The source experiment driver preserves adapters, optimizer state, consumed attempts and source validation across interruption.

## Proposal and provenance

The current proposal is in the shared NNDL Project Proposal, dated December 9, 2026. The [earlier proposal PDF](docs/proposal/proposal.pdf) and [LaTeX source](docs/proposal/proposal.tex) preserve the earlier candidate-selection study. The current primary experiment uses one generated video–command pair per attempt.

World2Act supplies a close precedent for residual adaptation and held-out-task evaluation. Our study investigates projected object-position supervision from execution of the commands jointly generated with the predicted video. See the current proposal for the source-by-source comparison and the limits of the novelty claim.
