# Staged manipulation environments

Each attempt starts with the Franka hand near its target. In the default `legacy` scheme, the task seed selects the named block and perturbs the positions of all five blocks. The seed also translates the fixture by up to 1.2 cm along each table axis. The simulator constructs the Franka and Robotiq gripper from the project's pinned Menagerie assets. It reuses the released robot controller, color-block geometry and wrong-block checks. The hand moves into position through the robot controller. The constructor checks that the target is free of robot contact and that the drawer starts closed.

The three columns show the staged decision, the end of the 21-command development sequence and the end of the evaluation interval. The animation shows each scripted command. The panels label the phase and elapsed simulation time. [Animation](assets/task-controls.webp)

![Physical development controls for lift, push and drawer opening](assets/task-controls.jpg)

## Commands and task outcomes

Each native command supplies an absolute end-effector position in meters, a row-major rotation matrix and a grip value between zero (open) and one (closed). The simulator executes each command for 1/15 s using 34 MuJoCo steps. Each recorded observation carries the simulation time at which the camera and robot measurements apply. The scripted positive control uses object geometry to test each task. The negative control holds the staged hand pose and grip command for the same number of ticks.

| Task | Simulator action after the native commands | Provisional outcome |
| --- | --- | --- |
| Lift | The hand holds the last grip command and rises 10 cm along the world vertical over 15 ticks. | The named block finishes at least 3 cm above its staged height. The simulator also records the released 5 cm sustained lift and wrong-block flags. The primary height rule counts simultaneous lifts when the target qualifies. |
| Push | The robot holds its final actuator targets for 0.5 s. | The target center remains within the 3 cm goal disk through the final 0.25 s and stays on the table throughout the attempt. Each settling sample records horizontal distance to the goal center. |
| Drawer | The robot holds its final actuator targets for 0.5 s. | The drawer must already exceed 5 cm of extension when the command sequence ends and remain above 5 cm throughout settling. The only actuator commands control the robot. Contact between the gripper and handle supplies the opening force. |

The outcome field `task_shortfall_m` measures how far the attempt falls short of its task threshold. For lifting, it measures the remaining height at the end. For pushing, it measures the largest distance beyond the disk edge during the final hold. For the drawer, it measures the gap between the threshold and the smallest extension during settling. Each shortfall has a lower bound of zero. The push outcome also reports terminal distance to the disk center in `goal_distance_m`. Use the success flag to identify an off-table push or a drawer that exactly equals its strict threshold.

The drawer slides along the negative world x axis with 13 cm of travel. The model gives the slide joint a damping coefficient of 1 N·s/m and a friction loss of 0.28 N. The gripper can reach around the handle with open fingers. The wider fixture increases the drawer width by 2.8 cm and the handle width by 1.4 cm. Use `fixture_variant="wide"` to select it. The default geometry appears in all three tasks. Source-task checks inspect robot and block contacts with the fixture at each physics substep and flag drawer travel above 0.01 mm. Either event sets `source_training_eligible` to false. The attempt keeps its outcome and contact record. The drawer task always sets this field to false because it serves as a held-out transfer task.

## Camera measurements

The fixed exterior camera sits at (0.10, −0.55, 0.40) m and looks toward (0.53, −0.02, 0.10) m with a 70° vertical field of view. The camera renders 512 × 288 pixels. The second camera moves with the wrist. The environment projects the block center or the center of the drawer’s front face through the exterior camera. At each sample, the projection matrix maps homogeneous world coordinates to homogeneous pixel coordinates. Divide the first two coordinates by the third to obtain the column and row in the original exterior image.

When rendering is enabled, the environment checks the MuJoCo geometry identity at the nearest pixel to the projected point. A matching target geometry marks the point visible. A foreground gripper or another object at that pixel marks the point occluded. The fixture visibility flag checks whether any drawer-front pixel appears in the image. Both flags are unavailable in a headless physics run. Simulator labels apply to the physical execution. A separate visual tracker must locate the corresponding target in a model forecast.

## Run the controls

1. From the project checkout, activate the project environment and point the simulator at the verified Menagerie cache.

   ```sh
   source .venv/bin/activate
   export PRAXIS_SIM_CACHE="$PWD/.runtime/cpu-assets"
   ```

2. Run the CPU controls and the deterministic replay tests.

   ```sh
   python scripts/check_environments.py --seed 0
   python -m pytest -q tests/test_environments.py
   ```

3. On a host with a working graphics connection, check the camera observations and export the labeled demonstration.

   ```sh
   python scripts/check_environments.py --seed 0 --render --preview-dir docs/assets
   ```

## Connect a policy

Create `TransferEnv("push", seed=0, render=True)` and call `observe()` to obtain the staged observation. Save `snapshot()` before inference. The snapshot includes the MuJoCo integration state, joint and grip targets, task counters, and contact history. Restore it with `restore(snapshot)` in the same task, seed and fixture geometry. Calling `restore()` returns the simulator to its staged start.

For every generated row, save the current observation as the pre-command sample, call `step(pose12, grip)`, and save its return value as the post-command sample. The environment accepts the row count supplied by the native model. The development controls use the first-chunk length of 21 rows. The policy runner owns chunk-length and timeout checks. Call `finish()` once to apply the task continuation and collect the outcome. Call `close()` when the run ends.

## Development measurements

CPU checks covered seeds 0 through 4. All 15 scripted positive controls succeeded, all 15 negative controls failed, and all positive replays reproduced the final joint positions exactly. Both source tasks recorded zero fixture contact and zero drawer travel on those seeds. The following measurements use seed 0.

| Physical measurement | Positive control | Negative control |
| --- | ---: | ---: |
| Named block height gain | 9.896 cm | 0.000 cm |
| Final distance to the push goal | 0.851 cm | 9.500 cm |
| Final drawer extension | 8.905 cm | 0.000 cm |

For seed 0, replay reproduced the joint positions and the exterior and wrist RGB bytes at every saved observation across all three tasks. The Apple M4 renderer showed the drawer front in all 335 source-task frames and the drawer landmark in all 150 drawer-task frames. All 15 staged target points were visible. The projected block center was occluded in three of the 185 lift frames. The drawer moved 23.48 to 24.40 exterior pixels during the scripted command interval across seeds. The lift block moved only 0.41 to 0.43 pixels over that interval because the hand raised the block during the continuation. This limited native motion matters when interpreting forecast errors for lifting.

A separate lift-motion diagnostic tests whether the gripper can move the block during the first 21 commands. The hand closes around the block and raises it during the final ten commands. Across the same five seeds, the block moved 18.13 to 18.51 exterior pixels within 1.40 s. At seed 0 the block rose 7.71 cm and moved 18.47 pixels. The rendered target point remained visible in all 110 samples. Run `python scripts/check_environments.py --lift-motion-diagnostic --render` to repeat the measurement. Native Praxis command motion requires a separate GPU trial.

The seed-0 wide drawer opened 8.905 cm with the scripted positive control. These small development checks establish reachable geometry and exercise the proposed predicates. The study still requires a frozen scene-family split, independent forecast measurements and native policy trials before it can estimate transfer performance.

## Varied source scenes

Select `scene_scheme="source-v1"` for lifting or pushing. The default `legacy` scheme reproduces the earlier controls and supports drawer evaluation. The varied scheme defines each physical family by task and scene seed. Repeated sampling seeds, policy checkpoints and views of that geometry share its family ID. Four target regions distribute families across the workspace. Each region contains several independently drawn scenes.

| Geometry | Lifting | Pushing |
| --- | --- | --- |
| Target-region centers, world (x, y) in meters | (0.46, 0.00), (0.51, 0.09), (0.53, 0.00), (0.46, 0.11) | (0.45, 0.02), (0.48, 0.10), (0.50, 0.00), (0.45, 0.12) |
| Target position | Each axis varies uniformly by ±2.2 cm around its region center. | The same range applies around each pushing center. |
| Approach | The finger axis varies by ±15° around its home orientation. | The finger axis and the 9.5 cm push direction rotate together by ±15°. |

The seed modulo four selects the region. The simulator draws each distractor center from x = 0.34 to 0.72 m and y = −0.11 to 0.28 m. It rejects candidates within 11.5 cm of another block center. For pushing, it also rejects candidates within 10 cm of the approach and push path. The path extends from 6 cm behind the target to 13 cm ahead of it. The sampler allows 400 candidate draws to place four distractors. A scene that exhausts those draws raises an error before policy inference. A start with more than 2 mm of hand-position error or 2° of hand-rotation error also raises an error. Rendered starts require a visible target point and drawer front. Record excluded scene seeds before assigning policies to the paired evaluation.

Snapshots record the scheme, scene seed, physical family, region, target and distractor coordinates, goal coordinates, fixture offset, wrist angle and rejected candidate count. Older snapshots use the legacy scheme. The collector's assigned split should place each physical family in one partition. Development seeds 0 through 15 supply the source checks below. Reserve fresh scene seeds for the final test population.

| Measurement across the 16 seeds per task | Lifting | Pushing |
| --- | ---: | ---: |
| Positive controls meeting the task outcome | 16/16 | 16/16 |
| Negative controls meeting the task outcome | 0/16 | 0/16 |
| Successful replays with exact sampled joint positions | 16/16 | 16/16 |
| Target visible at staged start | 16/16 | 16/16 |
| Sampled frames with the drawer front visible | 592/592 | 480/480 |
| Maximum staged hand-position error | 0.024 mm | 0.041 mm |
| Maximum staged hand-rotation error | 0.247° | 0.220° |
| Distractor candidates rejected during placement | 84 | 129 |
| Positive control outcome range | 9.84–9.90 cm of height gain | 0.81–1.55 cm from the goal center |

All 32 scenes passed the geometry checks. The 32 positive controls registered robot contact with their target and zero fixture contact or drawer travel. The sampled wrist offsets spanned −13.38° to +13.39°. The scripted tests establish physical reachability and camera visibility for these seeds. Native forecast and command measurements require their own trials.

1. From the prepared project environment, run the varied source controls for one development seed.

   ```sh
   python scripts/check_environments.py --scene-scheme source-v1 --seed 7 --render
   ```

2. To designate the target for collection, render the query picker using the same task, seed, scene scheme and fixture geometry.

   ```sh
   python scripts/preview_transfer_query.py --task lift --scene-seed 7 \
     --scene-scheme source-v1 --fixture-variant standard \
     --checkpoint-config /path/to/checkpoint/config.json --output /path/to/new/query.html
   ```
