# Paired decisions for the correction study

One directory holds one policy call from an allocated starting scene. The collector writes `metadata.json` and `arrays.npz` through `save_record(directory, Record(metadata, arrays))`. The loader opens numeric arrays with pickle disabled. Run the following command from the repository root to check a saved decision.

```sh
python scripts/validate_training_record.py /path/to/decision --require-replay
```

## What the collector supplies

| Metadata fields | Meaning |
| --- | --- |
| `schema_version`, `attempt_id`, `start_id`, `family_id`, `split`, `task` | Use version 1 and a globally unique execution ID. Give matched decisions the same allocated start ID across policies. All seeds and views of one reset family share its assignment. The supported splits are `train`, `validation` and `test`. The task codes are `lift`, `push` and `drawer`. |
| `sampling_seed`, `image_hw`, `native_horizon`, `generation_status` | Record the allocated nonnegative seed, tile dimensions [height,width], and planned number of forecast rows. Mark the native pair as `generated` or `failed`. |
| `instruction`, `target_id`, `query_target_id`, `label_target_id`, `landmark` | Record the instruction and identify the same object in the pre-action query and execution labels. Describe the physical landmark that supplies the projected point. |
| `camera_id`, `calibration_id`, `visibility_rule`, `forecast_phase`, `hz` | Identify the fixed exterior camera, the calibrated image transform, the occlusion rule, the audited native frame convention (`pre` or `post`) and the control frequency. |
| `scene_revision`, `base_checkpoint`, `adapter_revision`, `tracker_revision`, `preprocessing_revision`, `sampler_settings` | Supply immutable revision identifiers and the settings that generated the pair. Include geometry parameters, target mapping and software versions in the saved scene description. |
| `termination_reason`, `success`, `goal_distance`, `failure_reason` | Record why execution ended and the outcome after the task's declared continuation. Give a reason for each failure and define the distance unit in the task protocol. |
| `scene_status`, `sampling_status` | For each component, specify `complete` or `incomplete`. For a complete component, provide its versioned `*_state_format` and name the saved numeric payloads in `*_state_fields`. Prefix each array name with `scene_` or `sampling_`. For an incomplete component, describe the missing information in `*_incomplete_reason`. |

The collector saves physics integration state, controller state, task state, reset configuration and any extra state required by the restore implementation. It also saves the sampler's noise tensors or the full state of every generator used by that sampling path. The producer must demonstrate that restoring both components reproduces its execution and generated commands. The file validator checks declarations, field presence and numeric validity. Native replay requires a separate numerical comparison.

| Numeric arrays | Shape and convention |
| --- | --- |
| `forecast_rgb`, `command_pose`, `command_grip`, `command_tick`, `forecast_tick` | Save all T exterior forecast tiles as uint8 RGB with shape (T,H,W,3). Save all decoded command poses (T,12), grips (T,) and integer ticks (T,). Save additional model inputs or full native multiview output when replay requires them. |
| `history_exterior_rgb`, `history_wrist_rgb`, `history_pose`, `history_grip`, `history_tick`, `query_xy_px` | Save K observed RGB frames per view, observed poses (K,7), grip, and ticks. Supply the designated point (x,y) from the final pre-action exterior frame. The saved exterior history uses the reporting tile coordinates. Preserve original network inputs in extra state arrays whenever preprocessing changes them. |
| `executed_row`, `pre_tick`, `post_tick`, `pre_rgb`, `post_rgb` | Save the executed prefix from row zero through row n−1. Save both exterior observations for each row, including the final post-command frame. Each command advances one tick. The forecast tick equals its command tick for a pre-command forecast and the following tick for a post-command forecast. |
| `world_to_pixel`, `target_xyz`, `target_xy_px`, `executed_visible`, `contact` | Supply a fixed 3×4 projection matrix from world coordinates into the saved tile, with positive depth in front of the camera. At each matched forecast tick, record the world landmark (n,3), its projected point (n,2), target visibility and target contact. Both masks have boolean dtype. For points with undefined projection, store finite placeholder coordinates and set visibility to false. |

When generation times out or a command contains a nonfinite value, call `failed_generation_record(metadata, starting_arrays, reason=...)` before execution. Pass the saved history, projection, pre-action query and restore payloads. Include the failing field and row in the reason when available. The helper creates empty output arrays, records a failure and preserves the declared horizon. A failed generation contributes one allocated start, zero forecast frames and zero scene loss. A generated pair that executes zero rows retains its complete valid forecast. Capture generator state before the call so a timeout still has a reproducible starting context.

The collector associates every execution label with the observed phase of its native forecast. The saved pixels use (x,y) coordinates with origin in the upper left. Structural checks recompute projected coordinates on visible frames. Native collector tests must establish landmark identity, phase, occlusion and calibration against observed scenes. The earlier episode recorder saves pre- and post-command images and command prefixes. Creating version-one training records requires a new collection because the legacy archive omits the restore payload, sampler state, history and visibility labels.

## How training uses the records

1. Assign each scene family to a split before sampling seeds and retain the same family map for each regime.
2. Pass all allocated attempts and the frozen map to `validate_cohort`. Regime L uses lifting for learning and validation, P uses pushing, and LP uses both. All three can evaluate drawer opening on final test families.
3. Call `claim_training_batch` with the current adapter revision and a durable SQLite ledger before the optimizer step. Supply equally many attempts per source in each joint training batch. Keep successes, failures and attempts with zero visible frames. A false return counts the executions and directs the trainer to skip the entire optimizer step. Following a crash after a claim, collect a fresh batch.
4. Pass the locked start IDs and each checkpoint’s own executions to `select_source_checkpoint(candidates, assignments, regime=..., allocated_start_ids=...)`. Map each checkpoint step to its revision and a sequence of (record, scene loss) pairs. Compute each loss from the commands and labels in that execution. The selector checks revisions, unique execution IDs, complete allocation, and matching saved contexts and sampling inputs across candidates. For trajectory loss, include the zero loss from each scene with empty visibility. The selector averages scenes within tasks and gives each source task equal weight. The earliest checkpoint wins an exact tie.

## What the scores measure

`trajectory_scores` returns metrics for one scene. Conventional average displacement error uses correctly identified, measurable predictions on executed-visible frames. Coverage divides that frame count by all executed-visible frames. The study's penalized score assigns the image diagonal, sqrt(W² + H²) pixels, to each missing or wrong imagined target on a visible frame. Final displacement error uses the last native frame. Empty denominators produce explicit flags and null values. Average scene scores within each task and report excluded scenes.

`paired_success` receives two boolean outcome maps for the same designated starting IDs. It counts successes and failures shared by both methods, rescued baseline failures and lost baseline successes. The percentage-point effect equals `100 × (rescues − losses) / starts`. Record policy timeouts and invalid commands as failures. Handle infrastructure interruptions through the study's paired rerun procedure before supplying either outcome.

## How to select the pre-action point

1. Run `python scripts/preview_transfer_query.py --checkpoint-config /path/to/checkpoint/config.json --task push --scene-seed 0 --output start.html` with the pinned Praxis source on your Python path.
2. Open the local HTML file and click the designated landmark on the exterior image. The picker uses the tile dimensions, aspect tolerance and resizing rule from the checkpoint configuration.
3. Copy the displayed `--query-xy X Y` into the collection command for the same task, checkpoint and scene seed. The point identifies a pixel center, with the origin at the upper left.

## How to verify the saved simulator execution

1. Run `python scripts/replay_transfer_scene.py /path/to/record --verified-output /path/to/new-copy` with the same simulator, renderer and pinned Praxis preprocessing code.
2. Inspect the reported number of executed rows and the sampling status. The check restores the saved initial physics and controller state in a fresh environment, then executes the saved prefix and continuation. It compares both starting camera views, the reporting tile, target identity, image pairs, ticks, visibility, contact, projected and world coordinates, and final outcomes.
3. Use the verified copy for subsequent native replay checks. Exact image comparisons depend on the renderer. The checker accepts absolute differences of 1e-10 metres for world positions and 1e-7 pixels for projection. Simulator verification marks the scene complete. Sampling retains its recorded status until native regeneration establishes parity.
