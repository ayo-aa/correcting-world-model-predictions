# Praxis experience experiments

The native pilot updates a residual network inside the future-video branch. The timing experiments fit external predictors to recorded movements. Each approach has a separate training set, checkpoint, and evaluation.

## Estimate the motor response and test correction

The [paired motor measurements](../../measurements/praxis/motor/README.md) cover nine of Runway's simulated manipulation tasks. You can compute the results from the checked-in CSV files using NumPy. The [transfer protocol](JOINT_TRANSFER.md) describes how the recurrent observer learns from one movement to predict another under the same actuator response.

1. Run `python experiments/praxis_experience/motor_measurements.py analyze measurements/praxis/motor` from the repository root.
2. Compare the success rates for `learned` and `original` under `exact`. Each method receives the same 3,888 combinations of motor setting, layout and recorded plan.
3. To measure the value of memory, compare `learned_fixed` with `replaced_fixed`, then compare `learned` with `replaced`. The latter pair updates its motor estimates after twelve observations.
4. Check the ordinary arm separately. Each of the 648 ordinary queries runs with both possible histories.

With the first estimate held fixed, correct prior experience adds 119 completions over the replacement history. With the update, the difference falls to three. A controller that estimates the motor response from the current movement alone completes 2,451 trials after the update. The [memory protocol](BOUNDED_RECALL.md) details the matched histories, replacement logic and paired statistical analysis.

The source recordings come from the frozen policy under ordinary mechanics. We score each altered trajectory at the end of that recording. Of 294 net additional completions, 288 occur on recordings where Praxis originally succeeded. On unchanged arms the controller loses 62 net completions across 1,296 branches. The [camera study](JOINT_REPLAN.md) separately evaluates how observations of the changed trajectory affect subsequent Praxis decisions.

### Independent checks with the private archive

Each script reads the original recordings and saved models from an archive root. The public CSV analysis above runs independently of these inputs.

1. Set `ARCHIVE` to the directory containing the original `runs`, model fits and score files.
2. Run the checks from the repository root.

```sh
python experiments/praxis_experience/audit_recall_independent.py "$ARCHIVE"
python experiments/praxis_experience/verify_recall_behavior.py "$ARCHIVE"
python experiments/praxis_experience/audit_bounded_scalar.py "$ARCHIVE"
```

The first two checks reconstruct the earlier recall study's forecasts and outcomes. The third reconstructs the 25,920 writes in the eight-slot study and checks both assignments of the practice history. Each check stops on a missing input or inconsistent measurement.

## Run the tests

1. Follow the repository setup instructions for the pinned Praxis checkout and the CPU environment.
2. Install the analysis dependencies and run the test suite from the repository root.

```sh
python -m pip install -e '.[experience]'
python -m pytest tests experiments/praxis_experience -q
```

For a complete replay, set `PRAXIS_EXPERIENCE_INPUT` to the capture directory containing `settings.json`. Set `PRAXIS_RECORDINGS` to the archive root with the experiment subdirectories. Keep `PRAXIS_SIM_CACHE` set to the verified robot assets. Include the local repository root first in `PYTHONPATH` so that Python resolves the local scripts when the upstream checkout is present. Pytest reports the missing inputs for skipped checks. Keep private recordings and weights under the ignored `runs/` directory.

The [measurement tables](../../measurements/praxis/README.md) include results for each saved decision and instructions for regenerating the six tables from recordings.

## Reproduce the timing comparison

The experiment estimates a local hand endpoint from a source movement and commands for a different task. Each query covers twelve commands. The fit uses source scenes 2100 through 2131. Evaluation uses scenes 2200 through 2207. The eight physical query variants share the same starting state.

1. Set `BANK` to a directory containing the verified `experience-arm-v1`, `experience-tapes-v1` and `praxis-audit-14498238` exports. The reader also accepts the names `arm`, `tapes` and `audit`.
2. Set `DRAW` to the alternate export prepared by `sampler_replication.py`. Set `PANEL` to the separate sixteen-task export prepared by `timing_transfer.py`.
3. Choose a fresh output directory. Fit the models on the original source examples and reuse the same weights for each evaluation.

```sh
E=experiments/praxis_experience
OUT=runs/timing-replication
python "$E/learned_response.py" "$BANK" "$OUT/transfer"
python "$E/shared_timing.py" "$BANK" "$OUT/transfer" "$OUT/timing-weights" "$OUT/timing" --train
python "$E/shared_timing.py" "$BANK" "$OUT/transfer" "$OUT/timing-weights" "$OUT/repeat" --target "$DRAW"
python "$E/timing_transfer_score.py" "$PANEL" "$OUT" "$OUT/timing16"
```

The score files report millimetres. The two-task comparison measures hand position, the displacement between alternative actions, and distance from a constructed goal. The sixteen-task experiment measures how closely a corrected command sequence reproduces an undelayed execution. A nominal execution can fail the task. The event flag records any success within the twelve-command window.

## Verify the native correction

Use `scripts/run_native_pilot.py` with a fresh run directory, verified model assets and the pinned CUDA environment. The pilot records commands and both views, checks exact sampling replay, and updates only the residual adapter. The first update starts with a zero output layer. The next update uses fresh executions to measure whether gradients reach the input layer.

For the FP16 video decoder, `--loss-scale 65536` scales the backward pass and divides the weight derivatives by the same factor before the optimizer step. Set `NNDL_TRACE_GRADIENTS=1` to inspect the tracker, decoded images, video latents and adapter. Intermediate traces contain scaled derivatives. Parameter summaries contain unscaled derivatives. The optional `--rgb-control` enables a separate image-loss diagnostic if the combined trajectory gradient vanishes. Check the objective recorded in each metrics file before comparing runs.

The scripts named `stage_*.py` verify specific archived cluster releases by content hash. Reproducing those exact builds requires the matching release. An update on a training scene demonstrates that the adapter can influence a command. Test the frozen and corrected policies on unused scenes to evaluate transfer.
