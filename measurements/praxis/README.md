# What the Praxis experiments measure

Each CSV contains the observations behind one comparison. You can inspect the tables with a spreadsheet or with Python's standard library. The [experiment guide](../../experiments/praxis_experience/README.md) covers training and simulation. The section on regeneration below lists the private inputs for rerunning the analyses.

## Variation across complete episodes

[draws.csv](draws.csv) pairs the same task and scene across two runs of frozen Praxis. Each task contributes four pilot, 32 training and eight evaluation starts. The first run used H100 NVL devices. The second used an H100 PCIe device and added 101 to each sampling seed. The paired episodes share initial hand and object coordinates, object names and pooled camera values. Both runs passed replay checks for the state and success tick.

The first run succeeded in 32 of 88 episodes. The repeat succeeded in 28. Fourteen starts succeeded twice, 42 failed twice, 18 lost success and 14 gained success. These counts include development scenes. For held-out results, select `split=eval`. The evaluation subset has six and seven successes in 16 episodes. Keep both runs paired by scene during analysis. Both the device and the sampling seeds changed.

## Video and action sampling at the same decision

[branches.csv](branches.csv) covers 18 tasks, three layouts per task and two successive policy calls per layout. Each call combines two video draws with two action draws. A fifth draw repeats the first. Only the first branch supplies the history for the next call. The five comparisons per call share inputs and several share outputs. Average within the call and layout before computing the task mean.

- Rows with `factor=video` hold the action noise fixed. The forecasts differ in all 216 comparisons. The sign of the dot product between forecast and observed pixel changes gives the alignment score. A positive sign favors the original pairing, a negative sign favors swapping the two forecasts and zero gives a tie. The score pools both camera views over frames 3, 9, 15 and 21. The original pairing wins 164 times before each command and 154 times after each command.
- Rows with `factor=action` hold the video noise fixed. All 216 comparisons have identical final video latents and identical sampled video frames. The commands differ in every pair. The mean distance between gripper paths is 7.95 mm. Each path score averages the pinch-point distance over 24 executed commands. The object score takes the largest distance across objects at each step. The mean distance at the last step is 9.43 mm.
- Rows with `factor=repeat` reproduce every recorded latent, sampled frame, command sequence and final state in 108 checks. The column `different_status` records any difference in the success flag over time. The column `different_end_status` compares only the final flag.

Suppose a predictor gives both members of a pair the same output. The triangle inequality puts a lower bound on mean error equal to half the distance between the outcomes. The gripper bound is 3.97 mm for these equally weighted action pairs. A predictor that also reads the candidate action can make distinct predictions.

## Reusing a timing estimate on a different task

[leads.csv](leads.csv) gives the command advance selected from a source movement. Each calibration uses hand positions after commands 3, 6 and 12. The two source tasks supply eight movements each. Three fits reuse those 16 movements. The direct estimator has no fitting step, so its values repeat across fit seeds. Each model sees the same target commands. Only the evaluator reads the imposed delay and the resulting target motion.

[delays.csv](delays.csv) contains 96 target decisions at five delays. The 16 target tasks come from the video and action experiment after excluding the two source tasks. Each row averages over the same source movements and fits.

| Method | Input and operation |
| --- | --- |
| `last` | Use the last requested hand position and leave the arm commands unchanged. |
| `prior` | Apply a fitted distribution over command ages without the measured response. |
| `original` | Use a learned residual on the full vector of timing discrepancies. |
| `linear`, `shared` | Score every candidate age with the same three coefficients or the same 80-parameter neural network. |
| `direct` | Choose the integer delay that minimizes squared distance to the three observed positions. |
| `held_shared`, `held_linear` | Reuse the learned weights with the first arm command as the initial condition for position and scale. |
| `scale_only`, `held_only` | Change only the scale calculation or only the padded position in the shared network. |

The first-command variants are follow-up analyses. The original fit used delays of zero, two and four ticks. At a delay of seven ticks, the shared network chose five ticks in 37 of 48 fit and movement combinations. Matching the initial condition changed all 48 choices to seven ticks. The soft prediction can still assign weight to several ages.

- The endpoint, effect and regret columns score four distinct commands. Endpoint error measures the final hand position. Effect error measures the difference between each pair of predicted and observed displacements. Regret measures the excess distance to four constructed hand goals relative to choosing with the actual outcomes.
- The control columns use the first proposal. The controller keeps its first arm command and grip requests, then advances the remaining arm sequence. The hand and object columns compare the final positions with the same proposal under zero delay. The object column averages over objects. An undelayed trajectory can fail the task.
- The event rate measures a success flag at any point within 12 commands. With a seven-tick delay, the direct estimate restores the flag in two button-press decisions. Each task needs a complete episode evaluation to support a claim about completion.

## The one-update pilot

[forecasts.csv](forecasts.csv) pairs both forecasts with each of the two observed lift paths. Each row fixes one physical path and a pre-command frame. The static prediction keeps the block at its starting pixel. The frozen and updated predictions use CoTracker3 on the generated video. The coordinates come from the exterior view. The simulator supplies the projected block center and contact flag. The push has a frozen forecast only. Empty cells denote an unavailable prediction.

The training update used the first lift and push. The second lift reuses the initial state, history, instruction and both random number streams. Praxis jointly generated each lift forecast and its commands. The update changed both outputs. Scoring both on a common path isolates the scoring reference. The tracking target and frame convention still require independent validation.

[grasps.csv](grasps.csv) samples the simulator after each command. Praxis supplies commands 1 to 21. The evaluator raises the hand 100 mm over commands 22 to 36. Success requires the correct block to rise at least 50 mm for four consecutive commands. Both trials first meet the hold rule on command 30. This protocol measures whether a grasp survives the scripted raise.

## Regenerate the tables

1. From the repository root, follow the [setup instructions](../../README.md#run-the-local-checks) and install the [analysis dependencies](../../experiments/praxis_experience/README.md#run-the-tests).
2. Set `BANK` to the folder containing the private recordings below. Set `FIT` to the directory with the `transfer` and `timing-weights` checkpoints. Set `SCORES` to the archived output of `cross_score.py`, or regenerate that output from the raw branches.
3. Run the following commands in one shell. Choose a new output directory to preserve any earlier results.

```sh
set -e
E=experiments/praxis_experience
OUT=runs/reproduce-praxis
mkdir -p runs
mkdir "$OUT"
CROSS="$BANK/experience-cross-v1"
PANEL="$BANK/experience-timing-transfer-20261220-v1"
PILOT="$BANK/praxis-split-14537411"
DECODER="$BANK/decoder-scale-14537426"
python "$E/compare_draws.py" "$BANK/praxis-audit-14498238" \
    "$BANK/experience-resample-14498071/audit" "$OUT/draws.csv"
python "$E/compare_branches.py" "$CROSS" "$SCORES" "$OUT/branches.csv"
python "$E/timing_transfer_score.py" "$PANEL" "$FIT" "$OUT/timing" --original "$CROSS"
python "$E/compare_delays.py" "$OUT/timing/paired.npz" "$OUT"
python "$E/compare_forecasts.py" "$PILOT" "$DECODER" "$OUT/forecasts.csv"
python "$E/compare_grasps.py" "$PILOT" "$OUT/grasps.csv"
for table in measurements/praxis/*.csv
do
    cmp "$table" "$OUT/${table##*/}"
done
```

The comparison checks for byte equality with the saved tables. Different numerical libraries can change the last digits. Inspect any differences before interpreting the results. To recompute the branch statistics from source, run `python "$E/cross_score.py" "$CROSS" "$SCORES"` with a fresh score directory before the branch comparison. The model weights, source recordings and simulator assets stay outside Git.
