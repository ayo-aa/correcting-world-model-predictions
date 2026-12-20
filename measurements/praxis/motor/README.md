# Motor correction measurements

These CSV files record simulated execution of frozen Praxis command sequences under changed joint actuators. The main comparison contains 3,888 exact-return queries from 648 paired histories on 108 layouts. The ordinary-arm control contains 648 queries. Each query runs with both histories, which gives 9,072 rows in `outcomes.csv`. Each row contains three binary endpoints for nine controllers.

`layouts.csv` maps an anonymous layout ID to its task, simulation seed, native outcome, recorded cutoff and full task deadline. The 108 native recordings contain 79 successes. Collection ends at the earlier of the task deadline and fifteen ticks after native success. This rule ends 74 recordings before the full task deadline. Every replay uses its reference recording's cutoff. The exported values contain simulated measurements and identifiers.

## Reproduce the analysis

1. From the repository root, install NumPy in your Python environment.
2. Run the analysis command to print the complete JSON result.
3. Run the tests to verify the published totals and uncertainty intervals.

```sh
python -m pip install numpy==2.2.6
python experiments/praxis_experience/motor_measurements.py analyze measurements/praxis/motor
python -m unittest discover -s experiments/praxis_experience -p test_motor_measurements.py
```

The script uses the repository's `bounded_stats.py` and `response_design.py`, whose analysis dependencies consist of NumPy. Python 3.11 or later is required. The optional `--out PATH` argument saves the JSON to a new file. The report includes success, one-second confirmation, continuous success, per-task rates, paired wins and losses, and confidence intervals. Each difference uses probability units. Multiply the difference by 100 to obtain percentage points.

## Read the measurements

For exact returns, `query_id` ranges from 0 through 5. History `query_id % 2` contains the matching old setting. The other history contains its replacement. Adjacent query IDs share a target layout, and the three pairs use different tasks. The analysis selects the matching history for each exact query. The `replaced` and `replaced_fixed` comparisons select the other history for the same query.

For ordinary mechanics, `query_id` is 10. Both histories are valid controls. The analysis averages their outcomes within each query for inference. Totals and discordances retain both history-conditioned branches, giving 1,296 branches from 648 queries.

The `success` flag records the simulator's first completion by the recorded cutoff. The `confirmed` flag requires success and a valid physical goal condition fifteen ticks after first completion. The `continuous` flag requires the physical goal condition throughout that interval. The controller runs at 15 Hz, and every endpoint retains failed queries in its denominator. A reference success tick of `-1` denotes failure.

| Controller | Recorded behavior |
|---|---|
| `original` | The controller executes the recorded requests with zero correction. |
| `local` | The controller estimates the response after two measurements and refits after twelve measurements. |
| `learned` | A learned rule combines stored estimates with the two-measurement local estimate, then refits after twelve measurements. |
| `scales` | A physical likelihood combines stored estimates with the local estimate, then refits after twelve measurements. |
| `local_fixed`, `learned_fixed`, `scales_fixed` | Each controller keeps its initial estimate through the continuation. |
| `wait` | The controller sends twelve unedited requests, then uses a physical fit with effective noise 0.002 radians. |
| `wait001` | The controller sends twelve unedited requests, then uses a physical fit with effective noise 0.001 radians. |

All methods observe the same initial sensor noise, whose standard deviation is 0.001 radians. Effective likelihood noise controls the physical estimator's tolerance for model error. The source policy weights remain fixed, and later requests follow the archived plan.

The default analysis uses 20,000 bootstrap draws and seed 910621. The primary interval resamples whole history pairs while preserving both directions and all target queries. The crossed interval also resamples the twelve layouts within each of the nine tasks, then normalizes weights within each task. Both intervals condition on the fitted networks and observed practice pool. Task identities remain fixed. `crossed_valid` records the number of draws with represented layouts in every task.

## Regenerate from the private archive

1. Set `MOTOR_RUNS` to the private directory containing the completed `bounded-roll-0-v2` through `bounded-roll-3-v2` folders and `critic-scenes-a6-v1`.
2. Export the measurements into a fresh directory.
3. Verify the exported analysis against the completed private score report.

```sh
python experiments/praxis_experience/motor_measurements.py export "$MOTOR_RUNS" /tmp/praxis-motor-export
python experiments/praxis_experience/motor_measurements.py verify /tmp/praxis-motor-export "$MOTOR_REPORT"
```

`MOTOR_REPORT` identifies `bounded-task-results-v2.json`. The exporter checks the completed archives' recorded file digests and source identities before selecting the public columns. Verification compares every existing total, paired effect, task effect, discordance and interval for these three endpoints and two conditions. The exporter carries only the fields described here into the CSV files.
