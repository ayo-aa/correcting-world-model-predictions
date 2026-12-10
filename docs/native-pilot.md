# Native source-development pilot

The pilot uses the released Praxis weights and the simulated Franka to collect one native command chunk per allocated start. It runs in one Python process on one, two or four visible GPUs. The multi-GPU path distributes feed-forward weights and computation across visible devices. The single-GPU path recomputes block activations during backward to reduce memory use. Both paths train the residual MLP through differentiable video replay with frozen Praxis and CoTracker weights.

The pilot uses a simulator-projected landmark from the observed starting frame to initialize CoTracker. CoTracker follows a material point in the imagined video. The projected object center supplies the provisional execution label. The resulting loss measures this engineering objective. Source annotations and an independent timestamp audit remain necessary for a scientific trajectory claim.

## Run the pilot

1. Set up the pinned Praxis and CoTracker sources, local weights, EGL rendering and simulator asset cache in the GPU environment.
2. Start the driver from the research repository root with the command below. Use a separate run directory for each GPU placement.
3. Read the JSON progress lines in the job log. The driver reports model loading, collection, replay, training and checkpoint publication. A failure preserves the raw record and previously published checkpoints.
4. To resume after interruption, use the same paths, configuration, placement and run directory. The driver restores the adapter and optimizer from the last published update.

```sh
python scripts/run_native_pilot.py \
  --run-dir "$RUN" --checkpoint "$PRAXIS_CHECKPOINT" --vae "$VAE" \
  --text-encoder "$TEXT_ENCODER" --sim-config "$PRAXIS_SOURCE/configs/sim_droid.yaml" \
  --tracker-source "$TRACKER_SOURCE" --tracker-checkpoint "$TRACKER_CHECKPOINT" \
  --updates 4 --seed 0 --width 64 --lr 0.001 --forecast-phase pre
```

The default schedule uses four fresh joint updates, each with one lift and one push. The two source tasks have equal weight. Each successive batch advances the scene and sampler seed by one. The initial width is 64. AdamW uses a learning rate of 0.001 and zero weight decay. The default native frame convention is pre-command. CoTracker uses six iterations and a support grid of six. These settings are provisional. The pilot stores the full allocated schedule in `plan.json` before model loading.

## What each gate checks

| Gate | Recorded result |
| --- | --- |
| Frozen generation and zero initialization | The first lift and push use the frozen weights through the same gradient-capable arithmetic path as replay. An identity hook preserves token values and selects that path. A separate ordinary native sampler call measures any resulting serving-profile difference on identical operands. The zero-output MLP must reproduce the collected native latents, sampled actions, both decoded camera views and returned commands exactly. |
| Scene replay | A fresh simulator restores the recorded state, executes the saved commands and reproduces starting observations, labels and the task outcome. Source fixture violations prevent a training update. |
| Gradient and optimizer step | The driver requires visible supervision, finite loss and a finite nonzero adapter gradient. It checks the adapter weights changed and the frozen models retained their parameter versions and received no gradients. |
| Updated execution | Immediately after the first update, the new adapter generates and executes another chunk on the first lift start with the same sampler seed. The comparison reports differences in returned pose, grip and forecast RGB, along with both outcomes. A measured difference can equal zero. |
| Later updates | Each subsequent source batch collects and executes commands with the latest adapter, verifies that same revision and then applies one fresh update. |

## Outputs and interruption handling

Each `update-NNNN` publication contains adapter weights, optimizer state and a cumulative consumption ledger after training. Its `metrics.json` records source attempts, loss, visible frames, gradient norms, adapter weight change, elapsed time and peak memory per GPU. The first update also saves lift and push GIFs with the native forecast beside its measured simulator frame. The `fresh-command-probe` directory contains the matched comparison and the updated lift GIF.

Every raw lift and push pair and the first updated lift pair remain available for inspection. Each attempt receives a summary before replay verification. The summary records success, visibility, contact, displacement and command variation from saved arrays. Each completed checkpoint also includes its two attempt summaries. The driver writes `complete.json` after the configured updates and probe finish. The complete file labels the results as source development. The pilot performs no final target-task evaluation.

The driver handles SIGUSR1, SIGTERM and SIGINT at stage boundaries. The cluster wrapper passes Slurm's absolute end time through the clean container environment. The driver also accepts `--wall-seconds` and chooses the earlier deadline. The allocation launcher uses a 180-second margin. Exit code 75 means the driver paused for resumption. An in-progress GPU call can outlast the remaining allocation. Published state stays consistent after a hard interruption. On restart, the driver reuses every complete raw execution and redoes any unpublished optimizer computation. A reserved call that lost its raw record receives a fresh attempt ID on retry. The report counts the earlier reservation as unconfirmed.

## December 9 request audit

The active multi-GPU diagnostic is job `14333782`, with two A6000s on one node for two hours. Slurm accepted an in-place reduction from four to two GPUs and preserved this job's submission, eligibility and priority-accrual times. The earlier request `14333649` was cancelled with user approval after inspection found a launch-path error in its stored batch script. The replacement stores an absolute-path `exec bash` wrapper. Future submissions must preserve this wrapper because Slurm stores the batch body in its own spool directory.

The two redirected H100 requests retain their original IDs and history. Each runs sixteen LP pilot updates. Each update uses one new lift execution and one new push execution, giving 32 training executions and one additional matched lift probe if all stages complete. Their scene schedules overlap on 15 of 16 families per task. The proposal's pilot uses sixteen families per task. Final training length still requires source-only validation evidence. The full study requires separate L, P and LP training, three seeds, matched controls and held-out evaluation. The pilot has no automatic promotion to that full protocol.
