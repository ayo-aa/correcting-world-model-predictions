# Whole-episode test with frozen Praxis

The question is whether an observed response changes full task completion through a forecast. The controller checks placement geometry and predicted contact. This experiment uses simulator measurements of movable objects and fixtures. A task prompt identifies any named colours. The physical setting changes at a known tick. Prior experience is supplied. Acquisition and recognition require separate evidence.

## Planned comparisons

Use the nine bowl and stack tasks in response_design.py. Run scene 23000 plus the task index and use a session seed of 1000 times the scene. The primary block uses settings 7 and 8 and the ordinary setting 0, with identical resets per method. Complete the grid with settings 1 through 6. Each task has one new layout in the first block. Additional blocks increment the layout number by 100. Keep each complete block separate. A software qualification uses a different layout outside the analysis.

For each case, give all policies the same native proposal on identical images and history. Execute the first 21 commands unchanged. Then keep the new delay and pad friction in force for the rest of the episode. Initialize and advance the arm delay with the issued arm commands, including those before the change. Keep a separate queue of original finger commands for the synchronization rule. Draw a fresh native plan after each 24 executed steps, using the resulting camera history and proprioception.

Use the single closing observation at source index 4 in the independent prior bank. We selected that movement because the object responds visibly to friction during closing. Give the matching probe to each method that uses feedback. For the wrong probe, change only delay and keep the probe identity and friction fixed. Every network averages positions and contact probabilities over the three previously selected checkpoints. No network updates during these episodes.

* Compare feedback with wrong, off, empty and timing. The first three share weights and differ only in the stored estimates. Empty uses the independently trained GRU without support. Timing uses the measured delay and the GRU trained with known delays.
* Compare with native, always advancing the arm by two steps, and always changing both arm and finger commands. The additional synchronization policy uses the measured delay to postpone finger commands. Its candidate set differs from the learned policies.
* Within each 24-step proposal, score two 12-step windows. At each window, record the requested path, initial measurements and predicted outcomes. Choose the first candidate predicted to place and release the required objects in the final four ticks. In ties retain the earliest candidate, starting with native. A failure to find a passing candidate also retains native. Use the four alternatives from the training data. The scorer never sees the future or the current simulator status.

## Outcomes and interpretation

Record whether the simulator registers success before the deadline. Where possible, check the target condition 15 ticks later. Separate late successes and count gains and losses on paired resets. Record the first command change, camera checks and physical replay. Keep all failures, including wrong objects. Stop an episode 15 ticks after success or at the time limit. Cache native policy outputs only for identical full input histories. All episodes use a fresh simulation reset. Report distinct episodes, paired starts, tasks and layouts. Summarize task differences after averaging conditions and layouts within a task.

The main contrast is matched against incorrect experience with the same network. A comparison to native assesses the value of deploying the entire controller. An advantage confined to synchronization would support a direct timing correction. A gain shared by the wrong and matched observations would leave attribution open. The fixed placement predicate can limit the effect of improved predictions when it seldom changes a command.
