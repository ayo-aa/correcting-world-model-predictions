# Running a source experiment

The default scheduled study now uses `study_mode=autonomous_initial`. It performs automatic source checks, trains and selects each MLP from source data, and immediately evaluates that frozen checkpoint. GPU work finishes after physical outcomes and publication images are saved. Human annotation remains an optional later audit of the forecast measurements. The manual source-evidence instructions below describe the separate `independently_reviewed` mode.

The experiment driver runs one source regime and training seed. It collects each checkpoint’s own commands and labels, runs the trajectory training coordinator and selects a checkpoint from source validation losses. The synthetic CPU backend exercises the same coordinator with a small arithmetic model. Its loss and success values describe the fixture.

## Run the CPU fixture

1. From the repository root, run `python scripts/run_transfer_experiment.py --synthetic --run-dir /path/to/new-run`.
2. Read `plan.json` for the complete executed allocation. The fixture declares six training attempts across three balanced lifting and pushing batches. The middle batch has zero visible frames.
3. Read `selection.json` for the selected batch boundary, adapter identity, validation loss and checkpoint path relative to the run directory. Each publication also includes the optimizer state, adapter, revision, execution count and cumulative consumption ledger.
4. To resume, run the original command with the same directory. The driver checks the saved plan and reuses captured attempts and recorded validation losses. It verifies the saved record digest before using a cached validation loss.

## Declare a native plan

The JSON plan mirrors the `plan` object inside the fixture’s `plan.json`. Pass the plan object itself to `--plan`. Each run specifies its regime (`L`, `P` or `LP`), training seed, immutable backbone ID, source backend ID, tracker revision, feature dimension and adapter width. Declare the AdamW options, including learning rate and weight decay. Optional absolute `replay_tolerances` specify allowed differences for forecast RGB, pose and grip. Omitted tolerances require exact agreement.

Provide a single frozen `families` map shared across the study. Each key identifies a scene family and each value assigns its split. The driver checks each start against that map. The study owner must group alternate views and related resets under the same family before scheduling them. A second check catches any task and scene seed assigned to multiple families.

List the training starts in `batches` and the source validation starts in `validation`. Each entry specifies `start_id`, `task`, `family_id`, `scene_seed` and `sampling_seed`. The declared `train_attempts` and `validation_starts` must equal their allocation lengths. Joint training uses equally many attempts per task in each batch. Choose the training counts, model dimensions, optimizer and batch boundaries for each proposed run through the study’s source-only development procedure.

The sorted `validate_after` array names training batch boundaries. Boundary zero evaluates the initialization. Later boundaries count completed allocations, including batches that contribute zero visible frames. When several scheduled boundaries share the same adapter identity, its earliest scheduled boundary supplies the candidate. Each distinct candidate executes the same allocated validation starts with fresh execution IDs. Selection averages scene losses within tasks and weights the source tasks equally. The earliest boundary wins an exact tie.

## Connect the native backend

Run `python scripts/run_transfer_experiment.py --plan PLAN.json --run-dir RUN --native-backend module:factory`. The factory accepts the plan dictionary and returns a backend with the following interface.

| Interface | Responsibility |
| --- | --- |
| `synthetic`, `source_id`, `device` | Identify the backend kind, immutable source revision and adapter device. |
| `qualifications` | Expose `scene_replay`, `sampling_replay` and `tracker_validation` after the corresponding checks pass. The backend owns the supporting evidence. |
| `set_revision(revision)` | Set the integer checkpoint revision for native replay and verification. |
| `collect(start, attempt_id, adapter, revision, identity, split)` | Execute one allocated start with the provided adapter. Persist the physical execution under its assigned ID before returning a qualified paired record. Preserve failures and empty supervision. |
| `recover(attempt_id, start, adapter, revision, identity, split)` | Return the original executed record from durable backend storage. Return `None` when its execution status is unresolved. |
| `replay(record, adapter)` | Produce the coordinator’s `ReplayOutput` with native forecasts, commands and differentiable tracker coordinates. |

Native operation requires a qualified frozen tracker, matching native sampler replay and scene verification for the collected records. The CLI reports these dependencies when a native factory is missing. Backend declarations identify the supplied qualifications. They do not establish scientific validation on their own.

## What persists after interruption

The driver locks the run directory and reserves each attempt ID before collection. When a process stops after reservation, the next invocation asks the backend for that same attempt. The study selects `replace_and_disclose` for unresolved reservations: it preserves an immutable unconfirmed-attempt record, assigns a new execution ID and reports the additional exposure. Other plans retain the original stop-on-unresolved behavior. A stale, incomplete or ineligible returned record stays available for inspection and prevents publication of that batch.

Each update starts from the last published adapter, optimizer and ledger. The coordinator applies the update to private state and claims the attempts in a private copy of the ledger. The driver flushes the new bundle and publishes it through one directory rename on the same filesystem. An interruption before the rename leaves the prior state authoritative. Recovery replays the saved records and can repeat computation. An interruption after the rename leaves the new adapter, optimizer and claims published together. A batch with zero visible frames publishes unchanged weights and optimizer state with its newly consumed attempts.

Use a filesystem that supports exclusive file locks, hard links, directory synchronization and atomic renames. The driver checks execution IDs and digests within the run. Retain the complete run directory when resuming. For independent training seeds, regimes and width trials, use separate run directories and the study’s shared family map.

### Native Praxis factory and qualification

This section describes the independently reviewed execution path. The autonomous study prepares a versioned receipt from measured machine checks and records independent human review as pending. It preserves exact scene and sampler replay requirements. It also checks tracker behavior on controlled images and finite nonzero gradients through the frozen sampler, decoder and tracker to the MLP.

The repository provides the native factory `nndl_research.native_backend:make_backend`. Each plan start supplies its observed exterior point in `query_xy_px`. A source-v1 start uses the environment family ID `TASK-source-v1-SEED`. The plan’s `native_backend` object supplies these fields.

| Fields | Meaning |
| --- | --- |
| `checkpoint`, `vae_weights`, `text_encoder`, `sim_config` | Supply the local Praxis model, VAE, text encoder and DROID simulator configuration paths. Optional `overrides` contains native config overrides as an array of strings. The driver enforces full first-call output, CUDA, BF16 and a reference decoder. Both attention towers use Triton. |
| `tracker_source`, `tracker_checkpoint`, `tracker_iterations`, `tracker_support_grid` | Supply the pinned CoTracker source tree, local weights and inference settings. The loaded tracker identity must equal the plan’s `tracker_revision`. |
| `scene_scheme`, `fixture_variant`, `scene_revision`, `forecast_phase` | Declare the geometry scheme, fixture and scene revision. Select `pre` or `post` from the audited native frame convention. |
| `attempt_store` | Supply a persistent directory for physical execution records. Each assigned attempt ID owns one directory containing the raw record and its qualified copy. |
| `qualification_limits` | For each named check, declare a `metric` and finite numeric `threshold`. Use `op=le` for an upper bound or `op=ge` for a lower bound. The binding includes these scientific criteria. |
| `evidence` | Supply entries for `phase`, `tracker` and `replay`. Each entry holds the `path` and `sha256` of a reviewed JSON evidence report. |

1. On the allocated GPU topology, run `python -m nndl_research.native_backend PLAN.json --load-runtime` to calculate the qualification binding. The computation reads the model and tracker files, simulator config and scene implementation. It includes the serving profile, source regime, family assignment, tracker settings and selected phase.
2. Record the source-only audit results in the three JSON reports. Each report supplies its `kind`, the resulting `binding_sha256`, its `source_starts` as task and family ID pairs, and named `checks`. Each check has a boolean `passed`, a written `criterion` and a `measurement_file` with its path and SHA-256 digest. Each measurement file names the binding, check and observations as `binding_sha256`, `check` and `observations`. Each observation supplies its task, family ID and a numeric reading under the metric name declared in the plan. Supply readings for every listed source family.
3. Supply the phase check `native_tick_alignment`. Supply tracker checks for `translation`, `disappearance`, `distractor`, `finite_image_gradients` and `annotation_agreement`. Supply replay checks `scene_replay` and `native_sampling_parity`. The loader verifies file hashes and compares each reading with its declared threshold. The reviewer checks the measurement procedure, annotations and interpretation against the study protocol.
4. From the native environment, run `python scripts/run_transfer_experiment.py --plan PLAN.json --run-dir RUN --native-backend nndl_research.native_backend:make_backend`. A changed report, weight file, phase or source boundary requires matching qualification evidence.

The factory loads one frozen Praxis policy, reference VAE and tracker. Every start uses a fresh first-call session and the current adapter. Once a raw record exists, recovery uses that same physical execution for its scene and sampler checks. Generated records must reproduce both camera forecasts, latent outputs and commands. A local receipt binds the resulting qualified record to the raw execution, qualification evidence and implementation. A changed cached record fails verification on resume. For a failed generation, the backend checks the empty execution and pre-call generator bytes and records `failed_inputs_verified`. The failure counts as one allocated attempt with zero supervised frames. A crash before the raw record reaches persistent storage leaves the attempt unresolved.

## Reviewing native study qualification

The following annotation workflow supports independent measurement validation. The autonomous initial study saves the necessary images and continues through training and physical evaluation. Completing this workflow later supports separately reviewed forecast claims.

The study worker captures 16 distinct training families per source task and hardware configuration. Each capture uses the observed target center in the staged frame as its query. The worker saves the original model outputs, commands, simulator record, stock-serving comparison and exact replay measurements. The tracker measurements describe its response to controlled translation, a distractor patch and a blank image. The native measurements report visible motion during the forecast interval and image gradients for that interval.

1. Under `source-qualification/<acquisition hash>/independent-source-readout`, give the reader the folder named for each attempt. Each folder contains the instruction, target landmark, query, observed frame, numbered imagined and executed frames, and an empty `annotation-form.json`.
2. For every numbered tick, have the reader identify each imagined target as `correct`, `missing` or `wrong_identity`. For a correct target, enter its center in `imagined_xy_px`. For an executed frame, enter `executed_visible` and the center of a visible target in `executed_xy_px`. Use `null` for an absent coordinate. Record the independent reader's identifier in `reader`.
3. Under `<evidence_dir>/<regime>/qualification-policy.json`, publish the regime, the source starts used for calibration and its qualification limits. Each entry in `source_starts` specifies a `task` and `family_id` assigned to that regime's training or validation set. Declare `mean_center_error_px` with an upper bound for `annotation_agreement`. Optional `stock_reference_limits` specifies maximum acceptable values for the measured stock-serving differences.
4. Under `<evidence_dir>/<reviewed binding hash>/`, publish `phase.json`, `tracker.json` and `replay.json` using the receipt format above. The worker writes the reviewed binding under `source-qualification/<acquisition hash>/qualification-bindings/`. In each annotation-agreement observation, supply `annotation_file` with the completed form's relative path and SHA-256 digest. The worker checks all image identities and ticks, then recomputes the mean Euclidean distance in pixels between correctly identified human centers and tracker predictions.

The binding includes the GPU model, count, compute capability, actual feed-forward module placement, CUDA build, NVIDIA driver, gradient profile, source scope and reviewed policy hash. A change to a source threshold reuses existing captures when the source allocation, runtime and acquisition settings match.

## Complete primary study worker

The allocation launcher runs `scripts/run_study.py` with `configs/study.json`. The three preserved requests share `runs/native-autonomous-20261209` under the cluster project root. Each worker performs measured source checks, fits an adapter, selects its checkpoint and immediately collects paired held-out evaluations. A filesystem lock assigns that complete unit to one worker. An incompatible hardware configuration leaves the saved unit intact and permits other eligible work. A worker can wait for a shared source check that unlocks its own remaining work. When every remaining fit already has a worker, an idle allocation exits. Human files never gate the autonomous path.

The configured primary study has lifting-only, pushing-only and joint adapters with three initialization seeds each. Each fit receives a maximum of 128 training executions, in batches of two. The joint fit allocates 64 executions to each source task. Source validation uses eight scene families per source task at batch boundaries 0, 4, 8, 16, 32 and 64. Every selected fit receives 32 held-out families per task for lifting, pushing and drawer evaluation. The allocation counts define the initial study. They establish neither convergence nor statistical power. The study preserves source-validation curves and uncertainty estimates for evaluating their adequacy.

The selector fixes the visible validation timestamps from the initial frozen policy. A candidate with a generation failure or missing reference-visible timestamps is ineligible for selection. A validation start with no initial visible support records a machine failure for that fit and permits other eligible work. The driver records every candidate's support, failures and outcomes. The earliest eligible checkpoint wins a tie in the equal-weight source validation score. The autonomous protocol freezes the full training schedule, code and family assignment before collection. Each fit freezes its selected checkpoint before its first target execution. The order covers lifting-only, pushing-only and joint training for seed zero, then repeats those regimes for seeds one and two. The independently reviewed mode retains its original requirement to select all nine checkpoints before transfer evaluation.

This worker implements the trajectory-trained MLP and its paired frozen reference. The whole-frame objective, successful-command action head and additional ablations remain separate implementation work. The frozen reference uses the same gradient-capable computation profile as the adapted model. Source artifacts separately record differences against released serving arithmetic.

## Measurement and publication outputs

The primary lifting predicate uses the released `PickColorBlock` rule. The intended block rises at least 5 cm for at least 0.25 seconds, with native wrong-block handling. The fixed 10 cm scripted raise makes this a staged grasp evaluation. The terminal 3 cm result remains a secondary diagnostic. The legacy `lift_height` configuration field remains available for older terminal-height protocols. The `lift_primary` field selects the new primary predicate. The secondary terminal diagnostic explicitly uses 3 cm.

Pushing requires the intended center to remain within a 3 cm goal radius during the final 0.25 seconds of 0.5 seconds of settling. Drawer opening requires at least 5 cm extension during that same final holding interval. The pushing and drawer thresholds are project-specific outcome definitions. Scripted controls verify successful and failed cases. Raw physics traces retain timestamps, object positions, contacts, drawer extension and block heights for subsequent audit.

The evaluator reports paired success changes in percentage points, rescued failures, lost successes and 10,000 family-clustered bootstrap resamples. It reports 2D pixel ADE and FDE, target identity and visibility coverage, a separately labeled image-diagonal penalty, missing-support bounds and actual motion. Independent annotations and their reviewed qualification remain necessary for forecast claims. Success and media collection can complete while those annotations are pending. Saved evaluation records can be scored later on a CPU without repeating the simulator executions.

The autonomous report separately labels its coordinate discrepancy as the frozen CoTracker point-tracking proxy. It compares the imagined tracked point with the simulator's projected object center at the registered execution rows. Independent imagined-target identity and visibility remain unverified. The report preserves out-of-bounds coordinates and reports unavailable proxy readings with reasons. The independently annotated ADE/FDE and identity scores remain separate fields. The automatic proxy supplies an initial numerical estimate whose interpretation depends on tracking and timing validity.

After every terminal pair, the evaluator publishes `evaluation/progress.json` and the study publishes `progress.json`. Both show designated, completed, pending and infrastructure-missing counts. Regime/task cells preserve the directional transfer comparisons. Pooled counts describe execution progress across the repeated registries. At the end of each registry, `physical-results.json` preserves machine outcomes and their original proxy scores. Later human annotation updates a separate combined report. Cross-seed aggregation groups runs by matching starting-context signatures. When hardware produces different starting contexts, the report preserves per-seed results and within-context summaries and marks a single combined estimate unavailable.

Every completed pair preserves its raw arrays and full-color animated PNG sequences. Publication exports include a four-panel animated PNG and GIF, first/middle/final native stills and a separately labeled final-continuation image. Each panel identifies the task, start, checkpoint, seeds, forecast phase and timestamp. Representative exports select the first registered example per task and observed paired outcome, including regressions and joint failures. The full population remains available.

The metric choices draw on [World2Act, Section IV and Figure 7](https://wm2act.github.io/papers/world2act.pdf), [D-JEPA, Appendix A.5](https://arxiv.org/html/2609.24749v1), [Task-Relevant Fidelity](https://codemasterzhao.github.io/world-model-as-simulator/) and [Aegis-VLA](https://arxiv.org/html/2611.33993v1). World2Act reports five runs. This study declares three. Aegis-VLA uses object positions measured in meters. This study's pixel displacement scores are image-plane measurements. Task thresholds and the missing-target penalty are declared adaptations.
