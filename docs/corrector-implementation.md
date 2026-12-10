# Future-video token correction

The corrector changes the developing visual representation of the chunk that Praxis will return. A single MLP maps each selected token through a linear layer, GELU and a second linear layer. It adds the result to that token. The output layer starts at zero. The default bottleneck has 64 units. The DROID configuration has 3,072 features per token, which gives the default adapter 396,352 parameters. The adapter computes its residual in its parameter dtype and returns tokens in their input dtype.

## Encoder integration

The integration uses Praxis commit `2042edf6f5512294f9242636ee1ce235153b96f0`. In `EncoderTower.forward_chunk_causal_gen`, Praxis projects the register, anchor, text and video inputs. It modulates the noised video tokens with each chunk's timestep. The corrector receives the flattened modulated video tokens at this point. A boolean mask selects the last chunk in the noised window. At depth zero the mask selects the entire noised window. At greater depths it preserves earlier noised chunks and the separate clean context. The encoder next concatenates the registers, anchor, text, noised video and clean video. Both the transformer and the action expert's embedding input see the corrected sequence. [Pinned encoder implementation](https://github.com/runwayml/praxis-1-oss/blob/2042edf6f5512294f9242636ee1ce235153b96f0/praxis/backbone.py#L905-L1038)

The `correct_native_encoder` context manager installs the adapter on one exclusively owned encoder and restores its methods on exit. It supports sequential, uncached calls. The native replay helper invokes the original sampler body with gradients enabled. The sampler uses the recorded seed, step count and text guidance. The default settings run two Euler steps and return the final video latent and normalized actions. Praxis moves sampler inputs to the policy's device and dtype during setup. [Pinned sampler](https://github.com/runwayml/praxis-1-oss/blob/2042edf6f5512294f9242636ee1ce235153b96f0/praxis/model.py#L302-L451)

The native session's sampling and video decoding methods use inference mode. The policy's sampler and VAE's float decoder also carry gradient-disabling decorators. Replay calls their underlying bodies outside inference mode and uses the reference VAE. It restores the preceding clean latents for decoding, selects the final native action rows, and trims the decoded sequence to the returned command count. The result is floating RGB with shape `[time, 3, height, width]` and values between zero and one. Use the exterior tile and the same pre-action query and pixel scale as the execution record. [Pinned session decoding](https://github.com/runwayml/praxis-1-oss/blob/2042edf6f5512294f9242636ee1ce235153b96f0/praxis/pipeline.py#L529-L554) and [pinned float decoder](https://github.com/runwayml/praxis-1-oss/blob/2042edf6f5512294f9242636ee1ce235153b96f0/praxis/vae.py#L1497-L1521)

The pinned DROID configuration fixture sets `clean_only_conditioning=false`. The action expert can therefore read the noised tokens. The GPU check tests whether a reproducible perturbation changes the returned Cartesian poses or gripper commands after clipping, denormalization and frame conversion. [DROID configuration](https://github.com/runwayml/praxis-1-oss/blob/2042edf6f5512294f9242636ee1ce235153b96f0/tests/data/praxis-1-droid.json#L131) and [action expert](https://github.com/runwayml/praxis-1-oss/blob/2042edf6f5512294f9242636ee1ce235153b96f0/praxis/action_expert.py#L924)

## Training record and update

After tracker qualification, pass the differentiable positions of the instructed object to `SceneTrajectory.from_record(record, predicted_xy_px)`. The method validates the record and selects its executed rows from the complete native forecast. The loss uses every executed-visible timestamp and detaches the execution labels. For a tile of width W and height H, divide horizontal coordinates by W−1 and vertical coordinates by H−1. Smooth L1 uses beta one and averages the two coordinate errors, then the eligible frames in each scene. A scene with no eligible frames contributes zero. The batch loss averages the allocated scenes within each task and gives each source task equal weight. Its counts include every execution.

The training coordinator processes one allocated batch at the current adapter revision. The call below supplies the optimizer, family assignments, consumption ledger, checkpoint destination and replay function. A generated record calls `replay(record, adapter)`. The callback returns a `ReplayOutput` with the complete native exterior forecast in uint8 RGB, Cartesian poses, gripper targets and differentiable tracker coordinates in exterior-tile pixels. When the record includes a wrist forecast, supply the full wrist sequence in `forecast_wrist_rgb` for the same replay comparison. Reproduce the commands from the stored sampler inputs and live weights. Compute the coordinates from floating RGB before conversion to uint8. Qualification of the tracker requires source data and remains pending.

```python
from nndl_research.correction import train_fresh_batch

result = train_fresh_batch(
    adapter=adapter,
    optimizer=optimizer,
    records=source_records,
    assignments=locked_families,
    regime="LP",
    revision=current_revision,
    backbone_id=backbone_id,
    ledger=ledger_path,
    checkpoint=next_checkpoint_path,
    replay=replay_source_call,
)
```

The coordinator checks the live adapter identity, backbone identity, source split and family assignments. The initial frozen collection requires revision zero and a zero output layer. Later collections use the adapter checkpoint's SHA-256 identity. For each generated scene, the replay check compares every forecast frame and every proposed command. The default tolerance is zero. A caller can explicitly set `ReplayTolerances` in RGB code values, native pose entries and gripper units. A replay mismatch leaves the allocation available for diagnosis. An allocated generation failure contributes an empty trajectory.

The coordinator accumulates each scene's contribution to the source-balanced loss and adapter gradients. It releases that scene's replay graph before processing the next scene. After every comparison succeeds, it checks the accumulated gradients. It claims each attempt in the persistent ledger before stepping the optimizer. A failure after the claim consumes the attempts. If the optimizer or checkpoint publication raises an exception, the coordinator restores the in-memory weights and optimizer state. A successful update publishes the incremented revision at a new path. An all-empty batch consumes the allocation and preserves the current revision, AdamW moments and weights.

The adapter checkpoint includes dimensions, source regime, revision, insertion point, Praxis commit and backbone identifier. Loading verifies the provenance fields and a SHA-256 digest over the metadata and parameter contents. The caller retains the optimizer across consecutive updates.

## Whole-frame RGB control

The matched visual control fits the same adapter with a separate pixel loss. Pass `(record, forecast)` pairs to `whole_frame_rgb_loss(pairs, regime)`. Each forecast contains the full exterior RGB tile at every native row, with floating values in [0, 1] and shape `[time, 3, height, width]`. The record supplies the aligned pre-action or post-action images and their timestamps. The function converts executed uint8 pixels to [0, 1], selects the executed forecast rows, and averages squared errors over frames, channels and pixels. All executed frames contribute, including frames where the tracked object is occluded.

The function gives each allocated scene equal weight within its source and each source equal weight in the joint regime. A failed generation or empty execution contributes zero. The returned counts give the number of allocated scenes and aligned frames. The control's training loop must skip its optimizer step when the aligned frame count is zero. The control still requires matched source collection and CUDA execution.

## Verification

1. From the repository root, run `python scripts/check_correction.py` with PyTorch, NumPy, SciPy and pytest installed. The tests execute the pinned native token-assembly function with small CPU projections and a stand-in transformer. They also check gradient flow, source weighting, empty-batch optimizer state, checkpoint integrity, RGB row alignment and fixture serialization. Set `PRAXIS_SOURCE` to a hydrated checkout of the pinned commit when the vendor files live in cloud storage.

2. On a CUDA machine with Praxis, its simulator, EGL and the model weights available, run the capture command below. Supply the actual paths to the checkpoint, VAE and text encoder. The command saves the first source call, its sampler inputs, native outputs and robot frame. It uses sequential BF16 sampling, a reference VAE and the declared seed. The fixture supports a replay check. It contains no executed training trajectory.

```sh
python scripts/check_native_correction.py capture \
  --config vendor/praxis-1-oss/configs/sim_droid.yaml \
  --set model.checkpoint="$DROID_CHECKPOINT" \
  --set model.vae_weights="$VAE_WEIGHTS" \
  --set model.text_encoder="$TEXT_ENCODER" \
  --seed 0 --fixture "$SOURCE_FIXTURE"
```

3. In a fresh process on the same GPU, run the check below. The check requires exact equality with the collected latent, actions, quantized RGB and returned commands at zero initialization. It repeats the same-seed replay and measures a decoded-pixel gradient through the frozen VAE and policy. It reports forward and backward peak allocated CUDA bytes and the effect of a seeded random perturbation on RGB, poses and gripper commands. A mismatch or zero gradient stops the check.

```sh
python scripts/check_native_correction.py check \
  --checkpoint "$DROID_CHECKPOINT" --vae "$VAE_WEIGHTS" --fixture "$SOURCE_FIXTURE"
```

The local CPU tests cover the adapter and the token layout. The native CUDA check still requires execution on the target hardware. Source tracker qualification, execution-label alignment and same-revision replay of an executed source batch precede a training result.

## Replay of transfer records

The first-call collector stores both camera tiles, the sampler inputs and their original dtypes. It saves both noise generator states, the final sampled latent and the normalized actions. Robot frame and action normalization data reproduce the returned poses and grips. Model provenance includes the visual attention backends, policy configuration digest and VAE weight-file digest. At depth zero the VAE history is empty and six latent frames generate 21 command rows. The collector records this depth and history length explicitly. Records collected before these fields were available require fresh collection.

Select the scene scheme and fixture with `--scene-scheme legacy|source-v1` and `--fixture-variant standard|wide`. For a training allocation, pass the identity of its designated tracker through `--tracker-revision`. The pre-action query and stored forecast phase identify the landmark and frame convention. The phase requires an independent timestamp audit.

On a GPU with the recorded model and runtime, audit a generated record with the following command. Supply the matching revision-zero adapter when auditing a frozen first call.

```sh
python scripts/replay_transfer_record.py \
  --record "$SOURCE_RECORD" --checkpoint "$DROID_CHECKPOINT" --vae "$VAE_WEIGHTS" \
  --adapter "$ADAPTER" --backbone-id "$BACKBONE_ID" --regime L --output "$AUDITED_RECORD"
```

The audit checks the sampled latent, raw actions, normalized command rows, exterior and wrist RGB, and every decoded Cartesian pose and gripper command. Only an exact native CUDA match produces a new record with verified sampling status. The simulator restoration audit supplies the independent scene status. The sampling check preserves the existing phase designation and its validation status.

`load_native_record_replay` loads the frozen policy and reference VAE for the recorded configuration. Its `forecast(record, adapter)` method returns differentiable exterior and wrist RGB with shape `[time, 3, height, width]`. Calling the bridge with a frozen tracker passes the observed pre-action exterior tile, the imagined exterior sequence and a pixel query to the tracker. The bridge requires differentiable coordinates for every native row. The CPU contract test uses a stand-in sampler and decoder, the pinned DROID action conversion, and a 21-row record. It exercises gradients and rejects altered camera pixels, commands and stored dtypes. Actual transfer-record CUDA parity remains unverified.
