# Tracking a queried object in the imagined video

The experiment uses the raw offline CoTracker3 model as a candidate position readout. The loader verifies the source files at commit `82e02e8029753ad4ef13cf06be7f4fc5facdda4d` and checks the origin of its imported dependencies. The official offline checkpoint comes from revision `bf55ea50d4390e1820a267f131cd6587240fb2c5`. Its SHA-256 digest is `2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834`. [CoTracker3 paper](https://arxiv.org/abs/2410.11831) and [official offline weights](https://huggingface.co/facebook/cotracker3/blob/bf55ea50d4390e1820a267f131cd6587240fb2c5/scaled_offline.pth).

The tracker receives an observed exterior frame, a query point on the target and the imagined exterior sequence. It prepends the observed frame so the model can identify the query's appearance. It resizes the video with bilinear interpolation and scales each query axis by the ratio of the corresponding pixel-center extents. The model receives the target query at time zero and a 6-by-6 grid of support points. After six refinement iterations, the wrapper returns the target coordinates for the imagined frames in the original pixel units. Executed visibility determines which frames supply trajectory supervision. [Pinned sparse predictor](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/predictor.py#L110-L188).

Training freezes the tracker weights. Gradients flow from the final coordinate update through image features to the imagined video. The published implementation detaches its intermediate coordinate estimates at each iteration. Autograd therefore treats those estimates as fixed within each refinement step. A numerical perturbation recomputes them and can give a different directional derivative. [Pinned offline model](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/models/core/cotracker/cotracker3_offline.py#L140-L233).

## Reproduce the translated-frame check

From the project root, run the command below with the audited source and weights. Use `--device cpu` to reproduce the local check.

```sh
.venv/bin/python scripts/check_tracker.py \
  --source .runtime/cotracker \
  --checkpoint .runtime/cotracker/scaled_offline.pth \
  --device cpu
```

The command generates one seeded 64-by-96 RGB image with a textured patch. It queries pixel (46, 32) and shifts the image 4 and 8 pixels to the right and 2 and 4 pixels down. The known target positions are (50, 34) and (54, 36). The command measures Euclidean position error and computes the gradient of coordinate mean squared error with respect to each forecast frame. It also recomputes the loss at displacements of ±0.001 along the unit gradient direction.

On CPU with PyTorch 2.13.0, the two-frame mean position error was 0.038699 pixels. The sums of absolute image gradients were 0.323238 and 0.145934 for the two frames. The central finite difference was 0.013696 and the autograd directional derivative was 0.018164. All tracker weights remained frozen.

The synthetic translation check measures coordinate scaling and gradient flow for a visible textured target. Qualification for training requires source Praxis clips with independently annotated positions, including distractors, occlusion and disappearance. Those measurements remain pending.

## Simulator center-readout diagnostic

Two source executions tested how closely the tracked image point followed the geometric center of the block. Each used legacy seed 0 and the pre-action center projection (189.323, 124.865) on the 224-by-416 DROID exterior tile. The segmentation check confirmed that the query ray hit the target. The lift controller grasped and raised the block. The push controller moved it toward the disk. The tracker received the initial frame and post-command frames at ticks 3, 12 and 21. The same three ticks were selected before both runs.

| Task | Tick | Tracker x, y (px) | Center x, y (px) | Error (px) | Center ray visible | Rotation from start | Robot contact at tick |
| --- | ---: | --- | --- | ---: | --- | ---: | --- |
| Lift | 3 | 189.180, 125.222 | 189.323, 124.865 | 0.384 | Yes | 0.000° | No |
| Lift | 12 | 188.480, 124.170 | 189.347, 123.726 | 0.974 | Yes | 0.582° | Yes |
| Lift | 21 | 187.364, 109.993 | 188.484, 109.881 | 1.126 | Yes | 7.329° | Yes |
| Push | 3 | 190.024, 125.077 | 189.323, 124.865 | 0.733 | Yes | 0.000° | No |
| Push | 12 | 200.857, 121.371 | 199.783, 120.934 | 1.160 | Yes | 5.675° | No |
| Push | 21 | 207.975, 119.678 | 206.553, 118.832 | 1.655 | Yes | 0.268° | No |

All six sampled center rays remained visible. Mean visible error was 0.828 pixels for the lift and 1.182 pixels for the push. A contact flag describes the sampled tick. Contact can also occur between samples. The tracker follows features on the visible surface along the initial center ray. Rotation and perspective can separate that surface point from the projected geometric center. These errors combine landmark mismatch and tracker error. The two executions used simulator RGB throughout. Qualification on generated Praxis frames remains pending.

```sh
PYTHONPATH="$PWD/.runtime/praxis-source:$PWD/.runtime/praxis-source/packages/praxis-sim/src:$PWD" \
  .venv/bin/python scripts/check_tracker_scene.py \
  --task lift push --seed 0 --scene-scheme legacy \
  --checkpoint-config .runtime/praxis-source/tests/data/praxis-1-droid.json \
  --source .runtime/cotracker --checkpoint .runtime/cotracker/scaled_offline.pth
```
