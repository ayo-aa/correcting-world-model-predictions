# Correcting world-model predictions of object interactions

**Ayo Adetayo**  
Columbia University  
[aa5886@columbia.edu](mailto:aa5886@columbia.edu)

**Anh Nguyen**  
Columbia University  
[ahn2130@columbia.edu](mailto:ahn2130@columbia.edu)

COMS W4776: Neural Networks and Deep Learning. Course project proposal, Fall 2026.

[Proposal PDF](docs/proposal/proposal.pdf) and [LaTeX source](docs/proposal/proposal.tex)

## Abstract

We investigate whether correcting predicted block positions and interaction events improves robot action selection. Using Praxis-1 in simulation, we audit prediction–execution disagreement and compare component corrections with direct success prediction under matched data and candidates. Our incremental contribution identifies which measured errors affect a fixed scorer's decisions and when explicit state correction improves completion.

## 1 Background and research question

A world model uses a neural network, a function learned from examples, to predict how an environment changes over time. A robot policy converts camera observations, the robot's pose, and a task instruction into movement commands. An *imagined future* is a sequence of predicted observations; an *executed future* records what happens when the robot follows the paired commands.

Praxis-1 jointly generates video and commands. Its action component reads internal video features and robot pose; its video component reads observed frames and the instruction [[1]](#ref-1). We use Praxis-1 to investigate a world-model research question: **which errors in predicted object states affect action selection, and does correcting those states improve completion compared with direct success prediction?** Our correction network adjusts explicit block positions and event probabilities using examples of executed commands. A fixed scorer converts those states and the instruction into a success estimate and selects a candidate.

## 2 Prior work, evidence, and incremental contribution

Runway identifies the relationship between instruction following in imagined video and executed success as an open question [[1]](#ref-1). The released `praxis-1-droid` checkpoint succeeds in 199 of 352 episodes across its harder simulation suite [[6]](#ref-6). Those counts measure task completion. The frequency of a predicted lift followed by an executed miss in our block-lifting task remains a measurement for the proposed study.

Feedback World Model corrects latent predictions, which encode visual information numerically, through online observation feedback. Its physical-state probes and controlled action interventions already examine the relationship between predictions and action effects [[3]](#ref-3). Suliga et al. train residual neural modules inside and after a frozen world-model predictor. Under a center-of-mass shift, adapters trained on general and shifted dynamics achieve 6% and 72% success despite substantial shared prediction-error reduction; that diagnostic uses 50 trials per condition and one adaptation seed [[5]](#ref-5). TrAct scores visual predictions to select commands [[2]](#ref-2), and Utility-WAM corrects action changes induced by predicted futures [[4]](#ref-4).

**Our incremental contribution is a controlled empirical study of explicit object-state correction in Praxis.** We measure prediction–execution disagreement and test which learned component corrections improve selection among identical commands. Direct success prediction tests the value of intermediate corrected states. The evidence identifies which errors deserve correction in this model and task; broader conclusions require additional experiments.

## 3 Method and implementation

**We collect paired predictions and executions.** We reproduce the released Franka color-block lifting simulation [[6]](#ref-6). Before the policy executes its first command chunk containing gripper closure, we save the simulator state and observation history. Praxis-1 samples four native video–command pairs from that history with different seeds. We execute each candidate from the saved state and align predicted and executed frames by the released timing map. We target 450 scenes and 1,800 candidates.

**We separate predicted states from eventual task success.** The correction targets describe block states within the native video interval. After that interval, a fixed scripted controller preserves the final gripper command and raises the hand 10 cm over one second. Success requires the instructed block's center to finish at least 3 cm above its initial height. A training-only pilot checks that the video interval contains both positive and negative lift examples. If the lift label is constant, we use bilateral gripper–block contact as the event target and audit its visibility in generated frames. We fix the event definition before fitting the comparison methods. If audited event classification at probability threshold 0.5 has balanced accuracy below 90%, we omit event inputs and losses from every method, including the scorer. Balanced accuracy averages accuracy on positive and negative examples.

**We extract explicit block states.** A readout network measures each block's image center and event probability from predicted video. We train the readout on labeled simulator clips from training scenes and then freeze its parameters. Projected simulator positions and bilateral contact records provide targets; a lift requires the block center to rise 3 cm above its initial height. We manually audit 100 generated training clips, flag occluded blocks, and exclude ambiguous event labels. We report readout measurement errors separately from prediction–execution errors. The task state contains normalized image coordinates and one event probability per block at each aligned time.

![Figure 1: Architecture](docs/assets/architecture.png)

**Figure 1:** The correction also receives the observed scene, robot pose, and candidate commands. It predicts states within the video interval. The scorer estimates success after the scripted lift and stays fixed across raw-state and corrected-state comparisons. Dashed arrows supply correction training data.

**We learn numerical state corrections.** A two-layer temporal transformer, a neural network that relates measurements across time, receives the imagined state trajectory, frozen visual features of the observed scene, robot pose, and candidate commands. It predicts additive adjustments, called residuals, to image positions and event confidence scores. A sigmoid converts adjusted confidence scores to probabilities. For candidate $i$ and aligned time $\tau$, corrected positions $\tilde{x}$ and probabilities $\tilde{b}$ learn from executed positions $x$ and binary events $b$ through

<img src="docs/assets/loss-equation.png" width="756" alt="Equation 1. The loss L equals the expectation over candidate i and aligned time tau of Huber(x-tilde at i,tau, x at i,tau) plus alpha times BCE(b-tilde at i,tau, b at i,tau).">

Huber loss penalizes position errors; binary cross-entropy (BCE) penalizes incorrect event probabilities. Each term averages valid labels, and validation scenes determine $\alpha$. A scorer learns terminal success from executed state trajectories and instructions, then stays fixed. Applying that scorer to raw or corrected predictions isolates how state changes alter candidate selection. Execution labels enter training and evaluation; selection uses predicted states.

## 4 Experiments and interpretation

We split scenes into 300 training, 50 validation, and 100 test scenes, keeping every candidate from one scene in the same split. The pilot uses training scenes. Test scenes vary block arrangements and distractor colors. Every method chooses among the same four executed candidates, so recorded outcomes determine each method's test success. We train three seeds and report paired 95% confidence intervals resampled by scene.

**We audit the opportunity for correction.** We measure position discrepancies and predicted-versus-executed event disagreements at aligned times. We report both predicted-positive/executed-negative and predicted-negative/executed-positive cases. Successful-candidate coverage is the fraction of scenes with at least one successful candidate; it defines the maximum success attainable through selection from these candidates.

**We compare correction with alternative predictors.** Baselines include the original first candidate, raw-state scoring, and a matched state predictor using the observed scene, robot pose, and commands. A direct success network receives those inputs, the imagined states, and the instruction. A second direct success variant also learns auxiliary position and event targets, giving it the same execution labels used by correction. The learned systems use comparable total trainable parameter counts and identical data splits. Comparisons with direct prediction test the value of explicit corrected states; the predictor using observed inputs tests the contribution of imagination.

**We test which learned components help.** When event measurements pass the audit, we train position-only, event-only, and combined corrections, keeping the scorer and candidates fixed. Separate diagnostic substitutions replace one predicted component with its executed value. Those substitutions test scorer sensitivity to accurate inputs; their mixed trajectories can combine states that never co-occurred. Learned component corrections provide the main evidence of achievable improvement.

We report block-center error, event Brier score (mean squared probability error), success, wrong-block lifts, and missed grasps. Lower state error supports improved forecasting; higher success supports improved selection. Gains over direct success variants support explicit correction; similar performance limits that claim. Gains over the predictor using observed inputs support imagination. Low disagreement or successful-candidate coverage limits the opportunity for correction.

**We deliver a reproducible study.** Week 1 reproduces the simulator and audits labels; week 2 collects data and trains the readout; week 3 trains comparison methods; week 4 evaluates held-out scenes. We deliver the aligned dataset, trained modules, evaluation code, and a prediction–execution demo. The study covers one task and one candidate-selection decision per scene.

## References

<a id="ref-1"></a>

[1] Runway. [Praxis-1: From Video Pretraining to Robot Control](https://runway.com/research/praxis-1-video-pretraining-to-robot-control). Technical report, 2026.

<a id="ref-2"></a>

[2] Zhi Cao et al. [TrAct: Bridging Robot Control and Visual Prediction with Visual Tracks](https://arxiv.org/abs/2608.24101). arXiv:2608.24101, 2026.

<a id="ref-3"></a>

[3] Tuo An et al. [Feedback World Model Enables Precise Guidance of Diffusion Policy](https://arxiv.org/abs/2605.15705). arXiv:2605.15705, 2026.

<a id="ref-4"></a>

[4] Feihong Zhang et al. [Utility-WAM: Correcting Future-Induced Action Changes](https://arxiv.org/abs/2610.39367). arXiv:2610.39367, 2026.

<a id="ref-5"></a>

[5] Jakub Suliga et al. [Few-Shot Residual Adaptation of Pretrained Latent World Models](https://arxiv.org/abs/2611.13592). arXiv:2611.13592, 2026.

<a id="ref-6"></a>

[6] Runway. [Praxis-1 source code: Simulation evaluation, video decoding, and LoRA training](https://github.com/runwayml/praxis-1-oss). 2026.
