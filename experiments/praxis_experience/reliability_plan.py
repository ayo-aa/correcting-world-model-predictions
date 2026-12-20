"""Lock the action-conditioned reliability test before evaluating it."""
from pathlib import Path
import json
import argparse
import reliability_transfer as model
from reliability_early import plan as earlier
from reliability_capture import sha

DRAWS = 30000
SEED = 880135


def plan(root):
    dir = root/"reliability-analysis"
    info = dict(parent=earlier(root), sampling=model.generation(root/"cross-audit"),
        sources={k: sha(Path(__file__).with_name(k)) for k in
                 ("reliability_transfer.py", "reliability_plan.py", "cross_score.py")},
        paper="https://arxiv.org/html/2609.02159v1#S3.SS4",
        scope="Adapt the idea of learning future discrepancy from earlier actions. Use RGB scores. "
              "Evaluate transfer from H100 histories to CPU branches, with matched new tasks.",
        training="H100 insertion and stacking. 64 training episodes. No fitting on CPU branches.",
        inputs=model.INPUT, times=model.TIMES, modes=model.MODES, design=model.DESIGN,
        targets="Predict pixel MSE per view and time. Rank by mean MSE across both views and times.",
        control="State uses current camera statistics, step index and hand measurement. "
                "Command adds fingertip, wrist, finger and orientation trajectories. Video adds imagined motion. "
                "Energy predicts only the amount of actual image change. Travel uses commanded fingertip length.",
        geometry="Separate forecast error into forecast energy, predicted measured image change, and alignment.",
        fit_seed=model.SEED, trees=model.TREES, bootstrap_seed=SEED, draws=DRAWS, pairs=model.PAIRS,
        primary="Within the same imagined video, how often does the combined predictor select the action "
                "with lower measured video mismatch on the 16 tasks excluded from training? Compare with command alone.",
        groups="Average over both pairs, both histories and three layouts. Resample all sixteen tasks for intervals.",
        evaluation="Measure average MSE saving versus uniform selection. Compare against the best possible "
                   "selection after seeing all outcomes. Score two video draws and comparisons across four choices.",
        behavior="Track final task status, any success over 24 steps, observed pinch and object displacement. "
                 "Predicted discrepancy and task value can disagree. With few discordant outcomes, report bounds.",
        secondary="Check each camera, timing offset, and error prediction within H100 evaluation episodes.",
        limitations="Previously inspected aggregate branch differences and H100 outcomes informed these questions. "
                    "This test neither estimates long-horizon success nor updates native Praxis weights.")
    s = json.dumps(info, indent=2, sort_keys=True)+"\n"
    p = dir/"transfer-plan.json"
    if p.exists() and p.read_text() != s:
        raise ValueError("Changed transfer protocol")
    if not p.exists():
        p.write_text(s)
    return sha(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    print(plan(ap.parse_args().root))
