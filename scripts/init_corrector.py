"""Create a reproducible zero-output adapter before source data collection."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=["L", "P", "LP"], required=True)
    parser.add_argument("--backbone-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--feature-dim", type=int, default=3072)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from nndl_research.correction import ResidualCorrector, save_adapter

    torch.manual_seed(args.seed)
    adapter = ResidualCorrector(args.feature_dim, args.width)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    identity = save_adapter(args.output, adapter, regime=args.regime, revision=0,
                            backbone_id=args.backbone_id, exclusive=True)
    print(f"Saved revision 0: {args.output}")
    print(f"Adapter identity: {identity}")
    print(f"Trainable parameters: {sum(p.numel() for p in adapter.parameters())}")


if __name__ == "__main__":
    main()
