"""Check the frozen point tracker's coordinates and RGB gradients on two known translations."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(source, checkpoint, device):
    import torch
    from nndl_research.tracking import load_frozen_cotracker

    torch.set_num_threads(2)
    tracker = load_frozen_cotracker(source, checkpoint, device=device, iterations=6, support_grid=6)
    generator = torch.Generator(device="cpu").manual_seed(71)
    observed = torch.rand((3, 64, 96), generator=generator) * 0.6 + 0.2
    observed[:, 20:44, 32:60] = torch.rand((3, 24, 28), generator=generator) * 0.8 + 0.1
    observed = observed.to(device)
    forecast = torch.stack([torch.roll(observed, (2, 4), (-2, -1)),
                            torch.roll(observed, (4, 8), (-2, -1))]).requires_grad_()
    query = observed.new_tensor([46, 32])
    labels = query + observed.new_tensor([[4, 2], [8, 4]])
    coordinates = tracker(observed, forecast, query)
    loss = (coordinates - labels).square().mean()
    grad, = torch.autograd.grad(loss, forecast)
    norms = grad.abs().flatten(1).sum(1)
    if not torch.isfinite(grad).all() or not (norms > 0).all():
        raise RuntimeError("each translated frame must receive a finite nonzero image gradient")
    direction = grad / grad.norm()
    step = 0.001
    def perturbed_loss(sign):
        video = forecast.detach() + sign * step * direction
        return (tracker(observed, video, query) - labels).square().mean().item()
    difference = (perturbed_loss(1) - perturbed_loss(-1)) / (2 * step)
    frozen = all(not p.requires_grad and p.grad is None for p in tracker.parameters())
    if not frozen:
        raise RuntimeError("the tracker parameters must stay frozen")
    return dict(device=str(device), torch_version=str(torch.__version__), tracker_identity=tracker.identity,
                native_size_hw=[64, 96], observed_query_xy_px=query.tolist(),
                expected_xy_px=labels.tolist(), measured_xy_px=coordinates.detach().tolist(),
                mean_position_error_px=(coordinates.detach() - labels).norm(dim=-1).mean().item(),
                coordinate_mse_px2=loss.item(), frame_gradient_l1=norms.tolist(),
                finite_difference_step=step, central_directional_difference=difference,
                autograd_directional_derivative=(grad * direction).sum().item(), weights_frozen=frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(json.dumps(check(args.source, args.checkpoint, args.device), indent=2))


if __name__ == "__main__":
    main()
