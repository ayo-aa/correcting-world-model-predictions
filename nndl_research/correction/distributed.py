"""Single-process BF16 model parallelism for native Praxis collection and replay.

Each complete feed-forward module lives on one GPU. Native attention, block
residuals, rotary positions, caches, action taps, and returned tensors stay on
the primary GPU. Module names and all parameter dtypes are preserved.
"""

from contextlib import contextmanager, nullcontext
from functools import wraps
import json
import os
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _bytes(module):
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


def _assign(sizes, count, primary_resident):
    """Greedy placement by full FFN bytes, including primary-only resident assets."""
    loads = [primary_resident] + [0] * (count - 1)
    owners = {}
    for name, size in sorted(sizes.items(), key=lambda kv: -kv[1]):
        owner = min(range(count), key=loads.__getitem__)
        owners[name] = owner
        loads[owner] += size
    return owners


def _cuda_devices(devices):
    devices = tuple(torch.device(d) for d in devices)
    if len(devices) not in (1, 2, 4) or len(set(devices)) != len(devices):
        raise ValueError("supply one, two or four distinct local CUDA devices")
    if any(d.type != "cuda" or d.index is None for d in devices):
        raise ValueError("use explicit local CUDA indices, e.g. cuda:0 and cuda:1")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable for native model parallelism")
    if devices[0].index != torch.cuda.current_device():
        raise ValueError("the first listed device must be the current CUDA device")
    for d in devices:
        if d.index >= torch.cuda.device_count() or torch.cuda.get_device_capability(d)[0] < 8:
            raise ValueError(f"{d} requires a visible Ampere-or-later GPU for the BF16 path")
    return devices


def _route_ffn(module, device):
    original = module.forward

    @wraps(original)
    def forward(x, **kwargs):
        primary = x.device
        context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with context:
            output = original(x.to(device), **kwargs)
        if not isinstance(output, torch.Tensor):
            raise RuntimeError("model parallelism requires the sequential tensor-returning FFN path")
        return output.to(primary)

    module.forward = forward


def _checkpoint_block(block, primary=None):
    """Select the block's device again when a remote backward requests replay."""
    original = block.forward
    trace = os.environ.get("NNDL_TRACE_RECOMPUTE") == "1"
    reported = set()

    def run(*args, **kwargs):
        if primary is None or primary.type != "cuda":
            return original(*args, **kwargs)
        incoming = torch.cuda.current_device() if trace else None
        with torch.cuda.device(primary):
            if trace and incoming not in reported:
                reported.add(incoming)
                print(json.dumps(dict(event="checkpoint_device", incoming=incoming,
                    selected=torch.cuda.current_device(), expected=primary.index,
                    stream=int(torch.cuda.current_stream(primary).cuda_stream),
                    tensor_devices=[str(v.device) for v in (*args, *kwargs.values())
                                    if isinstance(v, torch.Tensor)])), flush=True)
            return original(*args, **kwargs)

    @wraps(original)
    def forward(*args, **kwargs):
        if torch.is_grad_enabled():
            return checkpoint(run, *args, use_reentrant=False, **kwargs)
        return run(*args, **kwargs)

    block.forward = forward


def _policy_blocks(policy):
    blocks = {}
    for name in ("encoder", "decoder"):
        core = getattr(policy.backbone, name).core
        # Sequential block.forward keeps native taps intact and ensures every FFN
        # crosses its assigned device boundary in both inference and autograd.
        core._can_use_generator = lambda: False
        for i, block in enumerate(core.blocks):
            blocks[f"{name}.{i}"] = block
    return blocks


def _place(policy, devices, *, primary_reserve=6 * 1024 ** 3, checkpoint_blocks=True):
    if any(t.device.type != "cpu" for t in (*policy.parameters(), *policy.buffers())):
        raise ValueError("load the frozen policy on CPU before device placement")
    if any(p.requires_grad for p in policy.parameters()):
        raise ValueError("freeze the policy before distributing it")
    primary = devices[0]
    blocks = _policy_blocks(policy)
    sizes = {name: _bytes(block.ffn) for name, block in blocks.items()}
    owners = _assign(sizes, len(devices), _bytes(policy) - sum(sizes.values()) + primary_reserve)
    # Detach remote FFNs from the module tree during the primary move. Calling
    # policy.to(primary) on the intact 54.4 GB policy would overflow a 48 GB GPU.
    remote = {}
    for name, block in blocks.items():
        owner = owners[name]
        if owner:
            remote[name] = block.ffn
            block.ffn = nn.Identity()
    try:
        policy.to(primary)
    finally:
        for name, ffn in remote.items():
            blocks[name].ffn = ffn
    for name, ffn in remote.items():
        device = devices[owners[name]]
        ffn.to(device)
        _route_ffn(ffn, device)
    if checkpoint_blocks:
        for block in blocks.values():
            _checkpoint_block(block, primary)
    policy.nndl_placement = dict(
        version="sequential-ffn-v1", world_size=len(devices),
        ffn_owners=owners, activation_checkpointing=checkpoint_blocks,
        policy_bytes_per_device=[
            sum(t.numel() * t.element_size() for t in (*policy.parameters(), *policy.buffers()) if t.device == device)
            for device in devices
        ],
    )
    return policy


def _load(loader, path, devices, *, primary_reserve=6 * 1024 ** 3, **kwargs):
    if kwargs.get("routed_precision", "bf16") != "bf16":
        raise ValueError("distributed correction requires BF16 weights")
    if len(devices) == 1:
        policy = loader(path, device=devices[0], **kwargs).eval().requires_grad_(False)
        blocks = _policy_blocks(policy)
        for block in blocks.values():
            _checkpoint_block(block, devices[0])
        policy.nndl_placement = dict(version="sequential-ffn-v1", world_size=1,
                                      ffn_owners=dict.fromkeys(blocks, 0), activation_checkpointing=True,
                                      policy_bytes_per_device=[_bytes(policy)])
    else:
        policy = loader(path, device="cpu", **kwargs).eval().requires_grad_(False)
        policy = _place(policy, devices, primary_reserve=primary_reserve)
    if devices[0].type == "cuda":
        policy.nndl_placement["gpu_models"] = [torch.cuda.get_device_name(d) for d in devices]
        policy.nndl_placement["compute_capabilities"] = [list(torch.cuda.get_device_capability(d)) for d in devices]
    print("Frozen Praxis placement: " + json.dumps(policy.nndl_placement, sort_keys=True), flush=True)
    return policy


def load_sharded_policy(checkpoint_path, devices, *, encoder_attention_backend="triton",
                        decoder_attention_backend="triton"):
    """Use one checkpointed GPU or CPU-load a policy before distributing its FFNs."""
    from praxis.model import PraxisPolicy
    return _load(PraxisPolicy.from_pretrained, checkpoint_path, _cuda_devices(devices),
                 encoder_attention_backend=encoder_attention_backend, decoder_attention_backend=decoder_attention_backend)


@contextmanager
def sharded_policy_loading(devices, *, primary_reserve=6 * 1024 ** 3):
    """Build stock Praxis pipelines with a sharded policy during this exclusive scope."""
    from praxis.model import PraxisPolicy
    devices = _cuda_devices(devices)
    original = PraxisPolicy.from_pretrained

    def load(cls, path, device="cuda", **kwargs):
        target = torch.device(device)
        if target != devices[0] and target != torch.device("cuda"):
            raise ValueError("pipeline must use the primary device")
        return _load(original, path, devices, primary_reserve=primary_reserve, **kwargs)

    with patch.object(PraxisPolicy, "from_pretrained", classmethod(load)):
        yield
