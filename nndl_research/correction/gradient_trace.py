"""Optional boundary diagnostics for the native video correction pilot."""
import json
import os

import torch


def enabled():
    return os.environ.get("NNDL_TRACE_GRADIENTS") == "1"


def report(label, tensor, **fields):
    if not enabled():
        return
    values = tensor.detach()
    print(json.dumps(dict(event="gradient", boundary=label, shape=list(values.shape),
                          dtype=str(values.dtype), nonzero=int(values.count_nonzero()),
                          finite=bool(values.isfinite().all()), maximum=float(values.abs().amax()),
                          norm=float(torch.linalg.vector_norm(values, dtype=torch.float64)),
                          **fields)), flush=True)


def trace(label, tensor):
    if enabled() and tensor.requires_grad:
        tensor.register_hook(lambda grad: report(label, grad))
