"""Check the allocated CUDA device and LIBERO renderer, then run the fixed Cosmos study."""

from __future__ import annotations

import ctypes
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import resource
import socket
import subprocess
import time
import uuid

from nndl_research.cosmos.experiment import Plan, checksum, main as experiment_main, write_json
from nndl_research.cosmos.simulator import LiberoSimulator, digest, init_libero_environment
from scripts.stage_cosmos_assets import (
    ASSETS_REV, POLICY_FILES, POLICY_REV, TOKENIZER_BYTES, TOKENIZER_REV, TOKENIZER_SHA256,
)


GPU_MODELS = {"l40s": ("NVIDIA L40S", 89), "a6000": ("NVIDIA RTX A6000", 86)}


def requested_gpu():
    name = os.environ.get("COSMOS_GPU", "l40s")
    if name not in GPU_MODELS:
        raise ValueError("COSMOS_GPU must be l40s or a6000")
    return name


def verify_probe(directory, job, gpu):
    mode = os.environ["COSMOS_DRIVER_MODE"]
    if mode not in ("native", "compat"):
        raise ValueError("Unknown CUDA driver mode")
    if mode == "compat":
        native = json.loads((directory / f"probe_{job}_native.json").read_text())
        if (native["job"] != job or native["status"] != "failed" or native["exit_code"] != 20
                or native["driver_mode"] != "native" or native["expected_gpu"] != requested_gpu()
                or native["cuda_error"] not in (35, 222)):
            raise RuntimeError("Only an incompatible driver or PTX version permits a compatibility retry")
    path = directory / f"probe_{job}_{mode}.json"
    passed = json.loads(path.read_text())
    if (passed["job"] != job or passed["status"] != "passed" or passed["exit_code"] != 0
            or passed["driver_mode"] != mode or passed["expected_gpu"] != requested_gpu()
            or passed["stage"] != "complete" or not passed["ptx_kernel_verified"]
            or not passed["gpu"]["native_bf16"] or not passed["flash_attention"]["gradient_norms"]
            or passed["gpu"]["uuid"].lower() != gpu["uuid"].lower()
            or passed["gpu"]["name"] != gpu["name"] or passed["gpu"]["sm"] != gpu["sm"]):
        raise RuntimeError("The selected driver probe must pass on the current allocated GPU")
    return {"mode": mode, "report": path.name}


def verify_inputs(root):
    manifest = json.loads((root / "assets-manifest.json").read_text())
    revisions = {"policy": POLICY_REV, "tokenizer": TOKENIZER_REV, "assets": ASSETS_REV}
    if any(manifest[key]["revision"] != value for key, value in revisions.items()):
        raise ValueError("The staged Cosmos inputs differ from the pinned revisions")
    recorded = {entry["path"]: entry for entry in manifest["files"]}
    tokenizer = "models/tokenizer/tokenizer/tokenizer.pth"
    expected = {f"models/policy/{name}": pair for name, pair in POLICY_FILES.items()}
    expected[tokenizer] = TOKENIZER_BYTES, TOKENIZER_SHA256
    for relative, (size, sha) in expected.items():
        path = root / relative
        entry = recorded[relative]
        if (entry["bytes"], entry["sha256"]) != (size, sha):
            raise ValueError(f"The manifest differs from the pinned NVIDIA input {relative}")
        if path.stat().st_size != size or checksum(path) != sha:
            raise ValueError(f"Invalid local Cosmos input {relative}")
    if Path(os.environ["COSMOS_TOKENIZER_PATH"]).resolve() != (root / tokenizer).resolve():
        raise ValueError("The configured tokenizer differs from the staged tokenizer")
    return revisions


def gpu_identity(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The Cosmos study requires one visible GPU")
    device = torch.cuda.get_device_properties(0)
    model, expected_sm = GPU_MODELS[requested_gpu()]
    sm = device.major * 10 + device.minor
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if device.name != model or sm != expected_sm or not bf16 or torch.version.cuda != "12.8":
        raise RuntimeError(f"Expected {model} SM {expected_sm} with native BF16 and CUDA 12.8, "
                           f"found {device.name} SM {sm}, native BF16 {bf16}, CUDA {torch.version.cuda}")
    # Resolve CUDA logical device zero by UUID. Its physical ordinal can differ under Slurm.
    cuda = ctypes.CDLL("libcuda.so.1")
    raw_uuid = (ctypes.c_ubyte * 16)()
    if cuda.cuDeviceGetUuid(ctypes.byref(raw_uuid), 0) != 0:
        raise RuntimeError("CUDA could not identify its visible device")
    gpu_uuid = f"GPU-{uuid.UUID(bytes=bytes(raw_uuid))}"
    line = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=index,pci.bus_id,driver_version",
         "--format=csv,noheader,nounits"], text=True, timeout=30,
    ).strip()
    index, bus, driver = [x.strip() for x in line.split(",")]
    free, total = torch.cuda.mem_get_info()
    return dict(name=device.name, sm=sm, native_bf16=bf16, uuid=gpu_uuid,
                physical_index=int(index), bus=bus, driver=driver,
                visible=os.environ["CUDA_VISIBLE_DEVICES"], free_bytes=free, total_bytes=total)


def validate_renderer(renderer, gpu):
    if not renderer:
        raise RuntimeError("EGL returned no renderer name")
    name = renderer.decode("utf-8")
    # NVIDIA appends the bus and SIMD details to the exact model name.
    if name.split("/", 1)[0] != gpu["name"]:
        raise RuntimeError(f"Unexpected EGL renderer {name!r} for {gpu['name']}")
    return name


def check_render(gpu):
    import numpy as np
    from mujoco.egl import egl_ext
    from OpenGL import GL

    # Robosuite validates the CUDA mask on import and reads the EGL index at display creation.
    # A cgroup may expose either a single EGL device or the full host device list.
    init_libero_environment()
    import robosuite  # noqa: F401
    from robosuite.utils import binding_utils  # noqa: F401

    devices = egl_ext.eglQueryDevicesEXT()
    ordinal = 0 if len(devices) == 1 else gpu["physical_index"]
    if not 0 <= ordinal < len(devices):
        raise RuntimeError("EGL cannot address the allocated GPU")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(ordinal)
    sim = LiberoSimulator()
    Plan().allocation(sim.states)
    with sim.start("pickup", 0) as episode:
        renderer = validate_renderer(GL.glGetString(GL.GL_RENDERER), gpu)
        observation = episode.observation
        views = [observation[k] for k in ("primary_image", "wrist_image")]
        if any(np.ptp(view) == 0 for view in views) or np.array_equal(*views):
            raise RuntimeError("The two LIBERO cameras need distinct, nonconstant RGB frames")
        return dict(renderer=renderer, egl_index=ordinal, egl_devices=len(devices),
                    state_sha256=digest(episode.state()), cameras_sha256=[digest(view) for view in views])


def runtime_versions(torch):
    import cv2
    import numpy as np
    import transformer_engine.pytorch  # noqa: F401
    from cosmos_policy.experiments.robot import cosmos_utils  # noqa: F401

    versions = {pkg: metadata.version(pkg) for pkg in
                ("torch", "numpy", "mujoco", "libero", "robosuite", "transformer-engine",
                 "nvidia-cuda-nvrtc-cu12", "nvidia-cudnn-cu12")}
    versions.update(cuda=torch.version.cuda, cv2=cv2.__version__)
    if not cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))[0]:
        raise RuntimeError("OpenCV could not encode a test image")
    loaded = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                     if "/libnvrtc.so" in line})
    if not loaded or any("libnvrtc.so.12" not in path for path in loaded):
        raise RuntimeError(f"Transformer Engine must use CUDA 12 NVRTC. Loaded {loaded}")
    return versions, loaded


def launch():
    root = Path(os.environ["COSMOS_ROOT"])
    output = Path(os.environ["COSMOS_OUTPUT"])
    job = os.environ["SLURM_JOB_ID"]
    deadline = int(os.environ["SLURM_JOB_END_TIME"]) - 180
    report_path = output / "hardware" / f"job_{job}.json"
    report = dict(job=job, requested_gpu=requested_gpu(), hostname=socket.gethostname(),
                  python=platform.python_version(),
                  deadline_epoch=deadline, started_epoch=time.time(), status="preflight")
    write_json(report_path, report)
    torch = None
    try:
        if deadline <= time.time():
            raise SystemExit(75)
        import torch

        report["gpu"] = gpu_identity(torch)
        report["cuda_probe"] = verify_probe(report_path.parent, job, report["gpu"])
        write_json(report_path, report)
        init_libero_environment()
        report["versions"], report["nvrtc"] = runtime_versions(torch)
        write_json(report_path, report)
        report["revisions"] = verify_inputs(root)
        report["render"] = check_render(report["gpu"])
        report["status"] = "ready"
        write_json(report_path, report)
        print(json.dumps(report), flush=True)
        remaining = int(deadline - time.time())
        if remaining <= 0:
            raise SystemExit(75)
        experiment_main(["--output", str(output), "--checkpoint-dir", str(root / "models/policy"),
                         "--stage", "all", "--max-seconds", str(remaining)])
        report["status"] = "complete"
    except SystemExit as exc:
        report["status"] = "paused" if exc.code == 75 else "failed"
        raise
    except Exception as exc:
        report.update(status="failed", exception=type(exc).__name__)
        raise
    finally:
        report.update(ended_epoch=time.time(), process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if torch is not None and torch.cuda.is_initialized():
            report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(report_path, report)


if __name__ == "__main__":
    launch()
