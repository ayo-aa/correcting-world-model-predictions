"""Exercise the allocated GPU and CUDA 12.8 wheels in a fresh process before Cosmos."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sysconfig
import time
import traceback
import uuid

GPU_MODELS = {"a6000": ("NVIDIA RTX A6000", 86), "l40s": ("NVIDIA L40S", 89)}
RETRYABLE = {35, 222}
_INT, _PTR, _STR = ct.c_int, ct.c_void_p, ct.c_char_p
_OUT = ct.POINTER(_PTR)
_INT_OUT = ct.POINTER(_INT)
_STRINGS = ct.POINTER(_STR)
_SIZE_OUT = ct.POINTER(ct.c_size_t)
_DRIVER = {
    "cuInit": [ct.c_uint],
    "cuDriverGetVersion": [_INT_OUT],
    "cuDeviceGet": [_INT_OUT, _INT],
    "cuDeviceGetUuid": [_PTR, _INT],
    "cuCtxGetDevice": [_INT_OUT],
    "cuModuleLoadData": [_OUT, _PTR],
    "cuModuleGetFunction": [_OUT, _PTR, _STR],
    "cuLaunchKernel": [_PTR, *([ct.c_uint] * 7), _PTR, _OUT, _OUT],
    "cuCtxSynchronize": [],
    "cuModuleUnload": [_PTR],
}
_NVRTC = {
    "nvrtcVersion": [_INT_OUT, _INT_OUT],
    "nvrtcCreateProgram": [_OUT, _STR, _STR, _INT, _STRINGS, _STRINGS],
    "nvrtcCompileProgram": [_PTR, _INT, _STRINGS],
    "nvrtcGetProgramLogSize": [_PTR, _SIZE_OUT],
    "nvrtcGetProgramLog": [_PTR, _PTR],
    "nvrtcGetPTXSize": [_PTR, _SIZE_OUT],
    "nvrtcGetPTX": [_PTR, _PTR],
    "nvrtcDestroyProgram": [_OUT],
}
_RUNTIME = {"cudaGetDeviceCount": [_INT_OUT], "cudaRuntimeGetVersion": [_INT_OUT]}


class CudaFailure(RuntimeError):
    """Retain the numeric result from a specific driver or runtime call."""

    def __init__(self, operation, code):
        self.operation, self.code = operation, code
        super().__init__(f"{operation} returned CUDA error {code}")


def _library(path, signatures):
    lib = ct.CDLL(str(path))
    for name, args in signatures.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = _INT
    return lib


def _call(lib, name, *args):
    code = getattr(lib, name)(*args)
    if code:
        if name in _DRIVER or name in _RUNTIME:
            raise CudaFailure(name, code)
        raise RuntimeError(f"{name} returned NVRTC error {code}")


def compile_ptx(nvrtc, sm, report):
    major, minor = _INT(), _INT()
    _call(nvrtc, "nvrtcVersion", ct.byref(major), ct.byref(minor))
    report["nvrtc"] = f"{major.value}.{minor.value}"
    if (major.value, minor.value) != (12, 8):
        raise RuntimeError("Expected CUDA 12.8 NVRTC")
    source = b'extern "C" __global__ void cosmos_probe(int *out) { out[0] = 42; }'
    option = f"--gpu-architecture=compute_{sm}"
    report["nvrtc_option"] = option
    prog = _PTR()
    _call(nvrtc, "nvrtcCreateProgram", ct.byref(prog), source, b"cosmos_probe.cu", 0, None, None)
    try:
        options = (_STR * 1)(option.encode("ascii"))
        code = nvrtc.nvrtcCompileProgram(prog, 1, options)
        size = ct.c_size_t()
        if code:
            _call(nvrtc, "nvrtcGetProgramLogSize", prog, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            _call(nvrtc, "nvrtcGetProgramLog", prog, log)
            raise RuntimeError(
                f"NVRTC compilation failed ({code}): {log.value.decode(errors='replace')}"
            )
        _call(nvrtc, "nvrtcGetPTXSize", prog, ct.byref(size))
        ptx = ct.create_string_buffer(size.value)
        _call(nvrtc, "nvrtcGetPTX", prog, ptx)
        if not ptx.value or ptx.raw[-1:] != b"\0":
            raise RuntimeError("NVRTC did not produce a terminated PTX program")
        report["ptx_sha256"] = hashlib.sha256(ptx.value).hexdigest()
        return ptx
    finally:
        _call(nvrtc, "nvrtcDestroyProgram", ct.byref(prog))


def execute_ptx(driver, ptx, output, stream):
    """JIT and run the probe on the current PyTorch stream, then check its device write."""
    module, function = _PTR(), _PTR()
    _call(driver, "cuModuleLoadData", ct.byref(module), ptx)
    try:
        _call(driver, "cuModuleGetFunction", ct.byref(function), module, b"cosmos_probe")
        pointer = _PTR(output.data_ptr())
        params = (_PTR * 1)(ct.cast(ct.byref(pointer), _PTR))
        _call(driver, "cuLaunchKernel", function, 1, 1, 1, 1, 1, 1, 0, _PTR(stream), params, None)
        _call(driver, "cuCtxSynchronize")
        if output.item() != 42:
            raise RuntimeError("The PTX kernel returned an incorrect value")
    finally:
        _call(driver, "cuModuleUnload", module)


def flash_attention(torch):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    shape = (1, 2, 64, 128)
    torch.manual_seed(195)
    inputs = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)
    ]
    with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
        output = torch.nn.functional.scaled_dot_product_attention(*inputs, dropout_p=0.0)
        output.float().square().mean().backward()
    torch.cuda.synchronize()
    if output.dtype != torch.bfloat16 or not torch.isfinite(output).all():
        raise RuntimeError("Invalid BF16 FlashAttention output")
    norms = [x.grad.float().norm().item() for x in inputs]
    if not all(math.isfinite(value) and value > 0 for value in norms):
        raise RuntimeError(f"Invalid FlashAttention Q/K/V gradients {norms}")
    return {"shape": list(shape), "dtype": str(output.dtype), "dropout": 0.0, "gradient_norms": norms}


def _gpu_identity(torch, driver, expected, report):
    props = torch.cuda.get_device_properties(0)
    device, current = _INT(), _INT()
    _call(driver, "cuDeviceGet", ct.byref(device), 0)
    _call(driver, "cuCtxGetDevice", ct.byref(current))
    if current.value != device.value:
        raise RuntimeError("The current CUDA context differs from the allocated device")
    raw_uuid = (ct.c_ubyte * 16)()
    _call(driver, "cuDeviceGetUuid", ct.byref(raw_uuid), device.value)
    uid = f"GPU-{uuid.UUID(bytes=bytes(raw_uuid))}"
    sm = props.major * 10 + props.minor
    gpu = report["gpu"] = dict(name=props.name, uuid=uid, sm=sm, total_bytes=props.total_memory)
    line = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uid,
            "--query-gpu=index,pci.bus_id,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=30,
    ).strip()
    index, bus, kernel_driver = [item.strip() for item in line.split(",")]
    gpu.update(
        physical_index=int(index),
        bus=bus,
        driver=kernel_driver,
        native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
        free_bytes=torch.cuda.mem_get_info()[0],
    )
    model, arch = GPU_MODELS[expected]
    if props.name != model or sm != arch or not gpu["native_bf16"]:
        raise RuntimeError(f"Expected a native BF16 {model} with SM{arch}, got {gpu}")
    return sm


def _loaded_libraries():
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return []
    names = ("libcuda.", "libcudart.", "libnvrtc", "libnvidia-ptxjitcompiler", "libcudnn", "libcublas")
    paths = [line.split(maxsplit=5)[-1] for line in maps.read_text().splitlines()]
    return sorted({path for path in paths if Path(path).name.startswith(names)})


def _verify_driver_mapping(
    report,
    native_dir=Path("/.singularity.d/libs"),
    compat=Path("/usr/local/cuda/compat/libcuda.so.1"),
    maps=Path("/proc/self/maps"),
):
    """Match the mapped file by inode so that symlinks and bind mounts work."""
    mapped = set()
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libcuda.so"):
            major, minor = (int(part, 16) for part in fields[3].split(":"))
            mapped.add((fields[5], os.makedev(major, minor), int(fields[4])))
    native = [p for p in native_dir.glob("libcuda.so*") if p.is_file()]
    report["libcuda"] = [row[0] for row in sorted(mapped)]
    report["driver_candidates"] = dict(native=[str(p) for p in native], compat=str(compat))
    if len(mapped) != 1:
        raise RuntimeError(f"Expected a single identifiable CUDA driver mapping, got {mapped}")
    path, device, inode = mapped.pop()

    def matches(candidate):
        stat = candidate.stat()
        return (stat.st_dev, stat.st_ino) == (device, inode)

    host_match = any(matches(p) for p in native)
    compat_match = compat.is_file() and matches(compat)
    expected = {"native": (True, False), "compat": (False, True)}
    if expected.get(report["driver_mode"]) != (host_match, compat_match):
        raise RuntimeError(f"Unverified {report['driver_mode']} CUDA driver mapping {path}")


def probe(expected, report):
    report["stage"] = "host_driver"
    kernel = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    report["kernel_module"] = kernel
    match = re.search(r"\b\d{3}\.\d+(?:\.\d+)?\b", kernel)
    report["host_driver"] = match.group() if match else None
    report["stage"] = "driver_init"
    driver = _library("libcuda.so.1", _DRIVER)
    _verify_driver_mapping(report)
    _call(driver, "cuInit", 0)
    version = _INT()
    _call(driver, "cuDriverGetVersion", ct.byref(version))
    report["cuDriverGetVersion"] = version.value
    wheel = Path(sysconfig.get_path("purelib")) / "nvidia"
    report["stage"] = "runtime_init"
    runtime = _library(wheel / "cuda_runtime/lib/libcudart.so.12", _RUNTIME)
    _call(runtime, "cudaRuntimeGetVersion", ct.byref(version))
    report["cudaRuntimeGetVersion"] = version.value
    if version.value != 12080:
        raise RuntimeError("Expected the wheel’s CUDA 12.8 runtime")
    count = _INT()
    _call(runtime, "cudaGetDeviceCount", ct.byref(count))
    report["visible_count"] = count.value
    if count.value != 1:
        raise RuntimeError(f"Expected one visible CUDA device, received {count.value}")
    report["stage"] = "torch_init"
    import torch

    report["torch"] = str(torch.__version__)
    report["torch_cuda"] = torch.version.cuda
    if torch.version.cuda != "12.8":
        raise RuntimeError("Expected a CUDA 12.8 PyTorch build")
    torch.cuda.init()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("PyTorch must see one GPU")
    torch.cuda.set_device(0)
    try:
        output = torch.zeros(1, dtype=torch.int32, device="cuda")
        sm = _gpu_identity(torch, driver, expected, report)
        report["stage"] = "nvrtc_compile"
        nvrtc = _library(wheel / "cuda_nvrtc/lib/libnvrtc.so.12", _NVRTC)
        ptx = compile_ptx(nvrtc, sm, report)
        report["stage"] = "ptx_jit"
        execute_ptx(driver, ptx, output, torch.cuda.current_stream().cuda_stream)
        report["ptx_kernel_verified"] = True
        report["stage"] = "flash_attention"
        report["flash_attention"] = flash_attention(torch)
        _verify_driver_mapping(report)
        report["stage"] = "complete"
    finally:
        report.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, choices=GPU_MODELS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = dict(
        job=os.environ.get("SLURM_JOB_ID"),
        expected_gpu=args.gpu,
        hostname=socket.gethostname(),
        visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
        started_epoch=time.time(),
        driver_mode=os.environ.get("COSMOS_DRIVER_MODE", "native"),
        cuda_error=None,
        exit_code=0,
        status="passed",
    )
    try:
        probe(args.gpu, report)
    except Exception as exc:
        report.update(
            status="failed",
            exit_code=1,
            exception=type(exc).__name__,
            detail=str(exc),
            traceback=traceback.format_exc(),
        )
        if isinstance(exc, CudaFailure):
            report.update(cuda_error=exc.code, operation=exc.operation)
            if exc.code in RETRYABLE:
                report["exit_code"] = 20
    report["libraries"] = _loaded_libraries()
    report["libcuda"] = [p for p in report["libraries"] if Path(p).name.startswith("libcuda.so")]
    report["ended_epoch"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(json.dumps(report, allow_nan=False), flush=True)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
