"""CPU tests exercise the probe's driver contracts without claiming a GPU result."""

import ctypes as ct
import json
import os
from types import SimpleNamespace
import uuid

import pytest

from scripts import probe_cosmos_cuda as probe


def put(ptr, value, dtype=ct.c_int):
    ct.cast(ptr, ct.POINTER(dtype))[0] = value
    return 0


@pytest.mark.parametrize("code,expected", [(35, 20), (222, 20), (803, 1), (804, 1), (2, 1), (999, 1)])
def test_exit_codes_are_tied_to_cuda_calls(tmp_path, monkeypatch, code, expected):
    def fail(gpu, report):
        report["stage"] = "ptx_jit"
        probe._call(SimpleNamespace(cuModuleLoadData=lambda: code), "cuModuleLoadData")

    monkeypatch.setenv("COSMOS_DRIVER_MODE", "native")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(probe, "probe", fail)
    destination = tmp_path / "hardware/probe.json"
    assert probe.main(["--gpu", "a6000", "--output", str(destination)]) == expected
    saved = json.loads(destination.read_text())
    assert (saved["status"], saved["job"], saved["exit_code"]) == ("failed", "123", expected)
    assert (saved["operation"], saved["cuda_error"]) == ("cuModuleLoadData", code)
    assert saved["stage"] == "ptx_jit" and saved["driver_mode"] == "native"


def test_compiler_error_is_never_a_cuda_retry(tmp_path, monkeypatch):
    def fail(gpu, report):
        probe._call(SimpleNamespace(nvrtcGetPTX=lambda: 222), "nvrtcGetPTX")

    monkeypatch.setattr(probe, "probe", fail)
    path = tmp_path / "failure.json"
    assert probe.main(["--gpu", "l40s", "--output", str(path)]) == 1
    saved = json.loads(path.read_text())
    assert saved["cuda_error"] is None and "NVRTC error 222" in saved["detail"]


def mapping(path, alias):
    stat = path.stat()
    dev = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}"
    return f"7100-7200 r-xp 00000000 {dev} {stat.st_ino} {alias}\n"


@pytest.mark.parametrize("mode", ["native", "compat"])
def test_mapping_uses_file_identity_across_mount_aliases(tmp_path, mode):
    host, compat, maps = tmp_path / "nv", tmp_path / "compat.so", tmp_path / "maps"
    host.mkdir()
    native = tmp_path / "host-driver"
    native.write_text("host")
    (host / "libcuda.so.1").symlink_to(native)
    compat.write_text("image")
    mapped = native if mode == "native" else compat
    line = mapping(mapped, "/not-visible-in-container/libcuda.so.570.26")
    maps.write_text(line * 2 + mapping(compat, "/other/libcudart.so.12"))
    record = {"driver_mode": mode}
    probe._verify_driver_mapping(record, host, compat, maps)
    assert record["libcuda"] == ["/not-visible-in-container/libcuda.so.570.26"]
    other = "native" if mode == "compat" else "compat"
    with pytest.raises(RuntimeError, match="Unverified"):
        probe._verify_driver_mapping({"driver_mode": other}, host, compat, maps)
    maps.write_text(line + mapping(compat, "/second/libcuda.so.1"))
    with pytest.raises(RuntimeError, match="single"):
        probe._verify_driver_mapping(record, host, compat, maps)
    maps.write_text("")
    with pytest.raises(RuntimeError, match="single"):
        probe._verify_driver_mapping(record, host, compat, maps)


@pytest.mark.parametrize("model,sm", [("a6000", 86), ("l40s", 89)])
def test_device_model_sm_uuid_and_native_bf16_are_all_required(monkeypatch, model, sm):
    uid = uuid.UUID("327d705a-646c-470d-85bc-c9f56ea9cc0e")
    props = SimpleNamespace(name=probe.GPU_MODELS[model][0], major=8, minor=sm % 10, total_memory=1000)
    cuda = SimpleNamespace(
        get_device_properties=lambda index: props,
        mem_get_info=lambda: (500, 1000),
        is_bf16_supported=lambda including_emulation: not including_emulation,
    )
    torch = SimpleNamespace(cuda=cuda)

    def identify(out, ordinal):
        assert ordinal == 0
        ct.memmove(out, uid.bytes, 16)
        return 0

    driver = SimpleNamespace(
        cuDeviceGet=lambda out, index: put(out, index),
        cuCtxGetDevice=lambda out: put(out, 0),
        cuDeviceGetUuid=identify,
    )

    def smi(cmd, **kwargs):
        assert cmd[2] == f"GPU-{uid}"
        return "2, 0000:0c:00.0, 570.26"

    monkeypatch.setattr(probe.subprocess, "check_output", smi)
    report = {}
    assert probe._gpu_identity(torch, driver, model, report) == sm
    assert report["gpu"]["uuid"] == f"GPU-{uid}" and report["gpu"]["physical_index"] == 2
    props.minor += 1
    with pytest.raises(RuntimeError, match="native BF16"):
        probe._gpu_identity(torch, driver, model, report)
    props.minor -= 1
    props.name += " variant"
    with pytest.raises(RuntimeError, match="native BF16"):
        probe._gpu_identity(torch, driver, model, report)
    props.name = probe.GPU_MODELS[model][0]
    cuda.is_bf16_supported = lambda including_emulation: False
    with pytest.raises(RuntimeError, match="native BF16"):
        probe._gpu_identity(torch, driver, model, report)


@pytest.mark.parametrize("sm", [86, 89])
def test_nvrtc_uses_virtual_arch_and_releases_program(sm):
    events = []
    payload = b".version 8.7\0"

    def compile_program(prog, count, options):
        assert prog.value == 9 and count == 1
        events.append(options[0])
        return 0

    def copy_program(prog, out):
        ct.memmove(out, payload, len(payload))
        return 0

    nvrtc = SimpleNamespace(
        nvrtcVersion=lambda a, b: put(a, 12) or put(b, 8),
        nvrtcCreateProgram=lambda prog, *_: put(prog, 9, ct.c_void_p),
        nvrtcCompileProgram=compile_program,
        nvrtcGetPTXSize=lambda prog, out: put(out, len(payload), ct.c_size_t),
        nvrtcGetPTX=copy_program,
        nvrtcDestroyProgram=lambda prog: events.append("destroyed") or 0,
    )
    report = {}
    assert probe.compile_ptx(nvrtc, sm, report).raw == payload
    assert events == [f"--gpu-architecture=compute_{sm}".encode(), "destroyed"]
    assert report["nvrtc"] == "12.8"
    nvrtc.nvrtcGetPTX = lambda *_: 6
    with pytest.raises(RuntimeError, match="NVRTC error 6"):
        probe.compile_ptx(nvrtc, sm, report)
    assert events[-1] == "destroyed"


def test_kernel_argument_and_stream_are_passed_by_driver_convention():
    seen = []
    output = SimpleNamespace(data_ptr=lambda: 12345, item=lambda: 42)

    def launch(function, *args):
        assert function.value == 2 and args[:7] == (1, 1, 1, 1, 1, 1, 0)
        stream, params, extra = args[7:]
        assert stream.value == 99 and extra is None
        assert ct.cast(params[0], ct.POINTER(ct.c_void_p))[0] == output.data_ptr()
        seen.append("launch")
        return 0

    driver = SimpleNamespace(
        cuModuleLoadData=lambda out, ptx: put(out, 1, ct.c_void_p),
        cuModuleGetFunction=lambda out, module, name: put(out, 2, ct.c_void_p),
        cuLaunchKernel=launch,
        cuCtxSynchronize=lambda: seen.append("sync") or 0,
        cuModuleUnload=lambda module: seen.append("unload") or 0,
    )
    probe.execute_ptx(driver, b"ptx", output, 99)
    assert seen == ["launch", "sync", "unload"]
    output.item = lambda: 0
    with pytest.raises(RuntimeError, match="incorrect value"):
        probe.execute_ptx(driver, b"ptx", output, 99)
    assert seen[-1] == "unload"
