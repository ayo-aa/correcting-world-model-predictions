"""Exercise the actual job wrapper with temporary scheduler and container commands."""

import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import uuid

import pytest

from scripts import preflight_cosmos_gpu as preflight


ROOT = Path(__file__).resolve().parents[1]


def executable(path, script):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\nset -eu\n" + script + "\n")
    path.chmod(0o700)


@pytest.fixture
def host(tmp_path):
    root = tmp_path / "project"
    source = root / "released"
    cluster = source / "cluster"
    cluster.mkdir(parents=True)
    for name in ("cosmos_environment.sh", "run_cosmos.sbatch"):
        shutil.copyfile(ROOT / "cluster" / name, cluster / name)
    spool = tmp_path / "slurm-script"
    shutil.copyfile(cluster / "run_cosmos.sbatch", spool)
    (root / "envs").mkdir()
    (root / "envs/cuda-13.0.2-devel-ubuntu24.04.sif").write_text("image")
    tools = tmp_path / "bin"
    executable(tools / "scontrol", 'printf "JobId=321 EndTime=%s Nodes=test\\n" "$TEST_END"')
    executable(tools / "date", '''
if [[ "$1" == -d ]]; then
    [[ "$2" == 2026-12-10T12:00:00 ]]
    echo 20000
else
    echo 18000
fi''')
    executable(tools / "ldconfig", '''
for lib in libEGL.so.1 libGL.so.1 libEGL_nvidia.so.0 libgthread-2.0.so.0 libX11.so.6 libpcre.so.1; do
    echo "$lib (libc6,x86-64) => /test/$lib"
done''')
    executable(tools / "apptainer", '''
printf '%s\\n' "$APPTAINERENV_CUDA_VISIBLE_DEVICES" "$@" > "$TEST_DIR/apptainer"
exit "$TEST_RC"''')
    executable(tools / "sbatch", '''
printf '%s\\n' "$@" >> "$TEST_DIR/submitted"
echo 987''')
    env = dict(PATH=str(tools) + os.pathsep + os.environ["PATH"], HOME=str(tmp_path),
               NNDL_ROOT=str(root), COSMOS_SOURCE=str(source), SLURM_JOB_ID="321",
               SLURM_JOB_END_TIME="999999", CUDA_VISIBLE_DEVICES="1", TEST_DIR=str(tmp_path),
               TEST_END="2026-12-10T12:00:00", TEST_RC="0")
    return spool, env


def run_host(host, **override):
    spool, env = host
    return subprocess.run(["bash", str(spool)], cwd=spool.parent, env={**env, **override},
                          capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize(("gpu", "directory"), [("l40s", "mvp-v1"), ("a6000", "mvp-v1-a6000")])
def test_absolute_source_and_actual_deadline_from_slurm(host, tmp_path, gpu, directory):
    result = run_host(host, COSMOS_GPU=gpu)
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "apptainer").read_text().splitlines()
    assert args[0] == "1" and "--nv" in args and "--cleanenv" in args
    assert args[-1] == str(Path(host[1]["COSMOS_SOURCE"]) / "cluster/run_cosmos.sbatch")
    assert any("SLURM_JOB_END_TIME=20000" in arg for arg in args)
    assert any(f"COSMOS_GPU={gpu}" in arg for arg in args)
    output = tmp_path / "project/cosmos/runs" / directory
    assert any(f"COSMOS_OUTPUT={output}," in arg for arg in args)
    assert not any("999999" in arg for arg in args)
    assert not (tmp_path / "submitted").exists()


@pytest.mark.parametrize("gpu", ["l40s", "a6000"])
def test_host_libraries_do_not_collide_with_apptainer_nv(host, tmp_path, gpu):
    result = run_host(host, COSMOS_GPU=gpu)
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "apptainer").read_text().splitlines()
    assert "--nv" in args
    # Apptainer's nvliblist.conf includes EGL and GL. Its layout rejects a
    # second mount of any of these destinations before the container starts.
    automatic = {f"/.singularity.d/libs/{lib}" for lib in ("libEGL.so.1", "libGL.so.1", "libEGL_nvidia.so.0")}
    binds = [args[i + 1] for i, arg in enumerate(args) if arg == "--bind"]
    destinations = [bind.split(":")[1] for bind in binds]
    assert automatic.isdisjoint(destinations)
    assert len(destinations) == len(set(destinations))
    assert not any(path.startswith("/.singularity.d/libs/") for path in destinations)
    for lib in ("libEGL_nvidia.so.0", "libEGL.so.1", "libGL.so.1", "libgthread-2.0.so.0", "libpcre.so.1"):
        assert f"/test/{lib}:/opt/cosmos-host-libs/{lib}:ro" in binds


@pytest.mark.parametrize("invalid", [{"TEST_END": "Unknown"}, {"CUDA_VISIBLE_DEVICES": ""}])
def test_missing_scheduler_input_blocks_launch(host, tmp_path, invalid):
    assert run_host(host, **invalid).returncode != 0
    assert not (tmp_path / "apptainer").exists()
    assert not (tmp_path / "submitted").exists()


def test_container_error_never_resubmits(host, tmp_path):
    assert run_host(host, TEST_RC="17").returncode == 17
    assert not (tmp_path / "submitted").exists()


@pytest.mark.parametrize(("gpu", "name", "sm"), [
    ("l40s", "NVIDIA L40S", 89), ("a6000", "NVIDIA RTX A6000", 86)])
def test_cuda_uuid_resolves_the_physical_device(monkeypatch, gpu, name, sm):
    monkeypatch.setenv("COSMOS_GPU", gpu)
    expected = uuid.UUID("b86f6696-6e86-45ee-8b1b-af64c65e5212")
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                           get_device_properties=lambda _: SimpleNamespace(name=name, major=8, minor=sm % 10),
                           is_bf16_supported=lambda including_emulation: not including_emulation,
                           mem_get_info=lambda: (45000, 46000))
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.8"))

    def cuda_uuid(buf, index):
        assert index == 0
        ctypes.memmove(buf, expected.bytes, 16)
        return 0

    def smi(args, **kwargs):
        assert args[:3] == ["nvidia-smi", "-i", f"GPU-{expected}"]
        return "1, 00000000:04:00.0, 570.18\n"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(preflight.ctypes, "CDLL", lambda _: SimpleNamespace(cuDeviceGetUuid=cuda_uuid))
    monkeypatch.setattr(preflight.subprocess, "check_output", smi)
    result = preflight.gpu_identity(torch)
    assert result["physical_index"] == 1 and result["visible"] == "0"
    assert result["sm"] == sm and result["native_bf16"] is True
    assert preflight.validate_renderer(f"{name}/PCIe/SSE2".encode(), result) == f"{name}/PCIe/SSE2"
    for wrong in ("NVIDIA RTX A6000 Ada", "NVIDIA RTX 6000 Ada Generation", "NVIDIA RTX A4000",
                  "NVIDIA L40", "NVIDIA R6000", "NVIDIA L40S extra"):
        with pytest.raises(RuntimeError, match="renderer"):
            preflight.validate_renderer(wrong.encode(), result)
        cuda.get_device_properties = lambda _, wrong=wrong: SimpleNamespace(name=wrong, major=8, minor=sm % 10)
        with pytest.raises(RuntimeError, match="Expected"):
            preflight.gpu_identity(torch)
    assert result["total_bytes"] == 46000 and result["free_bytes"] == 45000
    cuda.device_count = lambda: 2
    with pytest.raises(RuntimeError, match="one visible"):
        preflight.gpu_identity(torch)


def test_preflight_rejects_changed_inputs(tmp_path, monkeypatch):
    files = []
    for name in ("policy/Cosmos-Policy-LIBERO-Predict2-2B.pt", "policy/libero_dataset_statistics.json",
                 "policy/libero_t5_embeddings.pkl", "tokenizer/tokenizer/tokenizer.pth"):
        path = tmp_path / "models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        files.append({"path": "models/" + name, "bytes": path.stat().st_size, "sha256": preflight.checksum(path)})
    monkeypatch.setenv("COSMOS_TOKENIZER_PATH", str(tmp_path / files[-1]["path"]))
    monkeypatch.setattr(preflight, "TOKENIZER_SHA256", files[-1]["sha256"])
    monkeypatch.setattr(preflight, "TOKENIZER_BYTES", files[-1]["bytes"])
    monkeypatch.setattr(preflight, "POLICY_FILES", {
        Path(entry["path"]).name: (entry["bytes"], entry["sha256"]) for entry in files[:-1]})
    manifest = dict(policy={"revision": preflight.POLICY_REV}, tokenizer={"revision": preflight.TOKENIZER_REV},
                    assets={"revision": preflight.ASSETS_REV}, files=files)
    (tmp_path / "assets-manifest.json").write_text(json.dumps(manifest))
    assert preflight.verify_inputs(tmp_path)["policy"] == preflight.POLICY_REV
    (tmp_path / files[0]["path"]).write_bytes(b"a" * files[0]["bytes"])
    with pytest.raises(ValueError, match="Invalid local Cosmos"):
        preflight.verify_inputs(tmp_path)
    files[0]["sha256"] = preflight.checksum(tmp_path / files[0]["path"])
    (tmp_path / "assets-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differs from the pinned NVIDIA"):
        preflight.verify_inputs(tmp_path)


@pytest.mark.parametrize("outcome", ["complete", "failed", "paused", "expired"])
def test_preflight_uses_remaining_time_and_records_terminal_state(monkeypatch, tmp_path, outcome):
    clock = [1000.0]
    monkeypatch.setattr(preflight, "time", SimpleNamespace(time=lambda: clock[0]))
    for key, value in dict(COSMOS_ROOT=tmp_path, COSMOS_OUTPUT=tmp_path, SLURM_JOB_ID=321,
                           SLURM_JOB_END_TIME=1500).items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(preflight, "gpu_identity", lambda _: {"physical_index": 1})
    monkeypatch.setattr(preflight, "verify_probe", lambda *_: {"mode": "native"})
    monkeypatch.setattr(preflight, "init_libero_environment", lambda: None)
    monkeypatch.setattr(preflight, "runtime_versions", lambda _: ({"cuda": "12.8"}, ["libnvrtc.so.12"]))
    monkeypatch.setattr(preflight, "verify_inputs", lambda _: {})
    calls = []

    def render(_):
        clock[0] += 340 if outcome == "expired" else 30
        return {"renderer": "test"}

    def experiment(args):
        calls.append(args)
        if outcome == "failed":
            raise RuntimeError("worker failed")
        if outcome == "paused":
            raise SystemExit(75)

    monkeypatch.setattr(preflight, "check_render", render)
    monkeypatch.setattr(preflight, "experiment_main", experiment)
    if outcome in ("paused", "expired"):
        with pytest.raises(SystemExit) as exc:
            preflight.launch()
        assert exc.value.code == 75
    elif outcome == "failed":
        with pytest.raises(RuntimeError, match="worker failed"):
            preflight.launch()
    else:
        preflight.launch()
    record = json.loads((tmp_path / "hardware/job_321.json").read_text())
    assert record["status"] == ("paused" if outcome == "expired" else outcome)
    assert record["deadline_epoch"] == 1320
    if outcome == "expired":
        assert not calls
    else:
        args, = calls
        assert args[args.index("--max-seconds") + 1] == "290"
        assert args[args.index("--stage") + 1] == "all"


@pytest.mark.parametrize("case", ["productive", "productive_a6000", "no_progress", "wrong_job",
                                  "wrong_gpu", "failed", "incomplete"])
def test_only_a_verified_productive_pause_continues(host, tmp_path, case):
    output = tmp_path / "project/cosmos/runs/custom"
    previous = output / "train/chunk_000"
    previous.mkdir(parents=True)
    (previous / "record.json").write_text("{}")
    executable(tmp_path / "bin/apptainer", '''
if [[ "$CASE" != no_progress ]]; then
    mkdir -p "$COSMOS_OUTPUT/train/chunk_001"
    echo '{}' > "$COSMOS_OUTPUT/train/chunk_001/record.json"
fi
job=321
gpu="$COSMOS_GPU"
if [[ "$CASE" == wrong_gpu ]]; then gpu=a6000; fi
worker=paused
status=paused
if [[ "$CASE" == wrong_job ]]; then job=123; fi
if [[ "$CASE" == failed ]]; then worker=failed; fi
if [[ "$CASE" == incomplete ]]; then status=running; fi
printf '{"job":"%s","status":"%s","requested_gpu":"%s"}\\n' "$job" "$worker" "$gpu" > "$COSMOS_OUTPUT/hardware/job_321.json"
printf '{"status":"%s"}\\n' "$status" > "$COSMOS_OUTPUT/status.json"
exit 75''')
    gpu = "a6000" if case == "productive_a6000" else "l40s"
    result = run_host(host, COSMOS_OUTPUT=str(output), CASE=case, COSMOS_GPU=gpu)
    submission = tmp_path / "submitted"
    receipt = output / "hardware/continuation_321.json"
    if case.startswith("productive"):
        assert result.returncode == 0, result.stderr
        args = submission.read_text().splitlines()
        assert args.count("--dependency=afterok:321") == 1
        assert "--kill-on-invalid-dep=yes" in args
        assert f"--job-name=nndl-cosmos-{gpu}" in args
        assert f"--gres=gpu:{'A6000' if gpu == 'a6000' else 'l40s'}:1" in args
        assert any(f"COSMOS_GPU={gpu}" in arg for arg in args)
        assert any(f"COSMOS_SOURCE={host[1]['COSMOS_SOURCE']}" in arg for arg in args)
        assert args[-1] == str(Path(host[1]["COSMOS_SOURCE"]) / "cluster/run_cosmos.sbatch")
        assert any(f"COSMOS_OUTPUT={output}" in arg for arg in args)
        assert json.loads(receipt.read_text()) == {
            "parent_job": "321", "continuation_job": "987", "status": "submitted"}
    else:
        assert result.returncode != 0
        assert not submission.exists() and not receipt.exists()


@pytest.fixture
def container(host, tmp_path):
    root = tmp_path / "project"
    cosmos = root / "cosmos"
    (cosmos / "vendor/cosmos-policy").mkdir(parents=True)
    for name in ("environment-ready.json", "assets-manifest.json"):
        (cosmos / name).write_text("{}")
    nvidia = root / "envs/cosmos-cu128/nvidia"
    for name in ("cuda_nvrtc/lib/libnvrtc.so.12", "cudnn/lib/libcudnn.so.9"):
        path = nvidia / name
        path.parent.mkdir(parents=True)
        path.write_text("library")
    executable(root / "envs/cosmos-cu128/bin/python", '''
if [[ "$1" == "-c" ]]; then
    echo "$COSMOS_RUNTIME/nvidia"
    exit 0
fi
if [[ "$2" == */probe_cosmos_cuda.py ]]; then
    printf '%s\\n' "$COSMOS_DRIVER_MODE" "$LD_LIBRARY_PATH" "$@" >> "$TEST_DIR/probes"
    if [[ "$COSMOS_DRIVER_MODE" == native ]]; then exit "${NATIVE_RC:-0}"; fi
    exit "${COMPAT_RC:-0}"
fi
printf '%s\\n' "$CUDA_HOME" "$CUDNN_HOME" "$LD_LIBRARY_PATH" "$HF_HUB_OFFLINE" "$@" > "$TEST_DIR/worker"
printf '%s\\n' "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$COSMOS_DRIVER_MODE" > "$TEST_DIR/cache"
exit "$TEST_RC"''')
    executable(tmp_path / "bin/timeout", '''
printf '%s\\n' "$@" > "$TEST_DIR/timeout"
while [[ $1 == --* ]]; do shift; done
shift
exec "$@"''')
    host[1].update(NNDL_IN_COSMOS_IMAGE="1", SLURM_JOB_END_TIME="20000",
                   LD_LIBRARY_PATH="/usr/local/cuda/compat:/usr/local/cuda-13.0/compat:/site/lib")
    return host, nvidia


@pytest.mark.parametrize("code", [0, 75, 17])
def test_inner_process_pins_cuda_libraries_and_preserves_exit_status(container, tmp_path, code):
    host, nvidia = container
    result = run_host(host, TEST_RC=str(code), COSMOS_GPU="a6000")
    assert result.returncode == code, result.stderr
    probe = (tmp_path / "probes").read_text().splitlines()
    assert probe[0] == "native" and "/compat" not in probe[1] and "/site/lib" in probe[1]
    assert probe[probe.index("--gpu") + 1] == "a6000"
    assert probe[-1].endswith("/mvp-v1-a6000/hardware/probe_321_native.json")
    triton, cuda, mode = (tmp_path / "cache").read_text().splitlines()
    assert "/a6000/" in triton and "/a6000/" in cuda and mode == "native"
    timeout = (tmp_path / "timeout").read_text().splitlines()
    assert "--preserve-status" in timeout and "1850s" in timeout and "--kill-after=90s" in timeout
    nvrtc, cudnn, libraries, offline, *args = (tmp_path / "worker").read_text().splitlines()
    assert nvrtc == str(nvidia / "cuda_nvrtc") and cudnn == str(nvidia / "cudnn")
    assert {f"{nvrtc}/lib", f"{cudnn}/lib"} <= set(libraries.split(":"))
    for path in (probe[1], libraries):
        entries = path.split(":")
        assert entries.index("/.singularity.d/libs") < entries.index("/opt/cosmos-host-libs")
    assert offline == "1" and args[-1] == str(Path(host[1]["COSMOS_SOURCE"]) / "scripts/preflight_cosmos_gpu.py")
    assert not (tmp_path / "submitted").exists()


@pytest.mark.parametrize("gpu", ["a6000", "l40s"])
@pytest.mark.parametrize("alias", ["direct", "symlink", "descendant", "ancestor"])
def test_output_guard_rejects_cross_gpu_aliases(host, tmp_path, gpu, alias):
    runs = tmp_path / "project/cosmos/runs"
    other = runs / ("mvp-v1" if gpu == "a6000" else "mvp-v1-a6000")
    other.mkdir(parents=True)
    (runs / "alias").symlink_to(other, target_is_directory=True)
    output = {"direct": other, "symlink": runs / "alias", "descendant": other / "logs", "ancestor": runs}[alias]
    result = run_host(host, COSMOS_GPU=gpu, COSMOS_OUTPUT=str(output))
    assert result.returncode != 0 and "overlaps" in result.stderr
    assert not (tmp_path / "apptainer").exists()
    assert not list(other.iterdir())


def test_invalid_request_never_launches(host, tmp_path):
    result = run_host(host, COSMOS_GPU="a4000")
    assert result.returncode != 0 and "COSMOS_GPU" in result.stderr
    assert not (tmp_path / "apptainer").exists()


@pytest.mark.parametrize(("native", "compat", "expected"), [
    (1, 0, 1), (124, 0, 124), (20, 1, 1), (20, 20, 20), (20, 0, 0)])
def test_separate_compatibility_retry_only_on_classified_failure(container, tmp_path, native, compat, expected):
    host, _ = container
    # Point only the disposable spool copy at the fixture's simulated SIF directory.
    fake = tmp_path / "compat"
    fake.mkdir()
    (fake / "libcuda.so.1").write_text("compatibility driver")
    script = host[0]
    script.write_text(script.read_text().replace("compat=/usr/local/cuda/compat", f"compat={fake}"))
    result = run_host(host, NATIVE_RC=str(native), COMPAT_RC=str(compat), COSMOS_GPU="a6000")
    assert result.returncode == expected, result.stderr
    probes = (tmp_path / "probes").read_text().splitlines()
    assert probes.count("native") == 1
    assert probes.count("compat") == int(native == 20)
    assert (tmp_path / "worker").exists() == (expected == 0)
    if native == 20:
        assert probes[probes.index("compat") + 1].split(":")[0] == str(fake)
        assert probes[-1].endswith("/probe_321_compat.json")
    if expected == 0:
        assert (tmp_path / "cache").read_text().splitlines()[-1] == "compat"


@pytest.mark.parametrize("error", [35, 222, 803, 804, None])
def test_driver_report_rejects_unsupported_cuda_and_mismatched_gpu(tmp_path, monkeypatch, error):
    monkeypatch.setenv("COSMOS_GPU", "a6000")
    monkeypatch.setenv("COSMOS_DRIVER_MODE", "compat")
    gpu = {"name": "NVIDIA RTX A6000", "uuid": "GPU-abc", "sm": 86, "native_bf16": True}
    native = dict(job="321", status="failed", driver_mode="native", expected_gpu="a6000",
                  exit_code=20, cuda_error=error)
    compat = dict(job="321", status="passed", driver_mode="compat", expected_gpu="a6000",
                  exit_code=0, gpu=gpu, stage="complete", ptx_kernel_verified=True,
                  flash_attention={"gradient_norms": [1, 2, 3]})
    (tmp_path / "probe_321_native.json").write_text(json.dumps(native))
    (tmp_path / "probe_321_compat.json").write_text(json.dumps(compat))
    if error in (35, 222):
        assert preflight.verify_probe(tmp_path, "321", gpu)["mode"] == "compat"
        with pytest.raises(RuntimeError, match="current allocated GPU"):
            preflight.verify_probe(tmp_path, "321", dict(gpu, uuid="GPU-def"))
    else:
        with pytest.raises(RuntimeError, match="compatibility retry"):
            preflight.verify_probe(tmp_path, "321", gpu)
