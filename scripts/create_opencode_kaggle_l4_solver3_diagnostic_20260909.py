#!/usr/bin/env python3
"""Build the private, two-phase Qwen3.8 NVFP4 Kaggle L4 diagnostic notebook.

The notebook is intentionally generated from the two already-prepared,
label-safe panels and the frozen solver bundle.  It does not read a solution
file and it never computes a score.  A Kaggle run is therefore a runtime
diagnostic; any official score remains a separate host-side operation.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import textwrap


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PANEL = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_l4_rlm_solver3_landlock_20260909_prepared/bundle/challenges.json"
)
PUBLIC_PANEL = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm_27b_native_continue_random15_20260909_importfix1_prepared/"
    "bundle/challenges.json"
)
BUNDLE_ROOT = Path("/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v2_prepared/bundle")
OUT = ROOT / "notebooks" / "arc2026-opencode-qwen38-l4x4-solver3-training-public-diagnostic-20260909.ipynb"

MODEL_DATASET = "jcole75/qwen38-27b-nvfp4-hf-snapshot"
WHEEL_DATASET = "jcole75/qwen38-vllm0271-cu130-packs-20260822bm"
RUNTIME_DATASET = "jcole75/arc2026-qwen38-opencode-runtime"
MODEL_CONFIG_SHA256 = "1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c"
WHEEL_MANIFEST_SHA256 = "3e3320dc0c3d3711e25662f95cf9cb7310297577af4eaab7bee373471aabde6b"
TRAIN_IDS = ["332efdb3", "d4c90558", "18286ef8"]
PUBLIC_IDS = [
    "8e5c0c38", "6e4f6532", "aa4ec2a5", "16b78196", "7b3084d4",
    "dd6b8c4b", "2d0172a1", "58490d8a", "981571dc", "8f3a5a89",
    "4c7dc4dd", "faa9f03d", "88bcf3b4", "db695cfb", "a32d8b75",
]


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_label_free_panel(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    panel = json.loads(raw)
    if not isinstance(panel, dict):
        raise ValueError(f"panel is not an object: {path}")
    for task_id, task in panel.items():
        if not isinstance(task, dict) or not isinstance(task.get("train"), list):
            raise ValueError(f"malformed training task {task_id} in {path}")
        for pair in task.get("train", []):
            if set(pair) != {"input", "output"}:
                raise ValueError(f"malformed training pair {task_id} in {path}")
        for pair in task.get("test", []):
            if set(pair) != {"input"}:
                raise ValueError(
                    f"test label or extra field found in {task_id} in {path}: {sorted(pair)}"
                )
    return raw, panel


def bundle_archive() -> bytes:
    """Compress only the frozen solver bundle, excluding caches and pyc files."""
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:") as tar:
        for path in sorted(BUNDLE_ROOT.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = path.relative_to(BUNDLE_ROOT)
            info = tar.gettarinfo(str(path), arcname=str(rel))
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with path.open("rb") as stream:
                tar.addfile(info, stream)
    return gzip.compress(tar_buf.getvalue(), compresslevel=6, mtime=0)


def compressed_b64(raw: bytes) -> str:
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def source_cell(train_b64: str, public_b64: str, bundle_b64: str, metadata: dict) -> str:
    # Keep the notebook self-contained so no repository or training corpus is
    # silently uploaded as a code/data attachment.
    # This is Python source, so use repr rather than JSON (JSON's lowercase
    # true/false/null tokens are not valid Python literals).
    constants = repr(
        {
            "TRAIN_B64": train_b64,
            "PUBLIC_B64": public_b64,
            "BUNDLE_B64": bundle_b64,
            "METADATA": metadata,
        },
    )
    body = r'''# Private ARC-AGI-2 OpenCode L4x4 diagnostic.
# This cell owns the entire run: setup and model startup are inside the same
# 6,000-second clock, and the training canary must pass before public random15.
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request

CONSTANTS = __CONSTANTS__
META = CONSTANTS["METADATA"]
RUN_ID = META["run_id"]
WORK = Path("/kaggle/working") / RUN_ID
WORK.mkdir(parents=True, exist_ok=True)
STARTED = time.time()
MAX_SECONDS = 6000.0
TRAIN_SECONDS = 1800.0
ARCHIVE_RESERVE = 180.0
MODEL_ID = "qwen38-l4-tp4-context262144-v2"
SERVER_PORT = 8042
SERVER = None
RUNNER = None
STOP_EVENT = threading.Event()
STATE = {
    "schema": "opencode-kaggle-l4x4-solver3-training-public-diagnostic-v1",
    "run_id": RUN_ID,
    "status": "starting",
    "started_unix": STARTED,
    "max_seconds": MAX_SECONDS,
    "training_phase_seconds": TRAIN_SECONDS,
    "archive_reserve_seconds": ARCHIVE_RESERVE,
    "model_id": MODEL_ID,
    "training_task_ids": META["training_task_ids"],
    "public_task_ids": META["public_task_ids"],
    "query_labels_read": False,
    "embedded_payload_contains_query_labels": False,
    "solver_query_labels_available": False,
    "host_scoring_performed": False,
    "official_score_available": False,
    "server": {},
    "phases": {},
}


def now():
    return time.time()


def remaining():
    return max(0.0, STARTED + MAX_SECONDS - now())


def write_json(name, value):
    path = WORK / name
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(f"[{now()-STARTED:.1f}s] saved {name}", flush=True)
    return path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command(argv, *, timeout=60, env=None, stdout=None):
    if remaining() <= 5:
        raise TimeoutError("global diagnostic clock exhausted")
    limit = min(float(timeout), max(1.0, remaining() - 3.0))
    return subprocess.run(
        argv, check=False, text=True, capture_output=stdout is None,
        timeout=limit, env=env,
    )


def terminate_process(process, grace=20):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    def group_exists():
        try:
            os.killpg(process.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    deadline = now() + min(grace, max(1.0, remaining() - 3.0))
    while group_exists() and now() < deadline:
        time.sleep(0.5)
    if group_exists():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _signal(signum, _frame):
    STATE["signal"] = int(signum)
    STOP_EVENT.set()
    terminate_process(RUNNER, grace=5)
    terminate_process(SERVER, grace=5)
    raise SystemExit(128 + int(signum))


signal.signal(signal.SIGTERM, _signal)
signal.signal(signal.SIGINT, _signal)


def watchdog():
    # Leave enough wall time for process cleanup, a small receipt, and archive.
    deadline = STARTED + MAX_SECONDS - 45.0
    while not STOP_EVENT.is_set() and now() < deadline:
        time.sleep(min(2.0, max(0.1, deadline - now())))
    if STOP_EVENT.is_set():
        return
    STATE["watchdog_fired"] = True
    write_json("BUDGET_CENSORED.json", {
        "reason": "global_watchdog", "started_unix": STARTED,
        "observed_unix": now(), "max_seconds": MAX_SECONDS,
        "runner_pid": RUNNER.pid if RUNNER is not None else None,
        "server_pid": SERVER.pid if SERVER is not None else None,
    })
    STOP_EVENT.set()
    terminate_process(RUNNER, grace=5)
    terminate_process(SERVER, grace=5)


WATCHDOG = threading.Thread(target=watchdog, name="diagnostic-watchdog", daemon=True)
WATCHDOG.start()


def find_input(slug):
    """Resolve an attached Kaggle dataset without falling back to downloads."""
    short = slug.rsplit("/", 1)[-1]
    roots = [
        Path("/kaggle/input") / short,
        Path("/kaggle/input") / slug.replace("/", "-"),
        Path("/kaggle/input/datasets") / slug,
    ]
    for root in roots:
        if root.exists():
            return root
    raise FileNotFoundError(f"required offline attachment is missing: {slug}")


def first_named(root, filename):
    direct = root / filename
    if direct.is_file():
        return direct
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"{filename} not found under {root}")
    return matches[0]


def enforce_four_l4():
    result = command([
        "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ], timeout=30)
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    parsed = []
    for line in rows:
        fields = [part.strip() for part in line.split(",")]
        parsed.append({"raw": line, "index": fields[0] if fields else None,
                       "name": fields[1] if len(fields) > 1 else None,
                       "memory_total": fields[2] if len(fields) > 2 else None,
                       "driver": fields[3] if len(fields) > 3 else None,
                       "compute_cap": fields[4] if len(fields) > 4 else None})
    STATE["gpu_rows"] = parsed
    if result.returncode != 0 or len(parsed) != 4 or any("L4" not in str(row["name"]) for row in parsed):
        raise RuntimeError("diagnostic requires exactly four NVIDIA L4 GPUs")
    write_json("GPU_ALLOCATION.json", {
        "required": {"count": 4, "name_substring": "L4"},
        "observed": parsed,
        "enforced": True,
    })


def unpack_embedded_bundle():
    bundle = WORK / "bundle"
    bundle.mkdir(exist_ok=True)
    raw = gzip.decompress(base64.b64decode(CONSTANTS["BUNDLE_B64"]))
    archive_sha = hashlib.sha256(raw).hexdigest()
    with tarfile.open(fileobj=__import__("io").BytesIO(raw), mode="r:gz") as tar:
        for member in tar.getmembers():
            target = (bundle / member.name).resolve()
            if not str(target).startswith(str(bundle.resolve()) + os.sep):
                raise RuntimeError("embedded bundle path traversal")
            if not member.isfile():
                raise RuntimeError("embedded bundle contains a non-regular member")
        tar.extractall(bundle)
    sums = bundle / "SHA256SUMS"
    if not sums.is_file():
        raise FileNotFoundError("embedded solver bundle has no SHA256SUMS")
    checked = 0
    for line in sums.read_text().splitlines():
        fields = line.split(None, 1)
        if len(fields) != 2:
            continue
        expected, name = fields
        path = bundle / name.lstrip("* ")
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"embedded solver bundle manifest mismatch: {name}")
        checked += 1
    if checked == 0:
        raise RuntimeError("embedded solver bundle manifest was empty")
    STATE["bundle"] = {"path": str(bundle), "archive_sha256": archive_sha}
    return bundle


def proot_cpu_probe(bundle):
    """Admit the offline Kaggle PRoot runtime using actual child operations."""
    sys.path.insert(0, str(bundle))
    sys.path.insert(0, str(bundle / "scripts"))
    from src.modules.opencode_arc_runner import (
        build_proot_sandbox_command, proot_launcher_env,
        build_proot_python_runtime_probe_command, PROOT_RUNTIME_WRITE_DENIED_MARKER,
    )
    from probe_opencode_proot_native_tools import run_probe

    binaries = STATE["runtime"]["binaries"]
    scratch = WORK / "proot_cpu_probe"
    scratch.mkdir(exist_ok=True)
    (scratch / "probe_marker.json").unlink(missing_ok=True)
    outside = WORK / "proot_host_only.txt"
    outside.write_text("host-only-canary\n")
    outside.chmod(0o644)
    with outside.open("rb") as held:
        paths = [str(outside), "/kaggle/input", f"/proc/{os.getpid()}/fd/{held.fileno()}",
                 f"/proc/{os.getpid()}/root"]
        source = (
            "import json,os\nfrom pathlib import Path\n"
            f"paths={paths!r}\nresult={{}}\n"
            "for name in paths:\n"
            " try:\n"
            "  p=Path(name)\n"
            "  list(p.iterdir()) if p.is_dir() else p.read_bytes()\n"
            "  result[name]='allowed'\n"
            " except OSError:\n"
            "  result[name]='denied'\n"
            "assert all(v=='denied' for v in result.values()), result\n"
            "assert os.getuid()!=0\n"
            "Path('/workspace/probe_marker.json').write_text(json.dumps(result))\n"
            "print(json.dumps({'uid':os.getuid(),'path_denials':result}))\n"
        )
        command = build_proot_sandbox_command(
            scratch_dir=scratch, command=["/opt/arc-python/bin/python3", "-I", "-c", source],
            proot_bin=binaries["proot"], expose_host_proc_to_trusted_command=True,
            trusted_python_bin=sys.executable,
        )
        completed = subprocess.run(command, cwd=scratch, env=proot_launcher_env(),
                                   capture_output=True, text=True, timeout=30, check=False)
    result = {"returncode": completed.returncode, "stdout": completed.stdout,
              "stderr": completed.stderr, "command": command,
              "network_policy": "outer-offline-loopback-only",
              "per_port_network_isolation": False}
    write_json("PROOT_CPU_PROBE.json", result)
    if completed.returncode != 0 or not (scratch / "probe_marker.json").is_file():
        raise RuntimeError("PRoot file/process isolation probe failed: " + completed.stderr[-2000:])
    runtime_command = build_proot_python_runtime_probe_command(
        scratch_dir=scratch, proot_bin=binaries["proot"], trusted_python_bin=sys.executable,
        proot_exposes_host_proc=True,
    )
    checked = subprocess.run(runtime_command, cwd=scratch, env=proot_launcher_env(),
                             capture_output=True, text=True, timeout=30, check=False)
    write_json("PROOT_PYTHON_PROBE.json", {"returncode": checked.returncode,
               "stdout": checked.stdout, "stderr": checked.stderr})
    if checked.returncode != 0 or PROOT_RUNTIME_WRITE_DENIED_MARKER not in checked.stdout:
        raise RuntimeError("PRoot trusted Python runtime probe failed")
    native = run_probe(opencode=Path(binaries["opencode"]), proot=Path(binaries["proot"]),
                       timeout_s=60, native_tools_verified=False)
    write_json("PROOT_NATIVE_TOOLS_PROBE.json", native)
    probe = native["probe"]
    validation = probe["validation"]
    positive = [value for key, value in validation.items() if key != "native_read_or_edit_used"]
    if (probe["returncode"] != 0 or probe["timed_out"] or not all(positive)
            or validation.get("native_read_or_edit_used") is not False):
        raise RuntimeError("PRoot bash-read/native-write probe failed")
    STATE["sandbox"] = {"mode": "proot", "path_process_probe": result,
                        "native_tools_verified": False, "bash_read_write_probe_passed": True,
                        "network_policy": "outer-offline-loopback-only"}


def write_panels(bundle):
    train_raw = gzip.decompress(base64.b64decode(CONSTANTS["TRAIN_B64"]))
    public_raw = gzip.decompress(base64.b64decode(CONSTANTS["PUBLIC_B64"]))
    train = json.loads(train_raw)
    public = json.loads(public_raw)
    for label, panel, expected in (("training", train, META["training_task_ids"]),
                                   ("public", public, META["public_task_ids"])):
        if set(panel) != set(expected):
            raise RuntimeError(f"{label} panel order/IDs drifted")
        for task_id, task in panel.items():
            for test in task.get("test", []):
                if set(test) != {"input"}:
                    raise RuntimeError(f"{label} panel contains a query label: {task_id}")
    train_path = WORK / "training_challenges.json"
    public_path = WORK / "public_challenges.json"
    train_path.write_bytes(train_raw)
    public_path.write_bytes(public_raw)
    baseline = WORK / "empty_baseline.json"
    baseline.write_text("{}\n")
    STATE["panels"] = {
        "training": {"path": str(train_path), "sha256": digest(train_path), "task_count": len(train)},
        "public": {"path": str(public_path), "sha256": digest(public_path), "task_count": len(public)},
        "query_labels_read": False,
        "embedded_payload_contains_query_labels": False,
        "solver_query_labels_available": False,
    }
    return train_path, public_path, baseline


def prepare_runtime():
    runtime_dataset = find_input(META["runtime_dataset"])
    runtime_dir = WORK / "runtime"
    runtime_dir.mkdir(exist_ok=True)
    runtime = {}
    runtime_receipt = {}
    for name in ("opencode", "bwrap", "proot"):
        path = first_named(runtime_dataset, name)
        target = runtime_dir / name
        shutil.copy2(path, target)
        target.chmod(0o755)
        expected = {"proot": "198525ee66c651cb9f93a4122509d0d9b767ff14e8bc17dab635993c836deb6a",
                    "opencode": "c9485f62576606dbde6404647405df2401fada964b7f669f799dc125dbbeff99"}.get(name)
        if expected and digest(target) != expected:
            raise RuntimeError(f"unverified runtime binary hash: {name}")
        version = None
        try:
            probe = subprocess.run([str(target), "--version"], capture_output=True,
                                   text=True, timeout=min(20, max(2, int(remaining() - 5))), check=False)
            version = (probe.stdout or probe.stderr or "").strip()[-1000:]
        except (OSError, subprocess.TimeoutExpired) as exc:
            version = f"probe_error:{type(exc).__name__}"
        runtime[name] = str(target)
        runtime_receipt[name] = {"source": str(path), "path": str(target),
                                 "bytes": target.stat().st_size, "sha256": digest(target),
                                 "version": version}
    STATE["runtime"] = {"dataset": META["runtime_dataset"], "binaries": runtime,
                         "receipt": runtime_receipt}
    write_json("RUNTIME_IDENTITY.json", STATE["runtime"])
    return runtime


def prepare_assets():
    model_dataset = find_input(META["model_dataset"])
    model_config = first_named(model_dataset, "config.json")
    if digest(model_config) != META["model_config_sha256"]:
        raise RuntimeError("NVFP4 model config hash mismatch")
    model_root = model_config.parent
    index_path = model_root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weight_names = sorted(set(index.get("weight_map", {}).values()))
    else:
        # The published snapshot is also valid in the compact two-file form
        # used by the GH200 server (model + optional MTP shard).
        weight_names = [
            name for name in ("model.safetensors", "model_mtp.safetensors")
            if (model_root / name).is_file()
        ]
        if "model.safetensors" not in weight_names:
            raise FileNotFoundError("model index and model.safetensors are both missing")
    missing = [name for name in weight_names if not (model_root / name).is_file()]
    if missing:
        raise FileNotFoundError("NVFP4 model shards missing: " + ",".join(missing[:5]))
    model_files = {name: {"bytes": (model_root / name).stat().st_size} for name in weight_names}
    STATE["model"] = {
        "dataset": META["model_dataset"], "root": str(model_root),
        "config_sha256": digest(model_config),
        "index_sha256": digest(index_path) if index_path.is_file() else None,
        "weights": model_files,
    }

    wheel_dataset = find_input(META["wheel_dataset"])
    manifest = first_named(wheel_dataset, "wheelhouse_pack_manifest_v1.json")
    if digest(manifest) != META["wheel_manifest_sha256"]:
        raise RuntimeError("vLLM wheelhouse manifest hash mismatch")
    manifest_data = json.loads(manifest.read_text())
    packs = []
    for name, entry in sorted(manifest_data.get("packs", {}).items()):
        matches = sorted(wheel_dataset.rglob(name))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected exactly one wheel pack {name}")
        pack = matches[0]
        if pack.stat().st_size != int(entry["size"]):
            raise RuntimeError(f"wheel pack size mismatch: {name}")
        packs.append((pack, entry))
    cache_root = Path("/tmp") / f"{RUN_ID}_assets"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    wheel_dir = cache_root / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for pack, entry in packs:
        if digest(pack) != entry["sha256"]:
            raise RuntimeError(f"wheel pack hash mismatch: {pack.name}")
        with tarfile.open(pack, "r:*") as tar:
            for member in tar.getmembers():
                target = (wheel_dir / member.name).resolve()
                if not str(target).startswith(str(wheel_dir.resolve()) + os.sep):
                    raise RuntimeError("wheel pack path traversal")
            tar.extractall(wheel_dir)
    wheel_files = sorted(wheel_dir.glob("*.whl"))
    site = cache_root / "site"
    site.mkdir(exist_ok=True)
    pip_log = WORK / "pip_install.log"
    with pip_log.open("w") as stream:
        pip_result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
             "--target", str(site), *map(str, wheel_files)],
            stdout=stream, stderr=subprocess.STDOUT, text=True,
            timeout=min(900, max(30, int(remaining() - 30))), check=False,
        )
    if pip_result.returncode != 0:
        raise RuntimeError(f"offline vLLM wheel installation failed ({pip_result.returncode})")
    lib_dirs = sorted(str(path) for path in (site / "nvidia").glob("*/lib") if path.is_dir())
    STATE["wheelhouse"] = {
        "dataset": META["wheel_dataset"], "manifest_sha256": digest(manifest),
        "pack_count": len(packs), "wheel_count": len(wheel_files),
        "site": str(site), "cache_root": str(cache_root),
        "pip_returncode": pip_result.returncode,
        "cuda_library_dirs": lib_dirs,
    }

    write_json("ASSET_IDENTITY.json", {"model": STATE["model"], "wheelhouse": STATE["wheelhouse"], "runtime": STATE["runtime"]})
    return model_root, site, STATE["runtime"]["binaries"]


def emit_runtime_progress(phase, process, server_log, deadline):
    """Bounded diagnostics only; never read task data, predictions, or labels."""
    progress = {
        "phase": phase, "observed_unix": now(),
        "elapsed_seconds": now() - STARTED,
        "phase_remaining_seconds": max(0.0, deadline - now()),
        "pid": process.pid if process is not None else None,
        "returncode": process.poll() if process is not None else None,
    }
    try:
        with server_log.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            progress["server_log_bytes"] = stream.tell()
            stream.seek(max(0, stream.tell() - 8192))
            progress["server_log_tail"] = stream.read(8192).decode("utf-8", errors="replace")[-4000:]
    except OSError as exc:
        progress["server_log_error"] = type(exc).__name__
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=False,
        )
        progress["gpu_returncode"] = gpu.returncode
        progress["gpu_csv"] = gpu.stdout[:1000]
    except (OSError, subprocess.TimeoutExpired) as exc:
        progress["gpu_observation_error"] = type(exc).__name__
    print("ARC_RUNTIME_PROGRESS " + json.dumps(progress, sort_keys=True), flush=True)
    return progress


def prepare_cuda_linker(env):
    # Kaggle can expose the driver SONAME without the unversioned name needed
    # by FlashInfer's -lcuda link. Use the installed driver, never a fake stub.
    candidates = [Path(p) for p in (
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/local/nvidia/lib64/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    )]
    driver = next((p.resolve() for p in candidates if p.is_file()), None)
    if driver is None:
        raise RuntimeError("Installed libcuda.so.1 not found for FlashInfer linker preflight")
    link_dir = Path("/tmp") / (RUN_ID + "_cuda_link")
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / "libcuda.so"
    link.unlink(missing_ok=True)
    link.symlink_to(driver)
    for key in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env[key] = os.pathsep.join(filter(None, [str(link_dir), env.get(key, "")]))
    source = link_dir / "probe.cpp"
    source.write_text('extern "C" int cuDriverGetVersion(int*);\n'
                      'int main(){ int version=0; return cuDriverGetVersion(&version) || version<=0; }\n')
    executable = link_dir / "probe"
    compiled = subprocess.run(["c++", str(source), "-lcuda", "-o", str(executable)],
                              env=env, capture_output=True, text=True, timeout=20, check=False)
    receipt = {"driver": str(driver), "link": str(link),
               "compile_returncode": compiled.returncode, "compile_stderr": compiled.stderr[-4000:]}
    STATE["cuda_linker"] = receipt
    if compiled.returncode == 0:
        executed = subprocess.run([str(executable)], env=env, capture_output=True,
                                  text=True, timeout=10, check=False)
        receipt["probe_returncode"] = executed.returncode
        receipt["probe_stderr"] = executed.stderr[-1000:]
    write_json("CUDA_LINKER_PROBE.json", receipt)
    if compiled.returncode != 0 or receipt.get("probe_returncode") != 0:
        raise RuntimeError("CUDA driver compile/link/runtime preflight failed")
    return env


def start_server(model_root, site, runtime, phase_deadline):
    global SERVER
    log = (WORK / "vllm_server.log").open("w")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(site) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    lib_dirs = STATE.get("wheelhouse", {}).get("cuda_library_dirs", [])
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + [env.get("LD_LIBRARY_PATH", "")])
    env = prepare_cuda_linker(env)
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_root), "--host", "127.0.0.1", "--port", str(SERVER_PORT),
        "--served-model-name", MODEL_ID, "--quantization", "compressed-tensors",
        "--tensor-parallel-size", "4", "--distributed-executor-backend", "mp",
        "--max-model-len", "262144", "--max-num-seqs", "15",
        "--max-num-batched-tokens", "8192", "--kv-cache-memory-bytes", "8589934592",
        "--disable-custom-all-reduce", "--reasoning-parser", "qwen3",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":2}',
        "--language-model-only", "--enable-prefix-caching", "--no-enable-log-requests",
    ]
    SERVER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                              env=env, start_new_session=True)
    STATE["server"] = {"argv": cmd, "pid": SERVER.pid, "started_unix": now(), "port": SERVER_PORT}
    write_json("SERVER_STARTING.json", STATE["server"])
    ready = False
    last_heartbeat = 0.0
    while now() < phase_deadline and remaining() > ARCHIVE_RESERVE + 30:
        if now() - last_heartbeat >= 30:
            emit_runtime_progress("model_startup", SERVER, WORK / "vllm_server.log", phase_deadline)
            last_heartbeat = now()
        if SERVER.poll() is not None:
            emit_runtime_progress("model_startup_failed", SERVER, WORK / "vllm_server.log", phase_deadline)
            raise RuntimeError(f"vLLM exited during startup ({SERVER.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/health", timeout=3) as response:
                if response.status == 200:
                    ready = True
                    break
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(5)
    if not ready:
        emit_runtime_progress("model_startup_budget", SERVER, WORK / "vllm_server.log", phase_deadline)
        raise TimeoutError("vLLM did not become ready inside the 30-minute canary clock")
    with urllib.request.urlopen(f"http://127.0.0.1:{SERVER_PORT}/v1/models", timeout=10) as response:
        models = json.load(response)
    ids = [item.get("id") for item in models.get("data", [])]
    if ids != [MODEL_ID]:
        raise RuntimeError(f"unexpected served model identity: {ids!r}")
    STATE["server"].update({"ready_unix": now(), "models": models, "gpu_count": 4,
                             "tensor_parallel_size": 4})
    write_json("SERVER_READY.json", STATE["server"])


def model_admission_request():
    """Exercise the exact OpenAI tool schema before admitting ARC work."""
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": "Call arc_ready with ready set to true."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "arc_ready",
                "description": "Record that the text solver endpoint is ready.",
                "parameters": {
                    "type": "object", "properties": {"ready": {"type": "boolean"}},
                    "required": ["ready"], "additionalProperties": False,
                },
            },
        }],
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{SERVER_PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=min(60, max(5, int(remaining() - 5)))) as response:
            body = json.load(response)
    except Exception as exc:
        raise RuntimeError(f"model tool-schema admission failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(body, dict) or body.get("model") != MODEL_ID or not body.get("choices"):
        raise RuntimeError("model tool-schema admission returned malformed response")
    choice = body["choices"][0]
    calls = (choice.get("message") or {}).get("tool_calls") or []
    valid_calls = []
    for call in calls:
        function = call.get("function") or {}
        if function.get("name") == "arc_ready":
            try:
                arguments = json.loads(function.get("arguments", ""))
            except (TypeError, ValueError):
                continue
            if arguments == {"ready": True}:
                valid_calls.append(call)
    if choice.get("finish_reason") != "tool_calls" or not valid_calls:
        raise RuntimeError("model admission did not produce a valid arc_ready tool call")
    STATE["server"]["model_admission"] = {
        "request": payload, "response_model": body.get("model"),
        "finish_reason": body.get("choices", [{}])[0].get("finish_reason"),
        "usage": body.get("usage"), "tool_schema_auto": True,
        "validated_tool_calls": valid_calls,
    }
    write_json("MODEL_ADMISSION.json", STATE["server"]["model_admission"])


def runner_command(panel, baseline, output_dir, ids, concurrency, budget):
    bundle = Path(STATE["bundle"]["path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        sys.executable, "-u", str(bundle / "scripts/run_nvarc_opencode_fallback.py"),
        "--challenges", str(panel), "--nvarc-submission", str(baseline),
        "--output", str(output_dir / "submission.json"),
        "--records-output", str(output_dir / "records.json"),
        "--scratch-root", str(output_dir / "scratch"),
        "--allowed-task-ids", ",".join(ids), "--base-url", f"http://127.0.0.1:{SERVER_PORT}",
        "--model-id", MODEL_ID, "--opencode-bin", STATE["runtime"]["binaries"]["opencode"],
        "--bwrap-bin", STATE["runtime"]["binaries"]["bwrap"],
        "--opencode-sandbox", "--sandbox-network-mode", "proot", "--proot-rlm-bridge",
        "--proot-bin", STATE["runtime"]["binaries"]["proot"],
        "--sandbox-python-bin", sys.executable,
        "--proot-allow-bash",
        "--single-code-only", "--airv-mode", "single", "--prompt-only-test-inputs",
        "--rlm-training-context", "--disable-runtime-recovery", "--disable-direct-candidates",
        "--stop-on-training-pass", "--detailed-training-feedback", "--no-task-timeout",
        # The outer phase watchdog is the only deadline.  Keeping the runner's
        # legacy internal deadline disabled avoids a hidden second cutoff.
        "--deadline-seconds", "0", "--final-buffer-seconds", "0",
        "--context-size", "65536", "--output-limit", "32768", "--opencode-variant", "xhigh",
        "--board-encoding", "digits", "--concurrency", str(concurrency),
    ]


def run_runner(phase_name, panel, baseline, ids, concurrency, budget):
    global RUNNER
    phase_dir = WORK / phase_name
    phase_dir.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(STATE["bundle"]["path"])
    env["ARC_OPENCODE_SAMPLING_SEED"] = "20260909"
    env["PYTHONUNBUFFERED"] = "1"
    lib_dirs = STATE.get("wheelhouse", {}).get("cuda_library_dirs", [])
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + [env.get("LD_LIBRARY_PATH", "")])
    cmd = runner_command(panel, baseline, phase_dir, ids, concurrency, budget)
    log = (phase_dir / "runner.log").open("w")
    started = now()
    RUNNER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                              start_new_session=True)
    phase = {"argv": cmd, "pid": RUNNER.pid, "started_unix": started,
             "budget_seconds": budget, "concurrency": concurrency}
    write_json(f"{phase_name.upper()}_STARTING.json", phase)
    deadline = min(STARTED + MAX_SECONDS - ARCHIVE_RESERVE, started + budget)
    last_heartbeat = 0.0
    while RUNNER.poll() is None and now() < deadline and not STOP_EVENT.is_set():
        if now() - last_heartbeat >= 30:
            emit_runtime_progress(phase_name, RUNNER, WORK / "vllm_server.log", deadline)
            last_heartbeat = now()
        time.sleep(2)
    if RUNNER.poll() is None:
        terminate_process(RUNNER, grace=10)
        phase["timed_out"] = True
    phase["returncode"] = RUNNER.returncode
    phase["finished_unix"] = now()
    records = phase_dir / "records.json"
    submission = phase_dir / "submission.json"
    phase["records_exists"] = records.is_file()
    phase["submission_exists"] = submission.is_file()
    if records.is_file():
        try:
            phase["records_sha256"] = digest(records)
            phase["record_count"] = len(json.loads(records.read_text()).get("records", []))
        except Exception as exc:
            phase["records_read_error"] = f"{type(exc).__name__}: {exc}"
    # The leader can exit while a sandbox child remains in its process group.
    # Re-issue the group cleanup before dropping the handle.
    terminate_process(RUNNER, grace=5)
    phase["process_group_cleanup_checked"] = True
    if phase.get("timed_out") or STATE.get("watchdog_fired"):
        phase["outcome_class"] = "budget_censored"
    elif phase.get("returncode") != 0:
        phase["outcome_class"] = "runner_infrastructure_or_protocol_failure"
    else:
        phase["outcome_class"] = "runner_completed"
    RUNNER = None
    STATE["phases"][phase_name] = phase
    write_json(f"{phase_name.upper()}_PHASE.json", phase)
    return phase, phase_dir


def clean_canary(phase_dir):
    records = phase_dir / "records.json"
    if not records.is_file():
        return False, "records.json missing"
    try:
        rows = json.loads(records.read_text()).get("records", [])
    except Exception as exc:
        return False, f"records unreadable: {type(exc).__name__}: {exc}"
    for task_id in META["training_task_ids"]:
        task_rows = [row for row in rows if str(row.get("task_id")) == task_id]
        if not task_rows:
            return False, f"no record for {task_id}"
        challenges = json.loads((WORK / "training_challenges.json").read_text())
        expected = set(range(len(challenges[task_id]["test"])))
        observed = [row.get("test_index") for row in task_rows]
        if len(observed) != len(expected) or set(observed) != expected:
            return False, f"incomplete or duplicate query records for {task_id}"
        if not all(row.get("source_written") for row in task_rows):
            return False, f"no executable source delivered for {task_id}"
        if any(row.get("error") or not (row.get("audit") or {}).get("protocol_clean", False)
               for row in task_rows):
            return False, f"unclean record for {task_id}"
    return True, "all three training tasks produced protocol-clean records"


def archive_and_finish():
    terminate_process(RUNNER, grace=5)
    terminate_process(SERVER, grace=20)
    STOP_EVENT.set()
    cache_root = STATE.get("wheelhouse", {}).get("cache_root")
    if cache_root:
        shutil.rmtree(cache_root, ignore_errors=True)
        STATE["wheelhouse"]["cache_removed_after_shutdown"] = True
    STATE["server"]["stopped_unix"] = now()
    STATE["elapsed_seconds_before_archive"] = now() - STARTED
    STATE["status"] = STATE.get("status", "finished")
    write_json("RECEIPT_PREARCHIVE.json", STATE)
    archive = WORK / "diagnostic_artifacts.tar.gz"
    if remaining() > 20:
        cmd = ["tar", "-czf", str(archive), "--exclude", "site", "--exclude", "wheels",
               "--exclude", archive.name, "-C", str(WORK), "."]
        try:
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=max(5, min(120, int(remaining() - 10))))
        except (OSError, subprocess.TimeoutExpired):
            STATE["archive_error"] = "archive command failed or exceeded remaining clock"
    if archive.is_file():
        STATE["archive"] = {"path": str(archive), "bytes": archive.stat().st_size,
                             "sha256": digest(archive)}
    STATE["elapsed_seconds"] = now() - STARTED
    STATE["remaining_seconds"] = remaining()
    write_json("FINAL_RECEIPT.json", STATE)


def main():
    try:
        enforce_four_l4()
        bundle = unpack_embedded_bundle()
        prepare_runtime()
        proot_cpu_probe(bundle)
        train_panel, public_panel, baseline = write_panels(bundle)
        model_root, site, runtime = prepare_assets()
        train_phase_start = now()
        train_phase_deadline = min(STARTED + TRAIN_SECONDS, STARTED + MAX_SECONDS - ARCHIVE_RESERVE)
        start_server(model_root, site, runtime, train_phase_deadline)
        model_admission_request()
        train_budget = max(1, int(train_phase_deadline - now()))
        train_phase, train_dir = run_runner("training", train_panel, baseline, META["training_task_ids"], 3, train_budget)
        clean, reason = clean_canary(train_dir)
        STATE["phases"]["training"]["canary_clean"] = clean
        STATE["phases"]["training"]["canary_reason"] = reason
        if train_phase.get("timed_out") or train_phase.get("returncode") != 0 or not clean:
            STATE["status"] = "training_canary_failed_public_suppressed"
            return
        if remaining() <= ARCHIVE_RESERVE + 30:
            STATE["status"] = "training_canary_passed_no_public_budget"
            return
        public_budget = max(1, int(remaining() - ARCHIVE_RESERVE))
        public_phase, public_dir = run_runner("public_random15", public_panel, baseline,
                                              META["public_task_ids"], 15, public_budget)
        STATE["phases"]["public_random15"]["prediction_bank"] = {
            "submission": str(public_dir / "submission.json"),
            "records": str(public_dir / "records.json"),
            "raw_runner_log": str(public_dir / "runner.log"),
        }
        if public_phase.get("outcome_class") == "budget_censored":
            STATE["status"] = "public_phase_budget_censored"
        elif public_phase.get("returncode") == 0:
            STATE["status"] = "public_predictions_banked"
        else:
            STATE["status"] = "public_phase_failed"
    except BaseException as exc:
        STATE["status"] = "budget_censored" if STATE.get("watchdog_fired") else "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        write_json("ERROR.json", STATE)
    finally:
        archive_and_finish()
        print(json.dumps(STATE, indent=2, sort_keys=True))
        print("ARC_KAGGLE_L4_SOLVER3_DIAGNOSTIC_COMPLETE=true")


main()
'''
    return body.replace("__CONSTANTS__", constants)


def notebook(train_raw: bytes, public_raw: bytes, bundle_raw: bytes, metadata: dict) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Private Qwen3.8 NVFP4 OpenCode diagnostic on four L4s\n",
                    "\n",
                    "This diagnostic has a single startup-inclusive 6,000-second clock. It first runs the three-task training runtime canary at concurrency 3. Only a clean, protocol-complete canary permits the hot-server public random15 phase at concurrency 15. The test inputs are embedded without query labels; no score is computed in Kaggle. Logs, raw records, predictions, and the final receipt are archived before cleanup. PRoot compatibility mode uses shell reads and native writes in a minimal root, with offline outer networking; per-port isolation is unavailable.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source_cell(
                    compressed_b64(train_raw),
                    compressed_b64(public_raw),
                    compressed_b64(bundle_raw),
                    metadata,
                ).splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
                "dockerImagePinnings": [],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    train_raw, train = read_label_free_panel(TRAIN_PANEL)
    public_raw, public = read_label_free_panel(PUBLIC_PANEL)
    if set(train) != set(TRAIN_IDS) or list(public) != PUBLIC_IDS:
        raise SystemExit("frozen panel task IDs do not match the diagnostic contract")
    bundle_raw = bundle_archive()
    metadata = {
        "run_id": "opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5",
        "sandbox_protocol": "hardened-proot-offline-loopback-rlm-bridge-v1",
        "model_dataset": MODEL_DATASET,
        "wheel_dataset": WHEEL_DATASET,
        "runtime_dataset": RUNTIME_DATASET,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "wheel_manifest_sha256": WHEEL_MANIFEST_SHA256,
        "training_task_ids": TRAIN_IDS,
        "public_task_ids": PUBLIC_IDS,
        "training_panel_sha256": sha256_bytes(train_raw),
        "public_panel_sha256": sha256_bytes(public_raw),
        "bundle_archive_sha256": sha256_bytes(bundle_raw),
        "training_provenance": "ARC-AGI-2 public training runtime canary; three fixed tasks",
        "public_provenance": "ARC-AGI-2 public evaluation random15; test inputs only; host scoring separate",
        "competition_attachment": "arc-prize-2026-arc-agi-2",
        "competition_files_visible_to_solver": False,
        "embedded_query_labels_deployed": False,
        "embedded_payload_contains_query_labels": False,
        "solver_query_labels_available": False,
        "official_score_available": False,
        "server_protocol": {
            "model_id": "qwen38-l4-tp4-context262144-v2",
            "tensor_parallel_size": 4,
            "server_max_model_len": 262144,
            "max_num_batched_tokens": 8192,
            "kv_cache_memory_bytes": 8589934592,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
            "context_size": 65536,
            "reasoning_variant": "xhigh",
            "output_limit": 32768,
            "training_concurrency": 3,
            "public_concurrency": 15,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook(train_raw, public_raw, bundle_raw, metadata), indent=1) + "\n")
    print(OUT)
    print(json.dumps({"training_bytes": len(train_raw), "public_bytes": len(public_raw),
                      "bundle_bytes": len(bundle_raw), "training_sha256": metadata["training_panel_sha256"],
                      "public_sha256": metadata["public_panel_sha256"],
                      "bundle_sha256": metadata["bundle_archive_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
