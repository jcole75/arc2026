#!/usr/bin/env python3
"""Build a strict four-task OpenCode gate for Qwen3.8 FP8 TP=4 on L4x4."""

from __future__ import annotations

import json
from pathlib import Path
import re

import create_nvarc_opencode_ensemble_notebook as ensemble_builder
import create_opencode_qwen38_standalone_notebook as standalone_builder


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NOTEBOOK = (
    ROOT / "notebooks/arc2026-opencode-qwen38-fp8-tp4-65k-c4-easy4-kaggle.ipynb"
)

HOLDOUT15 = (
    "221dfab4", "2d0172a1", "332f06d7", "446ef5d2", "53fb4810",
    "581f7754", "7666fa5d", "78332cb0", "7b0280bc", "88bcf3b4",
    "8f215267", "9bbf930d", "b6f77b65", "dd6b8c4b", "e12f9a14",
)

# Frozen before the FP8 quality rerun from ten prior terminal Qwen3.8 panels.
# Each task was an exact solve in at least six of eight observed runs; the first
# two were exact in seven of eight.  This is a cheap positive-control panel,
# not an estimate of mean holdout15 quality.
EASY4 = (
    "332f06d7",
    "8f215267",
    "53fb4810",
    "7666fa5d",
)

INTRO = """# ARC-2 strict easy4 — Qwen3.8-27B FP8 TP=4, 65K/c4

Private Kaggle L4x4 quality-and-throughput gate. One official Qwen3.8-27B FP8
vLLM replica spans all four L4s with tensor parallelism 4, a 65K maximum
context, and four concurrent sequences. Each request can therefore use the
32K generation envelope without overflowing on its prompt. MTP and prefix
caching are disabled.

The four tasks are a preregistered positive-control panel selected from ten
prior terminal Qwen3.8 evaluations: each was solved exactly in at least six of
eight observed runs. This gate checks that FP8 retains known-easy behavior
without spending fifteen task-hours. It is not a holdout15 score estimate. Each
OpenCode workspace sees training pairs and the visible test inputs, but the
strict verifier executes only training examples. The host applies frozen code
to test inputs after the agent exits. Bubblewrap, Landlock, or the verified
hardened PRoot bundle prevents the agent from reading the holdout labels or
host files. Scoring is intentionally performed only after the kernel is pulled
back to the trusted local host.
"""


def _replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"expected one settings fragment, found {source.count(old)}: {old}")
    return source.replace(old, new, 1)


def _settings_source() -> str:
    source = standalone_builder.SETTINGS
    keys = ",\n    ".join(f'"{task_id}"' for task_id in EASY4)
    source, replacements = re.subn(
        r'EVAL_ONLY_KEYS = \[.*?\]\n\nCOMPETITION_DIR',
        f"EVAL_ONLY_KEYS = [\n    {keys},\n]\n\nCOMPETITION_DIR",
        source,
        count=1,
        flags=re.DOTALL,
    )
    if replacements != 1:
        raise RuntimeError("could not replace the visible task panel")
    substitutions = (
        ("TOTAL_RUN_SECONDS = 12 * 3600", "TOTAL_RUN_SECONDS = 72 * 60"),
        (
            'EVALUATION_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_challenges.json"',
            'EVALUATION_CHALLENGES_PATH = str(next(Path("/kaggle/input").rglob('
            '"arc-agi-2_evaluation_holdout30_challenges.json")))',
        ),
        ('ENSEMBLE_OPENCODE_MODEL_ID = "qwen3.8-27b-ud-q4-k-xl"',
         'ENSEMBLE_OPENCODE_MODEL_ID = "qwen38-27b-fp8"'),
        ("ENSEMBLE_OPENCODE_SERVER_COUNT = 4", "ENSEMBLE_OPENCODE_SERVER_COUNT = 1"),
        ("ENSEMBLE_OPENCODE_CONCURRENCY = 16", "ENSEMBLE_OPENCODE_CONCURRENCY = 4"),
        ('ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"',
         'ENSEMBLE_OPENCODE_JOB_ORDER = "challenge"'),
        ('ENSEMBLE_OPENCODE_AIRV_MODE = "progressive2"',
         'ENSEMBLE_OPENCODE_AIRV_MODE = "single"'),
        ("ENSEMBLE_OPENCODE_CONTEXT_SIZE = 16384", "ENSEMBLE_OPENCODE_CONTEXT_SIZE = 32768"),
        ("ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536", "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536"),
        ("ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 12288", "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768"),
        ("ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 3600", "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 3600"),
        ("ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1", "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 3600"),
        ("ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT = 5 * 60", "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT = 1"),
        ("ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1", "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 30720"),
        ("ENSEMBLE_OPENCODE_SERVER_PARALLEL = 4", "ENSEMBLE_OPENCODE_SERVER_PARALLEL = 4"),
        (
            "ENSEMBLE_OPENCODE_PROGRESSIVE_MULTIPLEX_ENDPOINTS = True",
            "ENSEMBLE_OPENCODE_PROGRESSIVE_MULTIPLEX_ENDPOINTS = False",
        ),
    )
    for old, new in substitutions:
        source = _replace_once(source, old, new)
    return source


def _server_cell() -> dict:
    """Reuse the audited OpenCode runtime verifier, then launch pinned vLLM."""
    llama_source = ensemble_builder._text(ensemble_builder._server_cell()["source"])
    anchor = "runtime_manifest_path, runtime_manifest, verified_runtime_assets = load_verified_runtime_bundle()"
    if llama_source.count(anchor) != 1:
        raise RuntimeError("could not locate the verified-runtime bootstrap anchor")
    prefix = llama_source.split(anchor, 1)[0]
    custom = r'''
runtime_manifest_path, runtime_manifest, verified_runtime_assets = load_verified_runtime_bundle()

# Copy only the sandbox/agent assets and their adjacent libraries.  The model
# server comes from the separately pinned vLLM wheelhouse.
runtime_dir = working / "qwen38-runtime"
runtime_dir.mkdir(parents=True, exist_ok=True)
for name, expected in verified_runtime_assets.items():
    if not name.startswith("lib"):
        continue
    source = Path(expected["path"])
    destination = runtime_dir / name
    shutil.copy2(source, destination)
    if destination.stat().st_size != expected["bytes"] or sha256(destination) != expected["sha256"]:
        raise RuntimeError(f"runtime library changed while copying: {name}")


def copy_verified_runtime_asset(name, destination):
    source = Path(verified_runtime_assets[name]["path"])
    shutil.copy2(source, destination)
    expected = verified_runtime_assets[name]
    if destination.stat().st_size != expected["bytes"] or sha256(destination) != expected["sha256"]:
        raise RuntimeError(f"runtime asset changed while copying: {name}")


opencode_bin = runtime_dir / "opencode"
bwrap_bin = runtime_dir / "bwrap"
proot_bin = runtime_dir / "proot"
for name, destination in (
    ("opencode", opencode_bin),
    ("bwrap", bwrap_bin),
    ("proot", proot_bin),
):
    copy_verified_runtime_asset(name, destination)
    destination.chmod(destination.stat().st_mode | 0o111)

# Locate and verify the exact offline vLLM 0.26/CUDA 13 wheelhouse.
vllm_candidates = []
for manifest_path in sorted(input_root.rglob("runtime-manifest.json")):
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        continue
    if manifest.get("dataset_id") == "jcole75/qwen38-vllm026-cu13-runtime-py312":
        vllm_candidates.append((manifest_path.resolve(), manifest))
if len(vllm_candidates) != 1:
    raise RuntimeError(f"expected one pinned vLLM runtime, found {len(vllm_candidates)}")
vllm_manifest_path, vllm_manifest = vllm_candidates[0]
vllm_input = vllm_manifest_path.parent
if (
    vllm_manifest.get("format_version") != 1
    or vllm_manifest.get("wheel_count") != len(vllm_manifest.get("files") or [])
):
    raise RuntimeError("invalid pinned vLLM runtime manifest")
for entry in vllm_manifest["files"]:
    wheel = vllm_input / str(entry.get("path"))
    if (
        wheel.parent != vllm_input
        or not wheel.is_file()
        or wheel.stat().st_size != int(entry.get("bytes") or -1)
        or sha256(wheel) != entry.get("sha256")
    ):
        raise RuntimeError(f"vLLM wheel failed manifest verification: {wheel}")

vllm_target = Path("/tmp/vllm-runtime")
install_started = time.time()
install = subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "--no-index", "--find-links",
        str(vllm_input), "--requirement", str(vllm_input / "requirements-lock.txt"),
        "--target", str(vllm_target),
    ],
    capture_output=True,
    text=True,
    timeout=1800,
    check=False,
)
if install.returncode != 0:
    raise RuntimeError("offline vLLM install failed:\n" + (install.stdout + install.stderr)[-12000:])
print("Pinned vLLM runtime installed in", round(time.time() - install_started, 3), "seconds")

# FlashInfer's sampling JIT links with -lcuda while Kaggle exposes only the
# versioned driver library.  Supply a temporary, verified-name bridge.
cuda_candidates = (
    Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
    Path("/usr/lib64/libcuda.so.1"),
    Path("/usr/local/nvidia/lib64/libcuda.so.1"),
    Path("/usr/local/cuda/compat/libcuda.so.1"),
)
cuda_source = next((path for path in cuda_candidates if path.is_file()), None)
if cuda_source is None:
    cuda_source = next((path for path in sorted(Path("/usr").glob("**/libcuda.so.1")) if path.is_file()), None)
if cuda_source is None:
    raise RuntimeError("Kaggle libcuda.so.1 was not found")
cuda_link_dir = Path("/tmp/cuda-link")
cuda_link_dir.mkdir(parents=True, exist_ok=True)
cuda_link = cuda_link_dir / "libcuda.so"
cuda_link.unlink(missing_ok=True)
cuda_link.symlink_to(cuda_source)

# Select the one official Qwen3.8 FP8 model and reject accidental alternates.
model_candidates = []
for config_path in sorted(input_root.rglob("config.json")):
    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError):
        continue
    if "Qwen3_5ForConditionalGeneration" in (config.get("architectures") or []):
        model_candidates.append(config_path.parent.resolve())
if len(model_candidates) != 1:
    raise RuntimeError(f"expected one official Qwen3.8 FP8 model, found {model_candidates}")
model_root = model_candidates[0]

gpu_rows = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()
if len(gpu_rows) != 4 or not all("L4" in row for row in gpu_rows):
    raise RuntimeError(f"expected Kaggle L4x4, got {gpu_rows}")

model_id = str(getattr(CFG, "ENSEMBLE_OPENCODE_MODEL_ID", "qwen38-27b-fp8"))
port = 8085
server_log = working / "vllm-fp8-tp4-65k-c4.log"
server_command = [
    sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(model_root),
    "--host", "127.0.0.1", "--port", str(port),
    "--served-model-name", model_id,
    "--tensor-parallel-size", "4",
    "--max-model-len", "65536",
    "--max-num-seqs", "4",
    "--max-num-batched-tokens", "16384",
    "--gpu-memory-utilization", "0.90",
    "--kv-cache-dtype", "auto",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen3_coder",
    "--reasoning-parser", "qwen3",
    "--language-model-only",
]
server_env = os.environ.copy()
server_env.update({
    "PYTHONPATH": str(vllm_target),
    "CUDA_VISIBLE_DEVICES": "0,1,2,3",
    "HF_HOME": str(working / "hf-cache"),
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
    "LIBRARY_PATH": ":".join(filter(None, (str(cuda_link_dir), server_env.get("LIBRARY_PATH", "")))),
    "LD_LIBRARY_PATH": ":".join(filter(None, (str(cuda_link_dir), server_env.get("LD_LIBRARY_PATH", "")))),
})
with server_log.open("w") as log_handle:
    process = subprocess.Popen(
        server_command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=server_env,
        start_new_session=True,
    )

endpoint = f"http://127.0.0.1:{port}"
ready = False
deadline = time.time() + int(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT", 1800))
last_report = 0.0
while time.time() < deadline:
    if process.poll() is not None:
        break
    try:
        with request.urlopen(endpoint + "/v1/models", timeout=5) as response:
            payload = json.loads(response.read())
        served = (payload.get("data") or [{}])[0]
        if response.status == 200 and int(served.get("max_model_len") or 0) == 65536:
            ready = True
            break
    except Exception:
        pass
    if time.time() - last_report >= 30:
        print("Waiting for FP8 TP4 server; rc=", process.poll(), flush=True)
        last_report = time.time()
    time.sleep(5)
if not ready:
    tail = server_log.read_text(errors="replace")[-16000:] if server_log.is_file() else "<missing>"
    raise RuntimeError(f"FP8 TP4 server failed startup rc={process.poll()}:\n{tail}")

# Exercise the exact Qwen3.8 chat-template controls before launching fifteen
# expensive agents.  /v1/models alone cannot detect an unsupported effort name.
smoke_payload = {
    "model": model_id,
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 1,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "seed": 0,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": True},
    "thinking_token_budget": 1,
    "reasoning_budget": 1,
    "reasoning_budget_tokens": 1,
    "reasoning_effort": "xhigh",
}
smoke_request = request.Request(
    endpoint + "/v1/chat/completions",
    data=json.dumps(smoke_payload).encode("utf-8"),
    headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
    method="POST",
)
try:
    with request.urlopen(smoke_request, timeout=120) as response:
        smoke_response = json.loads(response.read())
    if response.status != 200 or not (smoke_response.get("choices") or []):
        raise RuntimeError(f"unexpected template smoke response: {smoke_response}")
except Exception as exc:
    tail = server_log.read_text(errors="replace")[-16000:] if server_log.is_file() else "<missing>"
    raise RuntimeError(f"FP8 TP4 xhigh template smoke failed: {exc}\n{tail}") from exc
print("Verified FP8 TP4 xhigh request template")

sandbox_python_bin = Path(sys.executable).resolve()
system_usr = Path("/usr").resolve()
try:
    sandbox_python_bin.relative_to(system_usr)
    sandbox_python_prefix = None
except ValueError:
    sandbox_python_prefix = Path(sys.prefix).resolve()
    if not sandbox_python_prefix.is_dir() or sandbox_python_prefix in {
        Path("/"), Path("/opt"), Path("/usr"), Path("/kaggle")
    }:
        raise RuntimeError(f"refusing broad or missing PRoot Python prefix: {sandbox_python_prefix}")
    sandbox_python_bin.relative_to(sandbox_python_prefix)

state = {
    "model_id": model_id,
    "gguf": None,
    "opencode_bin": str(opencode_bin),
    "bwrap_bin": str(bwrap_bin),
    "proot_bin": str(proot_bin),
    "proot_lib_dir": str(runtime_dir),
    "sandbox_python_bin": str(sandbox_python_bin),
    "sandbox_python_prefix": str(sandbox_python_prefix) if sandbox_python_prefix is not None else None,
    "runtime_bundle": {
        "manifest": str(runtime_manifest_path),
        "manifest_sha256": sha256(runtime_manifest_path),
        "assets": verified_runtime_assets,
        "proot_hardening": runtime_manifest["proot_build"],
        "vllm_manifest": str(vllm_manifest_path),
        "vllm_manifest_sha256": sha256(vllm_manifest_path),
        "model_root": str(model_root),
        "server_command": server_command,
        "cuda_link_source": str(cuda_source),
    },
    "proot_allow_bash_requested": bool(getattr(CFG, "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH", False)),
    "llama_server": None,
    "endpoints": [endpoint],
    "processes": [{"gpu": "0,1,2,3", "pid": process.pid, "port": port, "log": str(server_log)}],
}
(working / "opencode_server_state.json").write_text(json.dumps(state, indent=2) + "\n")
print("Ready strict FP8 TP4 OpenCode server:", endpoint)
'''
    return ensemble_builder._code(prefix + custom)


def _runtime_cell() -> dict:
    sections = (
        ("Pinned FP8 TP4 server startup", _server_cell()),
        ("Strict OpenCode sandbox and easy4", ensemble_builder._fallback_cell()),
        ("Server cleanup and submission validation", ensemble_builder._final_cell()),
    )
    source = []
    for title, cell in sections:
        source.append(f"# --- {title} ---\n")
        source.append(ensemble_builder._text(cell["source"]).rstrip() + "\n")
    source.append(standalone_builder._label_free_coverage_source().strip() + "\n")
    source.append(
        r'''
# Retain the solver, seeded task projection, frozen records, and all .sandbox
# protocol traces, but omit disposable OpenCode caches and databases from the
# Kaggle output bundle.  These made the invalid v1 gate take tens of minutes to
# pull without adding scoring or audit evidence.
for scratch_dir in sorted((working / "opencode-workspaces").glob("scratch_*")):
    for disposable_name in (".cache", ".home", ".local", ".tmp"):
        shutil.rmtree(scratch_dir / disposable_name, ignore_errors=True)
shutil.rmtree(runtime_dir, ignore_errors=True)
print("Pruned disposable OpenCode caches; retained solver and protocol evidence")
'''.strip()
        + "\n"
    )
    return ensemble_builder._code("\n".join(source))


def build_notebook() -> dict:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ensemble_builder._lines(INTRO)},
        ensemble_builder._code(_settings_source()),
        ensemble_builder._embedded_files_cell(),
        standalone_builder._bootstrap_cell(),
        _runtime_cell(),
    ]
    ensemble_builder._with_cell_ids(cells)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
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
    for path in ensemble_builder.EMBEDDED_FILES.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    OUTPUT_NOTEBOOK.write_text(json.dumps(build_notebook(), indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT_NOTEBOOK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
