#!/usr/bin/env python3
"""Build the exact private Kaggle L4 LLaDA deployment/timing smoke notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLAN = (
    ROOT
    / "docs/experiments/architects_llada_nvarc_v2_step16_ttt_positive2_actual_l4_plan_20260831.json"
)
OUTPUT = ROOT / "notebooks/architects-llada-nvarc-v2-step16-positive2-actual-l4.ipynb"
DATASET_REF = "jcole75/architects-llada-recursive-nvarc-v2-step16"
DATASET_DIR = "/kaggle/input/architects-llada-recursive-nvarc-v2-step16"
EXPECTED_PACKAGE_MODEL_SHA = "1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0"
EXPECTED_ADAPTER_SHA = "545cbbb9876093e09d13e2a6925c83275beec241f52d753206934f33fefba475"
EXPECTED_PACKAGE_MANIFEST_SHA = "397eae9761fd37eda7ca9fcfaa11ce4c2ab033a24c63884e46690387b4bb496b"
EXPECTED_PACKAGE_SUMS_SHA = "529874f6499c4cb23e863b2e52a8aa5651a31b4d281229889e38dba073e5851b"
EXPECTED_RUNTIME_OVERLAY_SHA = "6481e42c3a97301630b8066fff8cde7f76ec15479e54ac3aa18cd4b6d8399314"
EXPECTED_RUNTIME_RECEIPT_SHA = "f0caa4bc7e7c95f39f7ca5ef24163db3d0233a89f63e3271b10a8efa2b2c6052"
EXPECTED_ADAPTER_MANIFEST_SHA = "532eed6991669395e2758c29b9937cad0cdb3a50c037282b712450fb1ad8c934"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lines(value: str) -> list[str]:
    return value.splitlines(keepends=True)


def source_cell() -> str:
    plan = PLAN.read_text(encoding="utf-8")
    return f'''import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

PACKAGE = Path({DATASET_DIR!r})
WORK = Path("/kaggle/working/llada_actual_l4_smoke")
MODEL = WORK / "model"
ADAPTER = WORK / "adapter"
SOURCE = WORK / "source"
RUNTIME = WORK / "runtime"
OUTPUT = WORK / "output"
PLAN = WORK / "plan.json"
CHALLENGES = Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json")
EXPECTED_DATASET_REF = {DATASET_REF!r}
EXPECTED_MODEL_SHA = {EXPECTED_PACKAGE_MODEL_SHA!r}
EXPECTED_ADAPTER_SHA = {EXPECTED_ADAPTER_SHA!r}
EXPECTED_PACKAGE_MANIFEST_SHA = {EXPECTED_PACKAGE_MANIFEST_SHA!r}
EXPECTED_PACKAGE_SUMS_SHA = {EXPECTED_PACKAGE_SUMS_SHA!r}
EXPECTED_RUNTIME_OVERLAY_SHA = {EXPECTED_RUNTIME_OVERLAY_SHA!r}
EXPECTED_RUNTIME_RECEIPT_SHA = {EXPECTED_RUNTIME_RECEIPT_SHA!r}
EXPECTED_ADAPTER_MANIFEST_SHA = {EXPECTED_ADAPTER_MANIFEST_SHA!r}
EXPECTED_RUNNER_SHA = "796911abe2a7b18b66b4c642e8b27ac1c5ffe4eaf6918f3f736fc50a53b8afa5"
PLAN_VALUE = json.loads({plan!r})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\\n")
    temporary.replace(path)


def safe_extract(archive_path, destination):
    destination = destination.resolve()
    with tarfile.open(archive_path, "r") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if not str(target).startswith(str(destination) + os.sep):
                raise RuntimeError("unsafe runtime tar member: " + member.name)
        # The archive is our own SHA-bound, normalized regular-file package.
        # Avoid Python-minor-specific extract filters in the pinned Kaggle image.
        archive.extractall(destination)


if WORK.exists():
    raise RuntimeError("refusing nonempty smoke work directory")
WORK.mkdir(parents=True)
started = time.time()

manifest = json.loads((PACKAGE / "PACKAGE_MANIFEST.json").read_text())
if sha256(PACKAGE / "PACKAGE_MANIFEST.json") != EXPECTED_PACKAGE_MANIFEST_SHA:
    raise RuntimeError("package manifest identity mismatch")
if sha256(PACKAGE / "SHA256SUMS") != EXPECTED_PACKAGE_SUMS_SHA:
    raise RuntimeError("package SHA256SUMS identity mismatch")
if manifest.get("dataset_ref") != EXPECTED_DATASET_REF:
    raise RuntimeError("package dataset identity mismatch")
if manifest.get("contains_query_labels") is not False:
    raise RuntimeError("package label-safety marker mismatch")
if (manifest.get("runtime") or {{}}).get("source_receipt_sha256") != EXPECTED_RUNTIME_RECEIPT_SHA:
    raise RuntimeError("package runtime receipt drift")
if (manifest.get("adapter") or {{}}).get("source_manifest_sha256") != EXPECTED_ADAPTER_MANIFEST_SHA:
    raise RuntimeError("package adapter manifest drift")
sum_rows = {{}}
for row in (PACKAGE / "SHA256SUMS").read_text().splitlines():
    digest, name = row.split("  ", 1)
    if name in sum_rows:
        raise RuntimeError("duplicate SHA256SUMS row: " + name)
    sum_rows[name] = digest
for name, expected in sum_rows.items():
    actual = sha256(PACKAGE / name)
    if actual != expected:
        raise RuntimeError(f"package SHA mismatch for {{name}}: {{actual}}")
if sha256(PACKAGE / "model.safetensors") != EXPECTED_MODEL_SHA:
    raise RuntimeError("model identity mismatch")
if sha256(PACKAGE / "adapter__adapter_model.safetensors") != EXPECTED_ADAPTER_SHA:
    raise RuntimeError("adapter identity mismatch")
if sha256(PACKAGE / "runtime_overlay.tar") != EXPECTED_RUNTIME_OVERLAY_SHA:
    raise RuntimeError("runtime overlay identity mismatch")
if sha256(PACKAGE / "source__run_architects_llada_ttt_curve.py") != EXPECTED_RUNNER_SHA:
    raise RuntimeError("runner identity mismatch")

gpu_inventory = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
    check=True,
    text=True,
    capture_output=True,
).stdout.strip().splitlines()
if len(gpu_inventory) != 4 or any("L4" not in row for row in gpu_inventory):
    raise RuntimeError("actual-L4 gate requires exact Kaggle four-L4 machine shape")
if not CHALLENGES.is_file():
    raise RuntimeError("competition evaluation challenges missing")
challenge_data = json.loads(CHALLENGES.read_text())
for task_id in PLAN_VALUE["panel"]["task_ids"]:
    task = challenge_data.get(task_id)
    if task is None:
        raise RuntimeError("gate task absent from competition challenges: " + task_id)
    for index, row in enumerate(task.get("test") or []):
        if set(row) != {{"input"}}:
            raise RuntimeError(f"test label exposed to notebook: {{task_id}}/{{index}}")

safe_extract(PACKAGE / "runtime_overlay.tar", RUNTIME)
(SOURCE / "src/modules").mkdir(parents=True)
(SOURCE / "src/__init__.py").write_text("")
(SOURCE / "src/modules/__init__.py").write_text("")
shutil.copy2(PACKAGE / "source__run_architects_llada_ttt_curve.py", SOURCE / "run.py")
shutil.copy2(PACKAGE / "source__architects_llada_runner.py", SOURCE / "src/modules/architects_llada_runner.py")
shutil.copy2(PACKAGE / "source__grid_utils.py", SOURCE / "src/modules/grid_utils.py")
MODEL.mkdir()
ADAPTER.mkdir()
for name in (
    "README.md", "chat_template.jinja", "config.json", "configuration_llada.py",
    "configuration_recursive.py", "model.safetensors", "modeling_llada.py",
    "modeling_recursive.py", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json",
):
    os.symlink(PACKAGE / name, MODEL / name)
for name in ("README.md", "SHA256SUMS", "adapter_config.json", "adapter_model.safetensors", "checkpoint_receipt.json"):
    os.symlink(PACKAGE / ("adapter__" + name), ADAPTER / name)
atomic_json(PLAN, PLAN_VALUE)

env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = "0"
env["PYTHONPATH"] = str(RUNTIME / "overlay") + os.pathsep + str(SOURCE)
command = [
    sys.executable, "-u", str(SOURCE / "run.py"),
    "--plan", str(PLAN),
    "--challenges", str(CHALLENGES),
    "--model", str(MODEL),
    "--initial-adapter", str(ADAPTER),
    "--output-dir", str(OUTPUT),
]
with (WORK / "run.stdout.log").open("w") as stdout, (WORK / "run.stderr.log").open("w") as stderr:
    result = subprocess.run(command, env=env, stdout=stdout, stderr=stderr, timeout=2400, check=False)
if result.returncode != 0:
    raise RuntimeError(f"LLaDA runner failed rc={{result.returncode}}")
if not (OUTPUT / "COMPLETE").is_file():
    raise RuntimeError("LLaDA runner returned without COMPLETE")
run = json.loads((OUTPUT / "run.json").read_text())
if run.get("task_ids") != PLAN_VALUE["panel"]["task_ids"] or run.get("query_count") != 2:
    raise RuntimeError("terminal run coverage drift")

runtime_probe = subprocess.run(
    [
        sys.executable,
        "-c",
        "import json,torch,transformers,peft; "
        "print(json.dumps({{'torch':torch.__version__,'cuda':torch.version.cuda,"
        "'transformers':transformers.__version__,'peft':peft.__version__}}))",
    ],
    env=env,
    check=True,
    text=True,
    capture_output=True,
)
receipt = {{
    "protocol": "architects-llada-positive2-actual-l4-notebook-receipt-v1",
    "dataset_ref": EXPECTED_DATASET_REF,
    "package_manifest_sha256": sha256(PACKAGE / "PACKAGE_MANIFEST.json"),
    "package_sha256sums_sha256": sha256(PACKAGE / "SHA256SUMS"),
    "plan_sha256": sha256(PLAN),
    "gpu_inventory": gpu_inventory,
    "used_gpu_indices": [0],
    "runtime": json.loads(runtime_probe.stdout),
    "runner_returncode": result.returncode,
    "run_wall_seconds": run["wall_seconds"],
    "notebook_wall_seconds": time.time() - started,
    "cuda_peak_allocated_bytes": run["cuda_peak_allocated_bytes"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "task_ids": run["task_ids"],
    "query_count": run["query_count"],
    "checkpoints": run["checkpoints"],
    "query_labels_used_for_training": run["query_labels_used_for_training"],
    "submission_authorized": False,
}}
atomic_json(WORK / "KAGGLE_RUN_RECEIPT.json", receipt)
print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
'''


def build_notebook() -> dict:
    plan_sha = sha256(PLAN)
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": lines(
                "# LLaDA + rebuilt NVARC-v2 step16: actual-L4 deployment gate\n\n"
                "Private, offline, smoke-only. This runs one L4 on two selected positive "
                "regression tasks to measure exact runtime, memory, and fixed-policy quality. "
                "It does not submit and is not an unbiased ARC score estimate.\n"
            ),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines(source_cell()),
        },
    ]
    for index, cell in enumerate(cells):
        cell["id"] = hashlib.sha256(f"llada-l4-smoke-{index}".encode()).hexdigest()[:8]
    return {
        "cells": cells,
        "metadata": {
            "architects_llada_actual_l4_smoke": {
                "dataset_ref": DATASET_REF,
                "plan_sha256": plan_sha,
                "submission_authorized": False,
            },
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    notebook = build_notebook()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(OUTPUT)
    print("plan_sha256", sha256(PLAN))
    print("notebook_sha256", sha256(OUTPUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
