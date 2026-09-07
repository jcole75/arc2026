#!/usr/bin/env python3
"""Build a quota-safe NVARC primary plus label-safe LLaDA Kaggle notebook."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE_NOTEBOOK = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
DEFAULT_OUTPUT = ROOT / "notebooks/arc2026-nvarc93k-llada-missing-only-kaggle.ipynb"
PLAN_SOURCE = (
    ROOT / "docs/experiments/architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_plan_20260901.json"
)
QWEN_HELPER = ROOT / "src/modules/qwen_drm_ensemble.py"
ELIGIBILITY_BUILDER = ROOT / "scripts/build_llada_eligible_slots_from_nvarc.py"
COORDINATOR = ROOT / "scripts/run_architects_llada_kaggle_parallel.py"
DATASET_REF = "jcole75/architects-llada-recursive-nvarc-v2-seed20260901-step8-earlystop"
PACKAGE_DIR = "/kaggle/input/architects-llada-recursive-nvarc-v2-seed20260901-step8-earlystop"
PACKAGE_MANIFEST_SHA = "6320915c9770b8ecf986eec8671a30531934e64519a1ad71623753a21bd8ee6c"
PACKAGE_SUMS_SHA = "125b772248efb6c023b11b9dea4dabbdabdd6ffc87ca26cbeb4c417275641c62"
MODEL_SHA = "1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0"
ADAPTER_SHA = "aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a"
RUNTIME_SHA = "6481e42c3a97301630b8066fff8cde7f76ec15479e54ac3aa18cd4b6d8399314"
PACKAGED_RUNNER_SHA = "95b1993592181470bd769423d1f1df197da886f1067b4faa946e347e37c287cd"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text(source: Any) -> str:
    return "".join(source) if isinstance(source, list) else str(source)


def lines(source: str) -> list[str]:
    return source.splitlines(keepends=True) if source.endswith("\n") else source.splitlines(True)


def clean_cell(cell: dict[str, Any]) -> dict[str, Any]:
    output = {
        "cell_type": cell["cell_type"],
        "metadata": {},
        "source": lines(text(cell.get("source", ""))),
    }
    if cell["cell_type"] == "code":
        output.update({"execution_count": None, "outputs": []})
    return output


def writefile_cell(name: str, source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines(f"%%writefile {name}\n{source}"),
    }


def patch_settings(source: str, reserve_seconds: int) -> str:
    old = "TOTAL_RUN_SECONDS = 12 * 3600\nTIMEOUT_SAFETY_SECONDS = 10 * 60\n"
    new = f"""ENSEMBLE_TOTAL_SECONDS = 12 * 3600
ENSEMBLE_LLADA_RESERVE_SECONDS = {reserve_seconds}
ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60
TOTAL_RUN_SECONDS = ENSEMBLE_TOTAL_SECONDS - ENSEMBLE_LLADA_RESERVE_SECONDS
TIMEOUT_SAFETY_SECONDS = 10 * 60
ENSEMBLE_CLOCK_PATH = "/kaggle/working/nvarc_llada_clock.json"
"""
    if source.count(old) != 1:
        raise ValueError("NVARC time settings drift")
    source = source.replace(old, new, 1)
    apply_old = """def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))
"""
    apply_new = """def persist_ensemble_clock() -> dict:
    path = Path(ENSEMBLE_CLOCK_PATH)
    if path.is_file():
        value = json.loads(path.read_text())
        if isinstance(value, dict) and value.get("hard_stop"):
            return value
    now = time.time()
    value = {
        "start": now,
        "hard_stop": now + ENSEMBLE_TOTAL_SECONDS,
        "total_seconds": ENSEMBLE_TOTAL_SECONDS,
        "llada_reserve_seconds": ENSEMBLE_LLADA_RESERVE_SECONDS,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value) + "\\n")
    temporary.replace(path)
    return value


def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))
    persist_ensemble_clock()
"""
    if apply_old not in source:
        raise ValueError("NVARC runtime settings drift")
    source = source.replace(apply_old, apply_new, 1)
    source = source.replace("import os\n", "import json\nimport os\n", 1)
    source = source.replace("import time\n", "from pathlib import Path\nimport time\n", 1)
    return source


def patch_make_submission(source: str) -> str:
    old = """        with open(CFG.SUBMISSION_PATH, "w") as f:
            json.dump(submission, f)
        print(f"*** Wrote fallback {CFG.SUBMISSION_PATH}.")
"""
    new = """        tmp_path = f"{CFG.SUBMISSION_PATH}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(submission, f)
        os.replace(tmp_path, CFG.SUBMISSION_PATH)
        print(f"*** Wrote fallback {CFG.SUBMISSION_PATH}.")
"""
    if source.count(old) != 1:
        raise ValueError("NVARC fallback submission writer drift")
    return source.replace(old, new, 1)


def production_plan(
    checkpoint: int, inference_batch_size: int, merge_policy: str = "hard-missing"
) -> dict[str, Any]:
    plan = copy.deepcopy(json.loads(PLAN_SOURCE.read_text(encoding="utf-8")))
    suffix = {
        "hard-missing": "missing_only",
        "fixed-second": "fixed_second_llada1",
        "fixed-second-llada2": "fixed_second_llada2",
        "occurrence-second-llada2": "occurrence_second_llada2",
    }[merge_policy]
    plan["run_id"] = f"architects_llada_nvarc_v2_seed20260901_step8_kaggle_{suffix}"
    plan["protocol"] = (
        f"architects-llada-nvarc-v2-seed20260901-step8-kaggle-{merge_policy}-v1"
    )
    plan["question"] = (
        "Can the independently trained seed-20260901 step-8 LLaDA adapter add "
        "deployable NVARC coverage within the frozen Kaggle deadline?"
    )
    # Keep the independently selected 20260831 inference seed.  The matched
    # confirm8 gate gained one exact task with LLaDA candidate 2 under this
    # seed; the later per-task-TTT seed20260901 arm erased that gain.
    plan["ttt"]["seed"] = 20260831
    plan["initial_adapter"] = {
        "source_run": "architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901",
        "source_step": 8,
        "adapter_model_sha256": "aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a",
        "adapter_config_sha256": "459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589",
        "checkpoint_receipt_sha256": "ba366ae016d1b5a31aa8600ead38c96661af5d0289bce5be83dbddce5302ae99",
        "source_manifest_sha256": "7840aebbd8e67ce472b180993655ba8a84951e48fb57e57cceb4646ef3ec00d1",
    }
    plan["interpretation"] = {
        "unbiased_holdout_estimate": False,
        "selection_rule": (
            "label-free hard NVARC holes ordered by visible challenge geometry"
            if merge_policy == "hard-missing"
            else (
                "NVARC attempt-2 occurrence count at most two; attempt 1 preserved"
                if merge_policy == "occurrence-second-llada2"
                else "all tasks ordered by visible challenge geometry"
            )
        ),
        "configuration_selected_on_same_panel": False,
        "inference_seed_selected_on_confirm8": True,
        "inference_seed": 20260831,
        "selection_used_historical_primary_labels": False,
        "live_training_uses_query_labels": False,
        "live_generation_uses_query_labels": False,
        "fixed_deployment_policy": (
            "preserve every valid NVARC slot; fill only frozen hard holes"
            if merge_policy == "hard-missing"
            else (
                "preserve NVARC attempt 1; use LLaDA attempt 2 only when "
                "NVARC attempt-2 occurrence count is at most two"
                if merge_policy == "occurrence-second-llada2"
                else (
                    "preserve NVARC attempt 1; use LLaDA attempt 2 as attempt 2"
                    if merge_policy == "fixed-second-llada2"
                    else "preserve NVARC attempt 1; use LLaDA attempt 1 as attempt 2"
                )
            )
        ),
    }
    plan["panel"] = {
        "task_ids": [],
        "task_count": 0,
        "query_count": 0,
        "selection": (
            "populated at runtime from the label-free NVARC slot report"
            if merge_policy in {"hard-missing", "occurrence-second-llada2"}
            else "all challenge tasks, visible-cell balanced SJF"
        ),
    }
    checkpoints = [value for value in (0, 16, 24, 32, 48, 64) if value <= checkpoint]
    if not checkpoints:
        checkpoints = [0]
    if checkpoints[-1] != checkpoint:
        checkpoints.append(checkpoint)
    plan["ttt"]["steps"] = checkpoint
    plan["ttt"]["evaluation_checkpoints"] = checkpoints
    plan["ttt"]["early_stop_on_zero_shot_agreement"] = True
    plan["inference"]["batch_size"] = inference_batch_size
    plan["runtime"] = {
        "machine_shape": "NvidiaL4x4",
        "worker_topology": "one independent model and task shard per L4",
        "offline": True,
        "deadline_checkpointing": True,
    }
    plan["promotion"] = {
        "role": "competition rerun only after offline full30 and memory gates",
        "primary_metric": "additive official task-macro solves within the 12-hour notebook",
        "requires_zero_primary_overwrites": True,
        "agreement_early_stop_role": "compute shortcut only; not a correctness gate",
    }
    return plan


def llada_phase_source(plan: dict[str, Any], checkpoint: int, merge_policy: str) -> str:
    return f"""import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tarfile
import time

import settings as CFG
from qwen_drm_ensemble import classify_qwen_slots, load_qwen_occurrence_counts

PACKAGE = Path({PACKAGE_DIR!r})
MERGE_POLICY = {merge_policy!r}
WORK = Path("/kaggle/working/nvarc_llada_" + MERGE_POLICY.replace("-", "_"))
MODEL = WORK / "model"
ADAPTER = WORK / "adapter"
SOURCE = WORK / "source"
RUNTIME = WORK / "runtime"
OUTPUT = WORK / "output"
PLAN = WORK / "plan.json"
ELIGIBLE = WORK / "eligible_slots.json"
SLOT_REPORT = WORK / "nvarc_slot_report.json"
PRIMARY = WORK / "nvarc_submission.json"
CHALLENGES = Path(CFG.challenges_path())
SCORED_SUBMISSION = Path(CFG.SUBMISSION_PATH).resolve()
PLAN_VALUE = json.loads({json.dumps(plan, sort_keys=True)!r})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\\n")
    temporary.replace(path)


def safe_extract(path, destination):
    destination = destination.resolve()
    with tarfile.open(path, "r") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if not str(target).startswith(str(destination) + os.sep):
                raise RuntimeError("unsafe runtime tar member: " + member.name)
        archive.extractall(destination)


try:
    # The measured batch-4 peak fits the L4 gate but has a narrow margin.
    # Expandable CUDA segments reduce allocator fragmentation without changing
    # model weights, training examples, sampling, or candidate selection.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    clock = json.loads(Path(CFG.ENSEMBLE_CLOCK_PATH).read_text())
    hard_stop = float(clock["hard_stop"])
    if time.time() >= hard_stop - CFG.ENSEMBLE_FINAL_BUFFER_SECONDS:
        raise TimeoutError("no LLaDA generation budget remains; preserving NVARC")
    if WORK.exists():
        raise RuntimeError("refusing preexisting LLaDA work directory")
    WORK.mkdir(parents=True)
    if sha256(PACKAGE / "PACKAGE_MANIFEST.json") != {PACKAGE_MANIFEST_SHA!r}:
        raise RuntimeError("LLaDA package manifest drift")
    if sha256(PACKAGE / "SHA256SUMS") != {PACKAGE_SUMS_SHA!r}:
        raise RuntimeError("LLaDA package sums drift")
    sums = {{}}
    for line in (PACKAGE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in sums or sha256(PACKAGE / name) != digest:
            raise RuntimeError("LLaDA package payload drift: " + name)
        sums[name] = digest
    if sha256(PACKAGE / "model.safetensors") != {MODEL_SHA!r}:
        raise RuntimeError("LLaDA model drift")
    if sha256(PACKAGE / "adapter__adapter_model.safetensors") != {ADAPTER_SHA!r}:
        raise RuntimeError("LLaDA adapter drift")
    if sha256(PACKAGE / "runtime_overlay.tar") != {RUNTIME_SHA!r}:
        raise RuntimeError("LLaDA runtime drift")
    if sha256(PACKAGE / "source__run_architects_llada_ttt_curve.py") != {PACKAGED_RUNNER_SHA!r}:
        raise RuntimeError("LLaDA runner drift")

    gpu_rows = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        check=True, text=True, capture_output=True,
    ).stdout.strip().splitlines()
    if len(gpu_rows) != 4 or any("L4" not in row for row in gpu_rows):
        raise RuntimeError("expected exact Kaggle NvidiaL4x4 machine")

    challenges = json.loads(CHALLENGES.read_text())
    primary = json.loads(SCORED_SUBMISSION.read_text())
    atomic_json(PRIMARY, primary)
    if MERGE_POLICY in {{"hard-missing", "occurrence-second-llada2"}}:
        counts = load_qwen_occurrence_counts(CFG.OUTPUT_DIR)
        report = classify_qwen_slots(
            primary, challenges, occurrence_counts=counts,
            min_occurrences_attempt_1=1,
            min_occurrences_attempt_2=(3 if MERGE_POLICY == "occurrence-second-llada2" else 1),
        )
        atomic_json(SLOT_REPORT, {{"slots": report}})

    safe_extract(PACKAGE / "runtime_overlay.tar", RUNTIME)
    (SOURCE / "src/modules").mkdir(parents=True)
    (SOURCE / "src/__init__.py").write_text("")
    (SOURCE / "src/modules/__init__.py").write_text("")
    shutil.copy2(PACKAGE / "source__run_architects_llada_ttt_curve.py", SOURCE / "run.py")
    shutil.copy2(PACKAGE / "source__architects_llada_runner.py", SOURCE / "src/modules/architects_llada_runner.py")
    shutil.copy2(PACKAGE / "source__grid_utils.py", SOURCE / "src/modules/grid_utils.py")
    MODEL.mkdir(); ADAPTER.mkdir()
    for name in (
        "README.md", "chat_template.jinja", "config.json", "configuration_llada.py",
        "configuration_recursive.py", "model.safetensors", "modeling_llada.py",
        "modeling_recursive.py", "special_tokens_map.json", "tokenizer.json",
        "tokenizer_config.json",
    ):
        os.symlink(PACKAGE / name, MODEL / name)
    for name in (
        "README.md", "SHA256SUMS", "adapter_config.json",
        "adapter_model.safetensors", "checkpoint_receipt.json",
    ):
        os.symlink(PACKAGE / ("adapter__" + name), ADAPTER / name)
    atomic_json(PLAN, PLAN_VALUE)

    eligibility_args = []
    fixed_second_args = []
    if MERGE_POLICY in {{"hard-missing", "occurrence-second-llada2"}}:
        builder_args = [
            sys.executable, "build_llada_eligible_slots_from_nvarc.py",
            "--slot-report", str(SLOT_REPORT), "--challenges", str(CHALLENGES),
            "--output", str(ELIGIBLE), "--receipt", str(WORK / "eligibility_receipt.json"),
        ]
        if MERGE_POLICY == "occurrence-second-llada2":
            builder_args.extend(["--include-low-occurrence", "--only-attempt", "attempt_2"])
        subprocess.run(
            builder_args,
            check=True,
        )
        eligibility_args = ["--eligible-slots", str(ELIGIBLE)]
        if MERGE_POLICY == "occurrence-second-llada2":
            fixed_second_args = ["--fixed-second-llada-attempt", "attempt_2"]
    else:
        fixed_second_args = [
            "--fixed-second-llada-attempt",
            "attempt_2" if MERGE_POLICY == "fixed-second-llada2" else "attempt_1",
        ]
    env_pythonpath = str(RUNTIME / "overlay") + os.pathsep + str(SOURCE)
    command = [
        sys.executable, "-u", "run_architects_llada_kaggle_parallel.py",
        "--plan-template", str(PLAN), "--challenges", str(CHALLENGES),
        "--primary-submission", str(PRIMARY), *eligibility_args, *fixed_second_args,
        "--model", str(MODEL), "--initial-adapter", str(ADAPTER),
        "--runner", str(SOURCE / "run.py"), "--python", sys.executable,
        "--pythonpath", env_pythonpath, "--output-dir", str(OUTPUT),
        "--submission-path", str(SCORED_SUBMISSION), "--gpu-indices", "0,1,2,3",
        "--checkpoint", {checkpoint!r}, "--deadline-unix", str(hard_stop),
        "--final-buffer-seconds", str(CFG.ENSEMBLE_FINAL_BUFFER_SECONDS),
    ]
    remaining = max(1.0, hard_stop - time.time())
    process = subprocess.Popen(command, start_new_session=True)
    try:
        returncode = process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        print("LLaDA coordinator reached hard deadline; terminating its process group", flush=True)
        os.killpg(process.pid, signal.SIGTERM)
        try:
            returncode = process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            returncode = process.wait(timeout=15)
    print("LLaDA coordinator return code:", returncode, flush=True)
except Exception as exc:
    print("LLaDA phase skipped/failed; preserving latest NVARC submission:", repr(exc), flush=True)

if not SCORED_SUBMISSION.is_file():
    raise RuntimeError("no final submission.json")
final_value = json.loads(SCORED_SUBMISSION.read_text())
challenge_value = json.loads(CHALLENGES.read_text())
if sorted(final_value) != sorted(challenge_value):
    raise RuntimeError("final submission task coverage mismatch")
print("Final submission ready:", SCORED_SUBMISSION, flush=True)
"""


def build_notebook(
    *,
    checkpoint: int,
    reserve_seconds: int,
    inference_batch_size: int,
    merge_policy: str = "hard-missing",
) -> dict[str, Any]:
    source = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    cells = [clean_cell(cell) for cell in source["cells"]]
    cells[2]["source"] = lines(patch_settings(text(cells[2]["source"]), reserve_seconds))
    cells[7]["source"] = lines(patch_make_submission(text(cells[7]["source"])))
    plan = production_plan(checkpoint, inference_batch_size, merge_policy)
    run_index = next(index for index, cell in enumerate(cells) if "run_all.py return code" in text(cell["source"]))
    support = [
        writefile_cell("qwen_drm_ensemble.py", QWEN_HELPER.read_text(encoding="utf-8")),
        writefile_cell(
            "build_llada_eligible_slots_from_nvarc.py",
            ELIGIBILITY_BUILDER.read_text(encoding="utf-8"),
        ),
        writefile_cell(
            "run_architects_llada_kaggle_parallel.py",
            COORDINATOR.read_text(encoding="utf-8"),
        ),
    ]
    cells[run_index:run_index] = support
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines(llada_phase_source(plan, checkpoint, merge_policy)),
        }
    )
    if merge_policy == "hard-missing":
        merge_description = (
            "NVARC remains authoritative. LLaDA can fill only invalid, placeholder, "
            "or copy-input slots frozen without solutions; every update is atomic.\n"
        )
    else:
        candidate_name = (
            "second candidate"
            if merge_policy in {"fixed-second-llada2", "occurrence-second-llada2"}
            else "first candidate"
        )
        policy_description = (
            "supplies attempt 2 only for NVARC occurrence-count holes"
            if merge_policy == "occurrence-second-llada2"
            else "supplies submission attempt 2 under a fixed label-free policy"
        )
        merge_description = (
            "NVARC attempt 1 remains authoritative; the preregistered LLaDA "
            f"{candidate_name} {policy_description}, with atomic updates.\n"
        )
    cells.insert(
        0,
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": lines(
                "# ARC Prize 2026: NVARC 93k plus label-safe LLaDA\n\n"
                + merge_description
            ),
        },
    )
    for index, cell in enumerate(cells):
        cell["id"] = hashlib.sha256(f"nvarc-llada-{index}".encode()).hexdigest()[:8]
    metadata = copy.deepcopy(source["metadata"])
    metadata["nvarc_llada_missing_only"] = {
        "dataset_ref": DATASET_REF,
        "checkpoint": checkpoint,
        "reserve_seconds": reserve_seconds,
        "inference_batch_size": inference_batch_size,
        "merge_policy": merge_policy,
        "plan_sha256": hashlib.sha256(
            (json.dumps(plan, separators=(",", ":"), sort_keys=True) + "\n").encode()
        ).hexdigest(),
        "solutions_argument_supported": False,
    }
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=int, required=True, choices=(0, 16, 24, 32, 48, 64))
    parser.add_argument("--llada-reserve-seconds", type=int, required=True)
    parser.add_argument("--inference-batch-size", type=int, default=2, choices=(1, 2, 4))
    parser.add_argument(
        "--merge-policy",
        choices=(
            "hard-missing",
            "fixed-second",
            "fixed-second-llada2",
            "occurrence-second-llada2",
        ),
        default="hard-missing",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not 900 <= args.llada_reserve_seconds <= 4 * 3600:
        raise SystemExit("LLaDA reserve must be between 15 minutes and 4 hours")
    notebook = build_notebook(
        checkpoint=args.checkpoint,
        reserve_seconds=args.llada_reserve_seconds,
        inference_batch_size=args.inference_batch_size,
        merge_policy=args.merge_policy,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(args.output)
    print("notebook_sha256", sha256(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
