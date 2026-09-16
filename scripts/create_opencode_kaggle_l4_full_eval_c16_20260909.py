#!/usr/bin/env python3
"""Build the bounded, full public ARC-AGI-2 Qwen3.8 L4x4 evaluation.

This is a small wrapper around the already reviewed v5 submission builder. It
keeps the frozen model, wheelhouse, runtime, prompt, and OpenCode settings,
but makes this particular artifact a visible full-120 evaluation with one
explicit, label-independent task order. It does not push or launch a Kaggle
job.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_BUILDER = ROOT / "scripts" / "create_opencode_kaggle_l4_solver3_submission_20260909.py"
BUNDLE_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_kaggle_l4_diagnostic_20260909_proot_v2_prepared/bundle"
)
PANEL_SOURCE = ROOT / "data/arc-agi-2_evaluation_challenges.json"
OUT = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-full-eval-c16-20260909.ipynb"

MODEL_DATASET = "jcole75/qwen38-27b-nvfp4-hf-snapshot"
WHEEL_DATASET = "jcole75/qwen38-vllm0271-cu130-packs-20260822bm"
RUNTIME_DATASET = "jcole75/arc2026-qwen38-opencode-runtime"
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)
PANEL_SHA256 = "e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8"
BUNDLE_ARCHIVE_SHA256 = "b53911be7fdcb161992d7294353649d37ce5503805013303bee331990db41c91"
TASK_ORDER_SEED = 1846


def _load_builder():
    spec = importlib.util.spec_from_file_location("_l4_submission_builder", SUBMISSION_BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SUBMISSION_BUILDER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _validate_panel() -> bytes:
    raw = PANEL_SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PANEL_SHA256:
        raise RuntimeError("public evaluation challenge panel hash changed")
    panel = json.loads(raw)
    if not isinstance(panel, dict) or len(panel) != 120:
        raise RuntimeError("expected the 120-task public evaluation panel")
    for task_id, task in panel.items():
        if not isinstance(task, dict) or set(task) != {"train", "test"}:
            raise RuntimeError(f"malformed public task {task_id}")
        if not isinstance(task["train"], list) or not isinstance(task["test"], list):
            raise RuntimeError(f"malformed public task arrays {task_id}")
        for pair in task["train"]:
            if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
                raise RuntimeError(f"training pair is malformed for {task_id}")
        for pair in task["test"]:
            if not isinstance(pair, dict) or set(pair) != {"input"}:
                raise RuntimeError(f"query label or extra field found for {task_id}")
    return raw


def _patch_full_eval_source(source: str) -> str:
    """Bind the reusable v5 runtime to this exact visible full-120 run."""
    source = source.replace(
        'HIDDEN_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true", "yes", "on"}',
        "HIDDEN_RERUN = False  # this artifact is the visible public-evaluation run only",
    )
    source = source.replace(
        'ROOT_SUBMISSION = Path("/kaggle/working/submission.json")\n',
        'ROOT_SUBMISSION = Path("/kaggle/working/submission.json")\n'
        'TASK_ORDER_SEED = int(META["task_order_seed"])\n'
        'EXPECTED_PUBLIC_TASK_COUNT = int(META["expected_public_task_count"])\n'
        'import random\n',
        1,
    )
    source = source.replace(
        '"--board-encoding", "digits", "--concurrency", str(concurrency),',
        '"--board-encoding", "digits", "--job-order", "challenge", "--concurrency", str(concurrency),',
        1,
    )
    source = source.replace(
        '        ids = list(challenges)\n        STATE["competition"] = {',
        '        ids = sorted(challenges)\n'
        '        random.Random(TASK_ORDER_SEED).shuffle(ids)\n'
        '        if len(ids) != EXPECTED_PUBLIC_TASK_COUNT:\n'
        '            raise RuntimeError(f"expected {EXPECTED_PUBLIC_TASK_COUNT} public tasks, got {len(ids)}")\n'
        '        ordered_challenges = {task_id: challenges[task_id] for task_id in ids}\n'
        '        ordered_path = WORK / "public_evaluation_ordered_challenges.json"\n'
        '        ordered_path.write_text(json.dumps(ordered_challenges, separators=(",", ":")) + "\\n")\n'
        '        STATE["competition"] = {',
        1,
    )
    source = source.replace(
        '            "selection": "all attached competition tasks",\n            "query_labels_read": False,',
        '            "selection": "all attached public evaluation tasks",\n'
        '            "task_order_seed": TASK_ORDER_SEED,\n'
        '            "task_order_algorithm": "random.Random(seed).shuffle(sorted(task_ids))",\n'
        '            "ordered_task_ids": ids,\n'
        '            "ordered_panel_path": str(ordered_path),\n'
        '            "ordered_panel_sha256": digest(ordered_path),\n'
        '            "query_labels_read": False,',
        1,
    )
    source = source.replace(
        '        phase, phase_dir = run_runner("competition", challenge_path, baseline, ids, 16, budget, challenges)',
        '        phase, phase_dir = run_runner("competition", ordered_path, baseline, ids, 16, budget, challenges)',
        1,
    )
    anchor = '''    STATE["submission_checkpoint"] = {
        "path": str(ROOT_SUBMISSION), "sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "task_count": len(payload), "observed_unix": now(),
    }


def _mirror_submission(path, challenges):'''
    replacement = '''    STATE["submission_checkpoint"] = {
        "path": str(ROOT_SUBMISSION), "sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "task_count": len(payload), "observed_unix": now(),
    }
    _write_immutable_submission_checkpoint(payload, raw)


def _write_immutable_submission_checkpoint(payload, raw):
    """Save changed full-shape outputs with an honest publication timestamp."""
    root = WORK / "submission_checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    digest_hex = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    seen = STATE.setdefault("immutable_checkpoint_hashes", [])
    if digest_hex in seen:
        return
    sequence = len(seen)
    output = root / f"{sequence:06d}-{digest_hex[:16]}.submission.json"
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_bytes(raw.encode("utf-8"))
    os.replace(temporary, output)
    observed = now()
    receipt = {
        "schema": "opencode-full-eval-submission-checkpoint-v1",
        "sequence": sequence,
        "run_id": RUN_ID,
        "submission_path": str(output),
        "submission_sha256": digest_hex,
        "task_count": len(payload),
        "query_count": sum(len(rows) for rows in payload.values()),
        "published_unix": observed,
        "elapsed_seconds": observed - STARTED,
        "source": "atomic full-shape checkpoint; host labels are not read here",
    }
    (root / f"{sequence:06d}.receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\\n"
    )
    seen.append(digest_hex)
    STATE["submission_checkpoint_directory"] = str(root)


def _mirror_submission(path, challenges):'''
    if anchor not in source:
        raise RuntimeError("v5 submission checkpoint anchor changed")
    source = source.replace(anchor, replacement, 1)
    source = source.replace(
        "if now() - last_heartbeat >= 20:",
        "if now() - last_heartbeat >= 5:",
        1,
    )
    return source


def _notebook(source: str, metadata: dict) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# ARC-AGI-2 public evaluation: Qwen3.8 OpenCode on four L4s\n",
                    "\n",
                    "This private diagnostic runs all 120 public-evaluation tasks with the verified v5 Qwen3.8-27B NVFP4 OpenCode runtime at task concurrency 16. The task order is a reproducible random.Random(1846) shuffle of sorted task IDs and uses only label-free challenge inputs. Each task is admitted once and the worker queue continuously refills a slot when a task finishes.\n",
                    "\n",
                    "The model receives the original full reasoning context and output cap (context 65,536; output 32,768; xhigh). The notebook has a single 7,200-second startup-inclusive wall clock with an explicit cleanup reserve. It atomically publishes a full-shape submission after each completed task and keeps small immutable timestamped checkpoints for host-side score-versus-time analysis. Query labels and solutions are never read in the notebook.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "arc2026_full_eval": metadata,
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [
                    {"source": MODEL_DATASET, "datasetId": 0},
                    {"source": WHEEL_DATASET, "datasetId": 1},
                    {"source": RUNTIME_DATASET, "datasetId": 2},
                ],
                "dockerImagePinnings": [DOCKER_IMAGE],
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
    if not BUNDLE_ROOT.is_dir():
        raise SystemExit(f"verified v5 solver bundle is missing: {BUNDLE_ROOT}")
    panel_raw = _validate_panel()
    base = _load_builder()
    diagnostic = base.load_base()
    diagnostic.BUNDLE_ROOT = BUNDLE_ROOT
    bundle_raw = diagnostic.bundle_archive()
    observed_bundle_sha = hashlib.sha256(bundle_raw).hexdigest()
    if observed_bundle_sha != BUNDLE_ARCHIVE_SHA256:
        raise RuntimeError("frozen v5 solver bundle archive hash changed")
    metadata = {
        "run_id": "opencode_kaggle_l4_full_eval_c16_20260909",
        "scope": "visible ARC-AGI-2 public evaluation full120 only",
        "model_dataset": MODEL_DATASET,
        "wheel_dataset": WHEEL_DATASET,
        "runtime_dataset": RUNTIME_DATASET,
        "docker_image": DOCKER_IMAGE,
        "bundle_archive_sha256": observed_bundle_sha,
        "public_panel_sha256": hashlib.sha256(panel_raw).hexdigest(),
        "expected_public_task_count": 120,
        "task_order_seed": TASK_ORDER_SEED,
        "task_order_algorithm": "random.Random(seed).shuffle(sorted(task_ids))",
        "task_order_label_free": True,
        "query_labels_read": False,
        "query_solutions_attached": False,
        "official_score_available": False,
        "host_scoring": {
            "required": True,
            "inputs": "immutable submission_checkpoints/*.submission.json plus published_unix receipts",
            "denominator": "all 120 public tasks and every query in the frozen challenge attachment",
            "performed_in_notebook": False,
        },
        "global_wall_clock": {
            "visible_max_seconds": 7200.0,
            "archive_reserve_seconds": 300.0,
            "task_timeout": "disabled; only outer startup-inclusive clock",
        },
        "server_protocol": {
            "model_id": "qwen38-l4-tp4-context262144-v2",
            "tensor_parallel_size": 4,
            "server_max_model_len": 262144,
            "max_num_seqs": 16,
            "max_num_batched_tokens": 8192,
            "kv_cache_memory_bytes": 8589934592,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
            "context_size": 65536,
            "reasoning_variant": "xhigh",
            "output_limit": 32768,
            "continuous_refill": True,
        },
        "solver_protocol": {
            "board_encoding": "digits",
            "full_reasoning": True,
            "query_inputs_visible": True,
            "query_outputs_visible": False,
            "prompt_only_test_inputs": True,
            "no_task_timeout": True,
            "atomic_full_shape_submission": True,
        },
    }
    source = _patch_full_eval_source(base.submission_source(diagnostic, bundle_raw, metadata))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_notebook(source, metadata), indent=1) + "\n")
    print(OUT)
    print(json.dumps({
        "notebook_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "notebook_bytes": OUT.stat().st_size,
        "bundle_archive_sha256": observed_bundle_sha,
        "public_panel_sha256": hashlib.sha256(panel_raw).hexdigest(),
        "task_order_seed": TASK_ORDER_SEED,
        "expected_public_task_count": 120,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
