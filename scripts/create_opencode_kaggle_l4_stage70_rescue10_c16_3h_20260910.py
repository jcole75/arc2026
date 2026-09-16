#!/usr/bin/env python3
"""3-hour public L4 diagnostic: last full-eval kernel with 70+10 timeouts.

Same frozen v5 runtime, RLM flags, c=16, and seed-1846 shuffle as
``opencode_kaggle_l4_full_eval_c16_20260909``. The only solver-policy change
is replacing ``--no-task-timeout`` with a 4200s stage timeout plus a 600s
no-write rescue. This artifact is a visible notebook run, not a competition
submission.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from create_opencode_kaggle_l4_full_eval_c16_20260909 import (
    BUNDLE_ARCHIVE_SHA256,
    DOCKER_IMAGE,
    MODEL_DATASET,
    RUNTIME_DATASET,
    TASK_ORDER_SEED,
    WHEEL_DATASET,
    _validate_panel,
)
from create_opencode_kaggle_l4_solver3_submission_20260909 import (
    MODEL_CONFIG_SHA256,
    WHEEL_MANIFEST_SHA256,
)


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-full-eval-c16-20260909.ipynb"
OUT = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-stage70-rescue10-c16-3h-20260910.ipynb"
RUN_ID = "opencode_kaggle_l4_stage70_rescue10_c16_3h_20260910"
VISIBLE_MAX_SECONDS = 10800.0
ARCHIVE_RESERVE_SECONDS = 300.0
STAGE_TIMEOUT_SECONDS = 4200
RESCUE_TIMEOUT_SECONDS = 600

NO_TIMEOUT_ARGV = '''        "--stop-on-training-pass", "--detailed-training-feedback", "--no-task-timeout",
        # The outer phase watchdog is the only deadline.  Keeping the runner's
        # legacy internal deadline disabled avoids a hidden second cutoff.
        "--deadline-seconds", "0", "--final-buffer-seconds", "0",'''

TIMEOUT_ARGV = f'''        "--stop-on-training-pass", "--detailed-training-feedback",
        "--stage-timeout", "{STAGE_TIMEOUT_SECONDS}",
        "--no-write-rescue-timeout", "{RESCUE_TIMEOUT_SECONDS}",
        "--no-write-rescue-variant", "xhigh",
        "--no-write-rescue-max-steps", "8",
        "--deadline-seconds", "0", "--final-buffer-seconds", "0",'''


def _patch_timeout_source(source: str) -> str:
    if NO_TIMEOUT_ARGV not in source:
        raise RuntimeError("full-eval runner argv anchor changed; refusing to guess")
    source = source.replace(NO_TIMEOUT_ARGV, TIMEOUT_ARGV, 1)
    if "--no-task-timeout" in source:
        raise RuntimeError("no-task-timeout remains after the settings patch")
    if f'"--stage-timeout", "{STAGE_TIMEOUT_SECONDS}"' not in source:
        raise RuntimeError("stage-timeout was not applied")
    if f'"--no-write-rescue-timeout", "{RESCUE_TIMEOUT_SECONDS}"' not in source:
        raise RuntimeError("no-write-rescue-timeout was not applied")
    source = source.replace(
        "HIDDEN_RERUN = False  # this artifact is the visible public-evaluation run only",
        "HIDDEN_RERUN = False  # 3h public diagnostic; do not competition-submit",
        1,
    )
    meta_anchor = "META = CONSTANTS[\"METADATA\"]\n"
    if meta_anchor not in source:
        raise RuntimeError("META assignment anchor missing")
    source = source.replace(
        meta_anchor,
        meta_anchor
        + "META = {\n"
        + "    **META,\n"
        + f'    "run_id": "{RUN_ID}",\n'
        + f'    "visible_max_seconds": {VISIBLE_MAX_SECONDS},\n'
        + f'    "hidden_max_seconds": {VISIBLE_MAX_SECONDS},\n'
        + f'    "visible_archive_reserve_seconds": {ARCHIVE_RESERVE_SECONDS},\n'
        + f'    "hidden_archive_reserve_seconds": {ARCHIVE_RESERVE_SECONDS},\n'
        + f'    "model_config_sha256": "{MODEL_CONFIG_SHA256}",\n'
        + f'    "wheel_manifest_sha256": "{WHEEL_MANIFEST_SHA256}",\n'
        + '    "training_task_ids": [],\n'
        + '    "public_task_ids": [],\n'
        + '    "competition_submit": False,\n'
        + "}\n",
        1,
    )
    return source


def main() -> int:
    panel_raw = _validate_panel()
    notebook = json.loads(PARENT.read_text())
    source = "".join(notebook["cells"][1]["source"])
    source = _patch_timeout_source(source)
    parent_meta = notebook["metadata"]["arc2026_full_eval"]
    if parent_meta.get("bundle_archive_sha256") != BUNDLE_ARCHIVE_SHA256:
        raise RuntimeError("parent notebook bundle hash drifted from the frozen v5 archive")
    metadata = {
        "run_id": RUN_ID,
        "scope": "visible 3-hour public-evaluation diagnostic; not a competition submission",
        "parent_run_id": "opencode_kaggle_l4_full_eval_c16_20260909",
        "model_dataset": MODEL_DATASET,
        "wheel_dataset": WHEEL_DATASET,
        "runtime_dataset": RUNTIME_DATASET,
        "docker_image": DOCKER_IMAGE,
        "bundle_archive_sha256": BUNDLE_ARCHIVE_SHA256,
        "public_panel_sha256": hashlib.sha256(panel_raw).hexdigest(),
        "expected_public_task_count": 120,
        "task_order_seed": TASK_ORDER_SEED,
        "task_order_algorithm": "random.Random(seed).shuffle(sorted(task_ids))",
        "task_order_label_free": True,
        "query_labels_read": False,
        "query_solutions_attached": False,
        "official_score_available": False,
        "competition_submit": False,
        "visible_max_seconds": VISIBLE_MAX_SECONDS,
        "hidden_max_seconds": VISIBLE_MAX_SECONDS,
        "visible_archive_reserve_seconds": ARCHIVE_RESERVE_SECONDS,
        "hidden_archive_reserve_seconds": ARCHIVE_RESERVE_SECONDS,
        "host_scoring": {
            "required": True,
            "inputs": "immutable submission_checkpoints/*.submission.json plus published_unix receipts",
            "denominator": "all 120 public tasks and every query in the frozen challenge attachment",
            "performed_in_notebook": False,
        },
        "global_wall_clock": {
            "visible_max_seconds": VISIBLE_MAX_SECONDS,
            "archive_reserve_seconds": ARCHIVE_RESERVE_SECONDS,
            "stage_timeout_seconds": float(STAGE_TIMEOUT_SECONDS),
            "no_write_rescue_timeout_seconds": float(RESCUE_TIMEOUT_SECONDS),
            "task_timeout": "4200s stage plus 600s no-write rescue if solver stub remains",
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
            "no_task_timeout": False,
            "stage_timeout_seconds": STAGE_TIMEOUT_SECONDS,
            "no_write_rescue_timeout_seconds": RESCUE_TIMEOUT_SECONDS,
            "rlm_training_context": True,
            "atomic_full_shape_submission": True,
        },
    }
    if "HIDDEN_RERUN = False" not in source:
        raise RuntimeError("diagnostic must pin HIDDEN_RERUN False")
    notebook["cells"][0]["source"] = [
        "# ARC-AGI-2 public diagnostic: 70 min stage + 10 min rescue, 3h wall\n",
        "\n",
        "Private 3-hour L4x4 run of the same v5 Qwen3.8-27B NVFP4 OpenCode RLM kernel as the previous full-eval notebook. Concurrency 16, seed-1846 shuffle, continuous slot refill. The only intended change is per-task timing: 4,200-second stage timeout plus 600-second no-write rescue if `solver.py` is still a stub. Query labels are never read here. This is not a competition submission.\n",
    ]
    notebook["cells"][1]["source"] = source.splitlines(keepends=True)
    notebook["metadata"]["arc2026_full_eval"] = metadata
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1) + "\n")
    print(OUT)
    print(
        json.dumps(
            {
                "notebook_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
                "notebook_bytes": OUT.stat().st_size,
                "bundle_archive_sha256": BUNDLE_ARCHIVE_SHA256,
                "public_panel_sha256": hashlib.sha256(panel_raw).hexdigest(),
                "task_order_seed": TASK_ORDER_SEED,
                "visible_max_seconds": VISIBLE_MAX_SECONDS,
                "stage_timeout_seconds": STAGE_TIMEOUT_SECONDS,
                "no_write_rescue_timeout_seconds": RESCUE_TIMEOUT_SECONDS,
                "competition_submit": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
