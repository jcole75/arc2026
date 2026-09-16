from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "arc2026-opencode-qwen38-l4x4-stage70-rescue10-c16-3h-20260910.ipynb"
PANEL = ROOT / "data/arc-agi-2_evaluation_challenges.json"
PANEL_SHA256 = "e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8"


def _notebook_and_source():
    notebook = json.loads(NOTEBOOK.read_text())
    source = "".join(notebook["cells"][1]["source"])
    return notebook, source


def test_timeout_settings_keep_parent_runtime():
    notebook, source = _notebook_and_source()
    ast.parse(source)
    metadata = notebook["metadata"]["arc2026_full_eval"]
    assert metadata["run_id"] == "opencode_kaggle_l4_stage70_rescue10_c16_3h_20260910"
    assert metadata["parent_run_id"] == "opencode_kaggle_l4_full_eval_c16_20260909"
    assert metadata["competition_submit"] is False
    assert metadata["task_order_seed"] == 1846
    assert metadata["query_labels_read"] is False
    assert metadata["visible_max_seconds"] == 10800.0
    assert metadata["visible_archive_reserve_seconds"] == 300.0
    assert metadata["global_wall_clock"]["visible_max_seconds"] == 10800.0
    assert metadata["global_wall_clock"]["archive_reserve_seconds"] == 300.0
    assert 'MAX_SECONDS = float(META["hidden_max_seconds"] if HIDDEN_RERUN else META["visible_max_seconds"])' in source
    assert metadata["solver_protocol"]["no_task_timeout"] is False
    assert metadata["solver_protocol"]["stage_timeout_seconds"] == 4200
    assert metadata["solver_protocol"]["no_write_rescue_timeout_seconds"] == 600
    assert metadata["solver_protocol"]["rlm_training_context"] is True

    assert "HIDDEN_RERUN = False" in source
    assert "--no-task-timeout" not in source
    assert '"--stage-timeout", "4200"' in source
    assert '"--no-write-rescue-timeout", "600"' in source
    assert '"--rlm-training-context"' in source
    assert '"--job-order", "challenge"' in source
    assert '"--max-num-seqs", "16"' in source
    assert "random.Random(TASK_ORDER_SEED).shuffle(ids)" in source
    assert '"model_config_sha256": "1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c"' in source
    assert '"wheel_manifest_sha256": "3e3320dc0c3d3711e25662f95cf9cb7310297577af4eaab7bee373471aabde6b"' in source
    assert "arc-agi_evaluation_solutions" not in source
    assert "arc-agi_test_solutions" not in source


def test_same_shuffle_as_parent_full_eval():
    raw = PANEL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PANEL_SHA256
    ids = sorted(json.loads(raw))
    random.Random(1846).shuffle(ids)
    assert ids[:5] == ["edb79dae", "e12f9a14", "16b78196", "dd6b8c4b", "409aa875"]
