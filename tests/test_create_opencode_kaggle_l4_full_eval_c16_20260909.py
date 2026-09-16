from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "arc2026-opencode-qwen38-l4x4-full-eval-c16-20260909.ipynb"
PANEL = ROOT / "data/arc-agi-2_evaluation_challenges.json"
PANEL_SHA256 = "e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8"


def _notebook_and_source():
    notebook = json.loads(NOTEBOOK.read_text())
    source = "".join(notebook["cells"][1]["source"])
    return notebook, source


def test_full_eval_source_is_label_safe_ordered_and_parseable():
    notebook, source = _notebook_and_source()
    ast.parse(source)
    metadata = notebook["metadata"]["arc2026_full_eval"]
    assert metadata["run_id"] == "opencode_kaggle_l4_full_eval_c16_20260909"
    assert metadata["expected_public_task_count"] == 120
    assert metadata["public_panel_sha256"] == PANEL_SHA256
    assert metadata["task_order_seed"] == 1846
    assert metadata["task_order_algorithm"] == "random.Random(seed).shuffle(sorted(task_ids))"
    assert metadata["query_labels_read"] is False
    assert metadata["query_solutions_attached"] is False
    assert metadata["host_scoring"]["denominator"].startswith("all 120 public tasks")

    assert "HIDDEN_RERUN = False" in source
    assert "ids = sorted(challenges)" in source
    assert "random.Random(TASK_ORDER_SEED).shuffle(ids)" in source
    assert '"--job-order", "challenge"' in source
    assert "public_evaluation_ordered_challenges.json" in source
    assert 'run_runner("competition", ordered_path, baseline, ids, 16' in source
    assert '"--max-num-seqs", "16"' in source
    assert '"--context-size", "65536"' in source
    assert '"--output-limit", "32768"' in source
    assert "--no-task-timeout" in source
    assert "--deadline-seconds", "0" in source
    assert "_write_immutable_submission_checkpoint" in source
    assert "published_unix" in source
    assert "last_heartbeat >= 5" in source
    assert "arc-agi_evaluation_solutions" not in source
    assert "arc-agi_test_solutions" not in source


def test_panel_hash_and_documented_order_are_reproducible():
    raw = PANEL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PANEL_SHA256
    challenges = json.loads(raw)
    assert len(challenges) == 120
    ids = sorted(challenges)
    random.Random(1846).shuffle(ids)
    assert ids[:5] == ["edb79dae", "e12f9a14", "16b78196", "dd6b8c4b", "409aa875"]


def test_kaggle_metadata_requests_l4_and_three_frozen_datasets():
    notebook, _ = _notebook_and_source()
    kaggle = notebook["metadata"]["kaggle"]
    assert kaggle["accelerator"] == "nvidiaL4"
    assert kaggle["isGpuEnabled"] is True
    assert kaggle["isInternetEnabled"] is False
    assert len(kaggle["dataSources"]) == 3
    assert kaggle["dockerImagePinnings"] == [
        "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
    ]
    protocol = notebook["metadata"]["arc2026_full_eval"]
    assert protocol["global_wall_clock"] == {
        "visible_max_seconds": 7200.0,
        "archive_reserve_seconds": 300.0,
        "task_timeout": "disabled; only outer startup-inclusive clock",
    }
    assert protocol["server_protocol"]["max_num_seqs"] == 16
    assert protocol["server_protocol"]["continuous_refill"] is True
