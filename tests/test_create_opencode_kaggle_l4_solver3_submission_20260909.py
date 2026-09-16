from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "arc2026-opencode-qwen38-l4x4-solver3-submission-20260909.ipynb"


def test_standalone_notebook_is_dynamic_and_parses():
    notebook = json.loads(NOTEBOOK.read_text())
    source = "".join(notebook["cells"][1]["source"])
    ast.parse(source)
    assert "arc-agi_test_challenges.json" in source
    assert "arc-agi_evaluation_challenges.json" in source
    assert "KAGGLE_IS_COMPETITION_RERUN" in source
    assert "ROOT_SUBMISSION" in source
    assert "continuous_backfill" in source
    assert "--concurrency" in source
    assert 'run_runner("competition", ordered_path, baseline, ids, 16' in source
    assert '"--max-num-seqs", "16"' in source
    assert "random.Random(20260909).shuffle(ids)" in source
    assert "score_observations" in source
    assert "--no-task-timeout" in source
    assert "solutions.json" not in source
    assert "arc-agi_evaluation_solutions" not in source
    # These are the fixed diagnostic IDs.  A standalone export must not bake
    # them into the source; runtime selection comes from the attachment.
    for task_id in (
        "8e5c0c38", "6e4f6532", "aa4ec2a5", "16b78196", "7b3084d4",
        "dd6b8c4b", "2d0172a1", "58490d8a", "981571dc", "8f3a5a89",
        "4c7dc4dd", "faa9f03d", "88bcf3b4", "db695cfb", "a32d8b75",
    ):
        assert task_id not in source


def test_standalone_kernel_metadata_preserves_four_l4_runtime():
    notebook = json.loads(NOTEBOOK.read_text())
    kaggle = notebook["metadata"]["kaggle"]
    assert kaggle["accelerator"] == "nvidiaL4"
    assert len(kaggle["dataSources"]) == 3
    assert notebook["metadata"]["arc2026_standalone"]["visible_max_seconds"] == 7200.0
    assert notebook["metadata"]["arc2026_standalone"]["hidden_max_seconds"] == 43200.0
    assert notebook["metadata"]["arc2026_standalone"]["server_protocol"]["concurrency"] == 16
    assert kaggle["dockerImagePinnings"] == [
        "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
    ]
