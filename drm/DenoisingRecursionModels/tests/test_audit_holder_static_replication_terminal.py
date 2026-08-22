from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.audit_holder_static_replication_terminal import audit_terminal


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _queries() -> list[dict]:
    rows = [
        {"task_name": f"arc15_hard100::task_{i}", "task_group": "arc15_hard100", "query_index": 0}
        for i in range(100)
    ]
    for i in range(120):
        count = 2 if i < 52 else 1
        rows.extend(
            {"task_name": f"arc2_full120::task_{i}", "task_group": "arc2_full120", "query_index": q}
            for q in range(count)
        )
    assert len(rows) == 272
    return rows


def _fixture(root: Path) -> tuple[Path, Path, Path, str]:
    run, original = root / "replication", root / "original"
    source = root / "source.pt"
    source.write_bytes(b"source checkpoint")
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    (run / "HOLDER_STATIC_REPLICATION_TERMINAL").parent.mkdir(parents=True)
    (run / "HOLDER_STATIC_REPLICATION_TERMINAL").touch()
    checkpoint = run / "arm/step_50"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"replication")
    original_checkpoint = original / "arms/static_p2/step_50"
    original_checkpoint.parent.mkdir(parents=True)
    original_checkpoint.write_bytes(b"original")
    _write(
        run / "preflight.json",
        {"status": "pass", "purpose": "independent_training_seed_replication",
         "original_training_seed": 820081, "replication_training_seed": 820181,
         "evaluation_seed": 20260808, "tasks": 220, "queries": 272,
         "optimizer_updates": 200},
    )
    _write(
        run / "arm/activity_audit.json",
        {"status": "pass", "objective": "holder", "checkpoint": str(checkpoint),
         "source_checkpoint": str(source), "checkpoint_step": 50,
         "optimizer_updates": 200, "changed_non_frozen_tensor_count": 2},
    )
    task_groups = {
        "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
        "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
    }
    _write(run / "ttt_eval_lineage_audit.json", {"status": "pass", "task_groups": task_groups})

    expected = {
        ("original_seed820081", 32): (original / "evals/static_p2/airv32/step_50/metrics.json", original_checkpoint),
        ("original_seed820081", 128): (original / "evals/static_p2/airv128/step_50/metrics.json", original_checkpoint),
        ("replication_seed820181", 32): (run / "eval_airv32/step_50/metrics.json", checkpoint),
        ("replication_seed820181", 128): (run / "eval_airv128/step_50/metrics.json", checkpoint),
    }
    summary_rows = []
    for (name, views), (path, model) in expected.items():
        metrics = {
            f"{group}/pass@{cutoff}": 0.1
            for group in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120")
            for cutoff in (1, 2, 5, 10, views)
        }
        _write(path, {"step": 50, "checkpoint": str(model), "metrics": metrics})
        _write(path.parent / "evaluators/ARC/candidate_diagnostics.json", {"queries": _queries()})
        summary_rows.append({"name": name, "airv": views, "metrics_path": str(path)})
    for views in (32, 128):
        inference = {"bootstrap_samples": 100000}
        _write(
            run / f"analysis/original_vs_replication_airv{views}.json",
            {"format_version": 2, "shared_pass_Ks": [1, 2, 5, 10, views],
             "paired_task_inference": {"seed": 820181 + views,
                                       "by_pass_k": {"2": {"all": inference}}}},
        )
    _write(
        run / "summary.json",
        {"status": "complete", "protocol": "independent HolderPO p=+2 training-seed replication",
         "selection_is_label_informed": False, "original_training_seed": 820081,
         "replication_training_seed": 820181, "evaluation_seed": 20260808,
         "rows": summary_rows, "replication_minus_original": [{"airv": 32}, {"airv": 128}]},
    )
    return run, original, source, source_sha


def test_terminal_audit_accepts_complete_matched_replication(tmp_path: Path) -> None:
    run, original, source, source_sha = _fixture(tmp_path)
    result = audit_terminal(run, original, source, source_sha256=source_sha)
    assert result["status"] == "pass"
    assert result["tasks"] == 220 and result["queries"] == 272
    assert result["budgets"] == [32, 128]


def test_terminal_audit_rejects_wrong_evaluated_checkpoint(tmp_path: Path) -> None:
    run, original, source, source_sha = _fixture(tmp_path)
    path = run / "eval_airv128/step_50/metrics.json"
    payload = json.loads(path.read_text())
    payload["checkpoint"] = str(run / "wrong-step")
    path.write_text(json.dumps(payload))
    with pytest.raises(AssertionError):
        audit_terminal(run, original, source, source_sha256=source_sha)


def test_terminal_audit_rejects_source_drift(tmp_path: Path) -> None:
    run, original, source, source_sha = _fixture(tmp_path)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        audit_terminal(run, original, source, source_sha256=source_sha)
