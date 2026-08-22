import json
from pathlib import Path

import pytest

from scripts.audit_ttt_eval_lineage import LineageMismatch, audit_ttt_eval_lineage


FULL_GROUPS = {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
HOLDOUT_GROUPS = {
    "arc2_holdout30": {"tasks": 30, "support_pairs": 94, "query_outputs": 50}
}


def _write_suite(
    root: Path,
    *,
    groups: dict,
    num_aug: int,
    source_suffix: str = "full",
) -> None:
    root.mkdir(parents=True)
    sources = {
        "challenges": {"path": f"/{source_suffix}/challenges.json", "sha256": f"c-{source_suffix}"},
        "solutions": {"path": f"/{source_suffix}/solutions.json", "sha256": f"s-{source_suffix}"},
    }
    (root / "eval_suite_manifest.json").write_text(
        json.dumps(
            {
                "version": "test-v1",
                "num_aug": num_aug,
                "task_groups": groups,
                "sources": sources,
            }
        ),
        encoding="utf-8",
    )


def _write_report(path: Path, data_root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"adaptation": {"config": {"data_paths": [str(data_root)]}}}),
        encoding="utf-8",
    )


def test_accepts_same_cohort_with_different_augmentation_counts(tmp_path: Path) -> None:
    train = tmp_path / "full_aug0"
    evaluation = tmp_path / "full_aug32"
    report = tmp_path / "ttt" / "finetune_report.json"
    _write_suite(train, groups=FULL_GROUPS, num_aug=0)
    _write_suite(evaluation, groups=FULL_GROUPS, num_aug=32)
    _write_report(report, train)

    result = audit_ttt_eval_lineage(
        training_artifact=report, eval_data_root=evaluation
    )

    assert result["status"] == "pass"
    assert result["checked_training_data"][0]["num_aug"] == 0
    assert result["task_groups"] == FULL_GROUPS


def test_rejects_holdout_ttt_for_full_suite_airv(tmp_path: Path) -> None:
    holdout = tmp_path / "holdout_aug0"
    evaluation = tmp_path / "full_aug32"
    report = tmp_path / "ttt" / "finetune_report.json"
    _write_suite(holdout, groups=HOLDOUT_GROUPS, num_aug=0, source_suffix="holdout")
    _write_suite(evaluation, groups=FULL_GROUPS, num_aug=32)
    _write_report(report, holdout)

    with pytest.raises(LineageMismatch, match="TTT cohort does not match AIRV"):
        audit_ttt_eval_lineage(
            training_artifact=report, eval_data_root=evaluation
        )


def test_rl_artifact_checks_both_rl_data_and_upstream_ttt(tmp_path: Path) -> None:
    holdout = tmp_path / "holdout_aug0"
    full_train = tmp_path / "full_aug0"
    evaluation = tmp_path / "full_aug32"
    source_dir = tmp_path / "ttt" / "arm"
    checkpoint = source_dir / "step_5000"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    _write_suite(holdout, groups=HOLDOUT_GROUPS, num_aug=0, source_suffix="holdout")
    _write_suite(full_train, groups=FULL_GROUPS, num_aug=0)
    _write_suite(evaluation, groups=FULL_GROUPS, num_aug=32)
    _write_report(source_dir / "finetune_report.json", holdout)
    rl_run = tmp_path / "rl_run.json"
    rl_run.write_text(
        json.dumps(
            {"data_path": str(full_train), "load_checkpoint": str(checkpoint)}
        ),
        encoding="utf-8",
    )

    with pytest.raises(LineageMismatch, match="TTT cohort does not match AIRV"):
        audit_ttt_eval_lineage(
            training_artifact=rl_run, eval_data_root=evaluation
        )


def test_rejects_same_counts_from_different_source_files(tmp_path: Path) -> None:
    train = tmp_path / "full_aug0"
    evaluation = tmp_path / "full_aug32"
    report = tmp_path / "ttt" / "finetune_report.json"
    _write_suite(train, groups=FULL_GROUPS, num_aug=0, source_suffix="version_a")
    _write_suite(evaluation, groups=FULL_GROUPS, num_aug=32, source_suffix="version_b")
    _write_report(report, train)

    with pytest.raises(LineageMismatch):
        audit_ttt_eval_lineage(
            training_artifact=report, eval_data_root=evaluation
        )


def test_rl_artifact_without_ttt_report_fails_closed(tmp_path: Path) -> None:
    full_train = tmp_path / "full_aug0"
    evaluation = tmp_path / "full_aug32"
    checkpoint = tmp_path / "unknown" / "step_1"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    _write_suite(full_train, groups=FULL_GROUPS, num_aug=0)
    _write_suite(evaluation, groups=FULL_GROUPS, num_aug=32)
    rl_run = tmp_path / "rl_run.json"
    rl_run.write_text(
        json.dumps(
            {"data_path": str(full_train), "load_checkpoint": str(checkpoint)}
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="refusing to infer"):
        audit_ttt_eval_lineage(
            training_artifact=rl_run, eval_data_root=evaluation
        )
