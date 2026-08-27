from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest
from scripts.prepare_opencode_missing_candidate_repair import (
    finalize_repair,
    prepare_repair,
    validate_prepared,
)


POLICY = (
    Path(__file__).resolve().parents[2]
    / "docs/experiments/post_selection_missing_candidate_repair_policy_20260827.json"
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n")


def _fixture(tmp_path: Path) -> dict[str, Path | dict]:
    challenges = {
        "keep": {"train": [], "test": [{"input": [[0, 0]]}]},
        "hole": {"train": [], "test": [{"input": [[0, 0]]}]},
        "err": {"train": [], "test": [{"input": [[0, 0]]}]},
    }
    challenges_path = tmp_path / "challenges.json"
    _write(challenges_path, challenges)
    primary = {
        "keep": [{"attempt_1": [[1, 1]], "attempt_2": [[0]]}],
        "hole": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        "err": [{"attempt_1": [[2, 2]], "attempt_2": [[0]]}],
    }
    run_root = tmp_path / "primary-run"
    experiment = "primary"
    for task_id in challenges:
        _write(run_root / experiment / task_id / "submission.json", primary)
    primary_records = {
        "metadata": {"finished_unix": 100.0},
        "records": [
            {"task_id": "keep", "test_index": 0, "error": None},
            {"task_id": "hole", "test_index": 0, "error": None},
            {"task_id": "err", "test_index": 0, "error": "training failed"},
        ],
    }
    _write(run_root / experiment / "aggregate.records.json", primary_records)
    primary_plan = {
        "format_version": 1,
        "target_concurrency": 8,
        "experiments": [
            {
                "name": experiment,
                "task_ids": list(challenges),
                "argv": [
                    sys.executable,
                    "scripts/run_nvarc_opencode_fallback.py",
                    "--challenges",
                    str(challenges_path),
                    "--nvarc-submission",
                    str(tmp_path / "empty.json"),
                    "--base-url",
                    "http://127.0.0.1:8000",
                    "--context-size",
                    "65536",
                    "--output-limit",
                    "32768",
                    "--stage-timeout",
                    "14400",
                    "--precommit-timeout",
                    "14400",
                    "--recovery-timeout",
                    "1",
                    "--final-candidate-timeout",
                    "1",
                    "--precommit-output-limit",
                    "32768",
                    "--airv-mode",
                    "single",
                    "--opencode-sandbox",
                    "--sandbox-network-mode",
                    "isolated",
                ],
            }
        ],
    }
    primary_plan_path = tmp_path / "primary-plan.json"
    _write(primary_plan_path, primary_plan)
    return {
        "challenges": challenges,
        "challenges_path": challenges_path,
        "primary": primary,
        "run_root": run_root,
        "experiment": experiment,
        "primary_plan_path": primary_plan_path,
    }


def _prepare(tmp_path: Path) -> tuple[dict, dict[str, Path | dict], Path]:
    fixture = _fixture(tmp_path)
    output_root = tmp_path / "repair-run"
    manifest = prepare_repair(
        policy_path=POLICY,
        primary_plan_path=fixture["primary_plan_path"],
        primary_run_root=fixture["run_root"],
        primary_experiment=str(fixture["experiment"]),
        challenges_path=fixture["challenges_path"],
        output_root=output_root,
    )
    return manifest, fixture, output_root


def _write_repair_artifacts(
    manifest: dict,
    fixture: dict[str, Path | dict],
    repair_root: Path,
    *,
    mutate_primary: bool = False,
    inspection: bool = False,
) -> None:
    primary = fixture["primary"]
    repaired = copy.deepcopy(primary)
    repaired["hole"][0] = {"attempt_1": [[3, 3]], "attempt_2": [[4, 4]]}
    repaired["err"][0] = {
        "attempt_1": [[9, 9]] if mutate_primary else [[2, 2]],
        "attempt_2": [[5, 5]],
    }
    experiment = manifest["repair_experiment"]
    for task_id in manifest["selected_task_ids"]:
        _write(repair_root / experiment / task_id / "submission.json", repaired)
    records = []
    for task_id in manifest["selected_task_ids"]:
        records.append(
            {
                "task_id": task_id,
                "test_index": 0,
                "attempt_1": repaired[task_id][0]["attempt_1"],
                "attempt_2": repaired[task_id][0]["attempt_2"],
                "error": None,
                "stages": [],
                "audit": {
                    "protocol_clean": True,
                    "workspace_preflight": {"passed": True},
                    "solver_output_inspection_attempts": (
                        [{"command": "python solver.py"}]
                        if inspection and task_id == "hole"
                        else []
                    ),
                },
                "settings": {
                    "sandboxed": True,
                    "sandbox_network_mode": "isolated",
                },
            }
        )
    _write(
        repair_root / experiment / "aggregate.records.json",
        {"metadata": {"finished_unix": 200.0}, "records": records},
    )


def test_prepare_selects_only_errors_or_missing_attempt1(tmp_path: Path) -> None:
    manifest, _fixture_data, output_root = _prepare(tmp_path)
    assert manifest["selected_task_ids"] == ["err", "hole"]
    assert manifest["task_reasons"]["keep"]["selected"] is False
    plan = json.loads((output_root / "repair.plan.json").read_text())
    assert plan["target_concurrency"] == 6
    assert plan["experiments"][0]["task_ids"] == ["err", "hole"]
    argv = plan["experiments"][0]["argv"]
    assert argv[argv.index("--precommit-timeout") + 1] == "900"
    assert argv[argv.index("--stage-timeout") + 1] == "4500"
    assert argv[argv.index("--nvarc-submission") + 1] == str(
        output_root / "primary.aggregate.submission.json"
    )
    validation = validate_prepared(output_root / "repair.selection.json")
    assert validation["valid"] is True
    assert validation["selected_task_count"] == 2
    for task_id in manifest["selected_task_ids"]:
        link = (
            output_root
            / manifest["repair_experiment"]
            / "dashboard_scratch"
            / f"scratch_{task_id}"
        )
        assert link.is_symlink()


def test_prepare_caps_six_with_errors_before_visible_sjf(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    challenges = copy.deepcopy(fixture["challenges"])
    primary = copy.deepcopy(fixture["primary"])
    for index in range(1, 7):
        task_id = f"hole_{index}"
        challenges[task_id] = {
            "train": [],
            "test": [{"input": [[0] * index]}],
        }
        primary[task_id] = [{"attempt_1": [[0]], "attempt_2": [[0]]}]

    challenges_path = fixture["challenges_path"]
    _write(challenges_path, challenges)
    run_root = fixture["run_root"]
    experiment = str(fixture["experiment"])
    for task_id in challenges:
        _write(run_root / experiment / task_id / "submission.json", primary)

    records = [
        {
            "task_id": task_id,
            "test_index": 0,
            "error": "training failed" if task_id == "err" else None,
        }
        for task_id in challenges
    ]
    _write(
        run_root / experiment / "aggregate.records.json",
        {"metadata": {"finished_unix": 100.0}, "records": records},
    )
    plan = json.loads(Path(fixture["primary_plan_path"]).read_text())
    plan["experiments"][0]["task_ids"] = list(challenges)
    _write(Path(fixture["primary_plan_path"]), plan)

    output_root = tmp_path / "repair-capped"
    manifest = prepare_repair(
        policy_path=POLICY,
        primary_plan_path=Path(fixture["primary_plan_path"]),
        primary_run_root=run_root,
        primary_experiment=experiment,
        challenges_path=challenges_path,
        output_root=output_root,
    )
    assert manifest["selected_task_ids"] == [
        "err",
        "hole_1",
        "hole",
        "hole_2",
        "hole_3",
        "hole_4",
    ]


def test_finalize_fills_holes_and_preserves_valid_primary(tmp_path: Path) -> None:
    manifest, fixture, output_root = _prepare(tmp_path)
    _write_repair_artifacts(manifest, fixture, output_root)
    report = finalize_repair(
        manifest_path=output_root / "repair.selection.json",
        repair_run_root=output_root,
        output_submission=output_root / "combined.submission.json",
        output_records=output_root / "combined.records.json",
        output_report=output_root / "merge.report.json",
    )
    combined = json.loads((output_root / "combined.submission.json").read_text())
    assert combined["keep"][0]["attempt_1"] == [[1, 1]]
    assert combined["err"][0]["attempt_1"] == [[2, 2]]
    assert combined["hole"][0] == {
        "attempt_1": [[3, 3]],
        "attempt_2": [[4, 4]],
    }
    assert combined["err"][0]["attempt_2"] == [[5, 5]]
    assert report["primary_mutation_count"] == 0
    assert report["filled_attempt_1"] == 1
    assert report["filled_attempt_2"] == 2
    assert report["strict_audit"]["strict_clean"] is True


def test_finalize_records_match_fail_closed_submission(tmp_path: Path) -> None:
    manifest, fixture, output_root = _prepare(tmp_path)
    _write_repair_artifacts(manifest, fixture, output_root)
    experiment = manifest["repair_experiment"]
    hole_submission_path = output_root / experiment / "hole" / "submission.json"
    repaired = json.loads(hole_submission_path.read_text())
    repaired["hole"][0]["attempt_1"] = [[0, 0]]  # exact visible test-input copy
    _write(hole_submission_path, repaired)
    records_path = output_root / experiment / "aggregate.records.json"
    records_payload = json.loads(records_path.read_text())
    for row in records_payload["records"]:
        if row["task_id"] == "hole":
            row["attempt_1"] = [[0, 0]]
    _write(records_path, records_payload)

    report = finalize_repair(
        manifest_path=output_root / "repair.selection.json",
        repair_run_root=output_root,
        output_submission=output_root / "combined.submission.json",
        output_records=output_root / "combined.records.json",
        output_report=output_root / "merge.report.json",
    )
    combined = json.loads((output_root / "combined.submission.json").read_text())
    combined_records = json.loads((output_root / "combined.records.json").read_text())
    hole_record = next(
        row for row in combined_records["records"] if row["task_id"] == "hole"
    )
    assert combined["hole"][0]["attempt_1"] == [[0]]
    assert hole_record["attempt_1"] == [[0]]
    assert report["rejected_invalid_or_duplicate_candidates"] == 1


def test_finalize_rejects_primary_mutation(tmp_path: Path) -> None:
    manifest, fixture, output_root = _prepare(tmp_path)
    _write_repair_artifacts(manifest, fixture, output_root, mutate_primary=True)
    with pytest.raises(ValueError, match="mutated valid primary slot"):
        finalize_repair(
            manifest_path=output_root / "repair.selection.json",
            repair_run_root=output_root,
            output_submission=output_root / "combined.submission.json",
            output_records=output_root / "combined.records.json",
            output_report=output_root / "merge.report.json",
        )


def test_finalize_rejects_solver_output_inspection(tmp_path: Path) -> None:
    manifest, fixture, output_root = _prepare(tmp_path)
    _write_repair_artifacts(manifest, fixture, output_root, inspection=True)
    with pytest.raises(ValueError, match="strict label-safe audit"):
        finalize_repair(
            manifest_path=output_root / "repair.selection.json",
            repair_run_root=output_root,
            output_submission=output_root / "combined.submission.json",
            output_records=output_root / "combined.records.json",
            output_report=output_root / "merge.report.json",
        )
