"""CPU checks for the independent DRM eval12 download auditor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import audit_drm_eval12_download as auditor  # noqa: E402


def _grid(task_index: int, query_index: int) -> list[list[int]]:
    return [[task_index % 8, query_index % 8]]


def _wrong_grid(task_index: int, query_index: int) -> list[list[int]]:
    # Keep this valid ARC JSON while making it distinct from every gold grid.
    return [[8, (task_index + query_index + 1) % 8]]


def _build_download_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, dict], dict]:
    """Create a complete four-group download and a synthetic repository root."""
    source_root = tmp_path / "source-repo"
    data = source_root / "data"
    data.mkdir(parents=True)

    # Unequal query counts make query-weighted accuracy differ from the
    # official unweighted task macro.  The first 12 sorted IDs are selected.
    source_challenges: dict[str, dict] = {}
    solutions: dict[str, list[list[list[int]]]] = {}
    task_ids = [f"task-{index:02d}" for index in range(12)]
    for task_index, task_id in enumerate(task_ids):
        query_count = 1 + task_index % 4
        source_challenges[task_id] = {
            "train": [],
            "test": [{"input": [[task_index, query_index]]}
                     for query_index in range(query_count)],
        }
        solutions[task_id] = [_grid(task_index, query_index)
                              for query_index in range(query_count)]
    (data / "arc-agi-2_evaluation_challenges.json").write_text(
        json.dumps(source_challenges)
    )
    (data / "arc-agi-2_evaluation_solutions.json").write_text(
        json.dumps(solutions)
    )

    download = tmp_path / "downloaded4group12task"
    runtime = download / "drm-runtime" / "DenoisingRecursionModels"
    runtime.mkdir(parents=True)
    runtime_files = {
        "kaggle_drm_runner.py": b"frozen runner\n",
        "finetune_checkpoint.py": b"frozen finetune\n",
        **{
            f"auxiliary/file_{index:02d}.py": f"auxiliary {index}\n".encode()
            for index in range(62)
        },
    }
    hashes = {}
    for relative, contents in runtime_files.items():
        path = runtime / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        hashes[relative] = hashlib.sha256(contents).hexdigest()
    manifest = tmp_path / "runtime_manifest.json"
    manifest.write_text(json.dumps({"runtime_sha256": hashes}))

    (download / "verification.json").write_text(
        json.dumps({"passed": True, "visible_diagnostic": True})
    )
    challenge_path = download / "eval12" / "arc-agi_test_challenges.json"
    challenge_path.parent.mkdir(parents=True)
    challenge_path.write_text(json.dumps(source_challenges))

    submission: dict[str, list[dict[str, list[list[int]]]]] = {}
    for task_index, task_id in enumerate(task_ids):
        rows = []
        for query_index in range(len(solutions[task_id])):
            # Task 00 is solved completely, task 01 has one of two queries,
            # task 02 has one of three, and so on.  Both attempts remain
            # valid-shaped predictions throughout.
            hit = query_index == 0 or task_index == 0
            rows.append({
                "attempt_1": _grid(task_index, query_index) if hit else
                _wrong_grid(task_index, query_index),
                "attempt_2": _wrong_grid(task_index, query_index),
            })
        submission[task_id] = rows
    (download / "submission.json").write_text(json.dumps(submission))

    report = {
        "status": "complete",
        "competition_rerun": True,
        "support_aux": "none",
        "cohort_balance": "input_order",
        "ttt_deterministic_cuda": True,
        "ttt_deterministic_sdpa_backend": "flash",
        "airv_augmentations_per_test_item": 128,
        "challenge_path": "/kaggle/working/eval12/arc-agi_test_challenges.json",
        "cohorts": {},
    }
    cohorts_root = download / "drm-output" / "cohorts"
    for group_index in range(4):
        label = f"cohort_{group_index:04d}"
        group_task_ids = task_ids[group_index * 3:(group_index + 1) * 3]
        run_root = cohorts_root / label / "runs" / "fingerprint"
        adapt = run_root / "adapt"
        adapt.mkdir(parents=True)
        checkpoint = adapt / "step_1750"
        checkpoint.mkdir()
        (run_root / "run_spec.json").write_text(json.dumps({
            "adaptation": {"compile": False},
        }))
        (adapt / "finetune_report.json").write_text(json.dumps({
            "deterministic_cuda": {"enabled": True, "sdpa_backend": "flash"},
            "adaptation": {"optimizer_steps": 1750},
        }))
        (adapt / "latest_checkpoint.json").write_text(json.dumps({
            "is_final": True, "ema": True, "step": 1750,
        }))
        (run_root / "submission.json").write_text(json.dumps({
            task_id: submission[task_id] for task_id in group_task_ids
        }))
        (cohorts_root / label / "loss.log").write_text(
            "step=1 lm_loss=0.875\nstep=2 lm_loss=0.125\n"
        )
        report["cohorts"][label] = {
            "status": "complete",
            "ttt_batch_size": 12,
            "eval_batch_size": 32,
            "task_ids": group_task_ids,
            "adapted_checkpoint": (
                f"/kaggle/working/drm-output/cohorts/{label}/runs/"
                "fingerprint/adapt/step_1750"
            ),
            "submission_repair": {"fallback_attempt_count": 0},
            "storage_cleanup": {
                "status": "cleaned", "removed_bytes": 100, "retained_bytes": 10,
            },
        }
        # The auditor requires the terminal checkpoint receipt but also
        # requires that the model itself has already been reclaimed.
        checkpoint.rmdir()
    (download / "drm-output").mkdir(exist_ok=True)
    (download / "drm-output" / "run_report.json").write_text(json.dumps(report))
    return download, manifest, source_challenges, report


@pytest.fixture()
def eval12_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    download, manifest, challenges, report = _build_download_fixture(tmp_path)
    monkeypatch.setattr(auditor, "ROOT", tmp_path / "source-repo")
    return download, manifest, challenges, report


def test_valid_download_uses_official_unweighted_task_macro(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture

    result = auditor.audit(download, manifest)

    assert result["status"] == "PASS"
    assert result["task_count"] == 12
    assert result["query_count"] == 30  # 1+2+3+4 repeated three times.
    # Task-level top-2 hits are: 1, 1/2, 1/3, 1/4, repeated three times.
    expected_points = 3 * (1 + 1 / 2 + 1 / 3 + 1 / 4)
    assert result["top2_official_points"] == pytest.approx(expected_points)
    assert result["top2_official_percent"] == pytest.approx(
        100 * expected_points / 12
    )
    assert result["top2_query_hits"] == 12
    assert result["fully_solved_tasks"] == 3


def test_valid_baseline_accepts_absent_determinism_and_cleanup(eval12_fixture) -> None:
    download, manifest, _challenges, report = eval12_fixture
    report["cohort_balance"] = "lpt_support_and_query_cost"
    report.pop("ttt_deterministic_cuda")
    report.pop("ttt_deterministic_sdpa_backend")
    for details in report["cohorts"].values():
        details.pop("storage_cleanup")
    # Baseline finetune reports come from the unpatched runtime and therefore
    # contain no deterministic policy field.  Checkpoint files are absent from
    # the selected JSON/log/py/yaml artifact download.
    for group_index in range(4):
        path = (
            download / "drm-output" / "cohorts" / f"cohort_{group_index:04d}"
            / "runs" / "fingerprint" / "adapt" / "finetune_report.json"
        )
        payload = json.loads(path.read_text())
        payload.pop("deterministic_cuda")
        path.write_text(json.dumps(payload))
    (download / "drm-output" / "run_report.json").write_text(json.dumps(report))

    result = auditor.audit(download, manifest, variant="baseline")

    assert result["status"] == "PASS"
    assert result["variant"] == "baseline"
    assert result["query_count"] == 30
    assert result["groups"][0]["reclaimed_bytes"] == 0


def test_expect_no_compile_accepts_persisted_recipe(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture

    result = auditor.audit(download, manifest, expect_compile=False)

    assert result["compile"]["expected"] is False
    assert result["compile"]["groups"] == {
        f"cohort_{index:04d}": False for index in range(4)
    }
    assert all(group["compile"] is False for group in result["groups"])


def test_expect_compile_rejects_uncompiled_group(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture

    with pytest.raises(ValueError, match="Unexpected compile policy: cohort_0000"):
        auditor.audit(download, manifest, expect_compile=True)


def test_missing_compile_field_is_allowed_only_when_unspecified(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    run_spec = (
        download / "drm-output" / "cohorts" / "cohort_0000" / "runs"
        / "fingerprint" / "run_spec.json"
    )
    run_spec.unlink()

    result = auditor.audit(download, manifest)

    assert result["compile"]["groups"]["cohort_0000"] is None
    with pytest.raises(ValueError, match="Unexpected compile policy: cohort_0000"):
        auditor.audit(download, manifest, expect_compile=False)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("ttt_deterministic_cuda", False, "Selected deterministic/input-order"),
        ("ttt_deterministic_sdpa_backend", "math", "Selected deterministic/input-order"),
    ],
)
def test_wrong_determinism_flags_are_rejected(
    eval12_fixture, field: str, value, message: str
) -> None:
    download, manifest, _challenges, report = eval12_fixture
    report[field] = value
    (download / "drm-output" / "run_report.json").write_text(json.dumps(report))

    with pytest.raises(ValueError, match=message):
        auditor.audit(download, manifest)


def test_wrong_optimizer_update_count_is_rejected(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    adapt_report = (
        download / "drm-output" / "cohorts" / "cohort_0000" / "runs"
        / "fingerprint" / "adapt" / "finetune_report.json"
    )
    payload = json.loads(adapt_report.read_text())
    payload["adaptation"]["optimizer_steps"] = 1749
    adapt_report.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="Wrong optimizer update count: cohort_0000"):
        auditor.audit(download, manifest)


def test_mismatched_merged_prediction_is_rejected(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    group_submission = (
        download / "drm-output" / "cohorts" / "cohort_0000" / "runs"
        / "fingerprint" / "submission.json"
    )
    payload = json.loads(group_submission.read_text())
    task_id = "task-00"
    payload[task_id][0]["attempt_1"] = _wrong_grid(0, 0)
    group_submission.write_text(json.dumps(payload))

    # Keep the top-level merged submission unchanged; the auditor must compare
    # it with each group's independently retained submission.
    with pytest.raises(
        ValueError, match="Merged predictions differ from group output: task-00"
    ):
        auditor.audit(download, manifest)


@pytest.mark.parametrize('field,value', [('ttt_batch_size', 6), ('eval_batch_size', 16)])
def test_batch_backoff_is_not_a_matched_recipe(eval12_fixture, field, value) -> None:
    download, manifest, _challenges, report = eval12_fixture
    report['cohorts']['cohort_0000'][field] = value
    (download / 'drm-output/run_report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='Unexpected training/inference batch size'):
        auditor.audit(download, manifest)


def test_leftover_checkpoint_is_rejected(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    checkpoint = (
        download / "drm-output" / "cohorts" / "cohort_0000" / "runs"
        / "fingerprint" / "adapt" / "step_1750"
    )
    checkpoint.mkdir()

    with pytest.raises(
        ValueError, match="Completed group storage was not reclaimed: cohort_0000"
    ):
        auditor.audit(download, manifest)


def _mark_wrapper_falsepositive(download: Path) -> Path:
    verification_path = download / "verification.json"
    verification = json.loads(verification_path.read_text())
    verification.update({
        "passed": False,
        "visible_diagnostic": True,
        "generation_returncode": 0,
        "cohort_audit": {"passed": True},
        "failures": ["nonfinite values were logged", "eval12 score was unavailable"],
        "nonfinite_audit": {"log_nonfinite_lines": []},
    })
    verification_path.write_text(json.dumps(verification))
    return verification_path


def _write_candidate_diagnostics(download: Path, value, *, ranking: str = "votes") -> Path:
    path = (
        download / "drm-output" / "cohorts" / "cohort_0000" / "runs"
        / "fingerprint" / "eval" / "step_1750" / "evaluators" / "ARC"
        / "candidate_diagnostics.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "candidate_ranking": ranking,
        "queries": [{"ranked_candidates": [{"structure_score": value}]}],
    }))
    return path


def test_narrow_recheck_accepts_documented_negative_infinity(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    verification_path = _mark_wrapper_falsepositive(download)
    _write_candidate_diagnostics(download, float("-inf"))
    original_verification = verification_path.read_text()

    result = auditor.audit(download, manifest, recheck_verification=True)

    assert result["status"] == "PASS"
    assert result["original_wrapper_failed"] is True
    assert result["narrow_recheck"]["passed"] is True
    assert result["narrow_recheck"]["rescan"]["allowed_negative_infinity_count"] == 1
    assert verification_path.read_text() == original_verification


@pytest.mark.parametrize(
    ("relative", "value", "ranking"),
    [
        ("candidate", float("nan"), "votes"),
        ("candidate", float("inf"), "votes"),
        ("candidate", float("-inf"), "structure"),
        ("unrelated", float("-inf"), "votes"),
    ],
)
def test_narrow_recheck_rejects_unapproved_nonfinite_values(
    eval12_fixture, relative: str, value: float, ranking: str
) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    _mark_wrapper_falsepositive(download)
    if relative == "candidate":
        _write_candidate_diagnostics(download, value, ranking=ranking)
    else:
        (download / "unrelated.json").write_text(json.dumps({"score": value}))

    with pytest.raises(ValueError, match="Independent nonfinite recheck failed"):
        auditor.audit(download, manifest, recheck_verification=True)


def test_narrow_recheck_rejects_nonfinite_log_token(eval12_fixture) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    _mark_wrapper_falsepositive(download)
    (download / "unrelated.log").write_text("diagnostic score=+inf\n")

    with pytest.raises(ValueError, match="Independent nonfinite recheck failed"):
        auditor.audit(download, manifest, recheck_verification=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("generation_returncode", 1),
        ("visible_diagnostic", False),
        ("failures", ["nonfinite values were logged"]),
        ("cohort_audit", {"passed": False}),
        ("nonfinite_audit", {"log_nonfinite_lines": ["line"]}),
    ],
)
def test_narrow_recheck_requires_exact_wrapper_gates(
    eval12_fixture, field: str, value
) -> None:
    download, manifest, _challenges, _report = eval12_fixture
    _mark_wrapper_falsepositive(download)
    verification_path = download / "verification.json"
    verification = json.loads(verification_path.read_text())
    verification[field] = value
    verification_path.write_text(json.dumps(verification))
    _write_candidate_diagnostics(download, float("-inf"))

    with pytest.raises(ValueError, match="Narrow verification recheck"):
        auditor.audit(download, manifest, recheck_verification=True)
