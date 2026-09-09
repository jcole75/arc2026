"""Focused, label-safe checks for the DRM eval12 notebook wrapper."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import create_drm_audited_candidate as audited  # noqa: E402
import create_drm_eval12_candidate as candidate  # noqa: E402
from create_drm_eval12_candidate import (  # noqa: E402
    build_code,
    build_notebook,
    load_runtime_hashes,
)


def _namespace(tmp_path: Path, variant: str = "fixed") -> dict:
    namespace = {"__name__": "test_notebook"}
    exec(compile(build_code(variant), f"eval12-{variant}", "exec"), namespace)
    namespace["WORKING_ROOT"] = tmp_path / "working"
    namespace["WORKING_ROOT"].mkdir(parents=True)
    namespace["USER_CONFIG"]["DRM_OUTPUT_DIR"] = str(tmp_path / "output")
    namespace["USER_CONFIG"]["DRM_SUBMISSION_PATH"] = str(tmp_path / "submission.json")
    return namespace


def test_builder_emits_two_variants_and_freezes_recipe() -> None:
    baseline = build_notebook("baseline")
    fixed = build_notebook("fixed")
    baseline_source = "".join(baseline["cells"][1]["source"])
    fixed_source = "".join(fixed["cells"][1]["source"])

    assert "_freeze_eval12" in baseline_source
    assert 'os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "true"' in baseline_source
    assert "EXPECTED_TTT_OPTIMIZER_STEPS = 1750" in baseline_source
    assert "'DRM_TASK_GROUP_SIZE': '3'" in baseline_source
    assert "'DRM_TTT_MAX_STEPS': '1750'" in baseline_source
    assert "'DRM_TTT_BATCH_SIZE': '12'" in baseline_source
    assert "'DRM_TTT_AUGMENTATION_POOL_PER_PARENT': '0'" in baseline_source
    assert "'DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM': '128'" in baseline_source
    assert "VISIBLE_DEADLINE_SECONDS = 2 * 60 * 60" in baseline_source
    assert "PRODUCTION_DEADLINE_SECONDS = 12 * 60 * 60" in baseline_source
    assert "CLEANUP_ENABLED_DEFAULT = 'true'" in fixed_source
    assert '"DRM_CLEANUP_COMPLETED_COHORTS"' in fixed_source
    assert "deterministic CUDA policy" in fixed_source
    compile(baseline_source, "baseline-cell", "exec")
    compile(fixed_source, "fixed-cell", "exec")


def test_runtime_manifest_prefers_explicit_runtime_hashes(tmp_path: Path) -> None:
    hashes = {"a.py": "a" * 64, "b.py": "b" * 64}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "source_plan": "/some/path/that/is/not/a-hash-map",
                "runtime_sha256": hashes,
            }
        )
    )
    assert load_runtime_hashes(manifest) == hashes


def test_fixed_defaults_select_verified_runtime_and_fail_closed_if_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "fixed-runtime.json"
    hashes = {"kaggle_drm_runner.py": "a" * 64}
    manifest.write_text(json.dumps({"runtime_sha256": hashes}))
    monkeypatch.setattr(candidate, "DEFAULT_FIXED_MANIFEST_PATHS", (manifest,))

    source = candidate.build_code("fixed")
    assert "'arc2026-drm-verified-code-20260907'" in source
    assert "'kaggle_drm_runner.py': '" + "a" * 64 + "'" in source

    missing = tmp_path / "missing-runtime.json"
    monkeypatch.setattr(candidate, "DEFAULT_FIXED_MANIFEST_PATHS", (missing,))
    with pytest.raises(FileNotFoundError, match="verified fixed DRM runtime"):
        candidate.build_code("fixed")


def test_compile_probe_changes_only_drm_compile_setting() -> None:
    fixed = build_code("fixed")
    compiled = candidate.build_code("fixed", compile_enabled=True)

    assert "'DRM_COMPILE': 'false'" in fixed
    assert "'DRM_COMPILE': 'true'" in compiled
    assert fixed.replace("'DRM_COMPILE': 'false'", "'DRM_COMPILE': 'true'") == compiled


def test_cli_propagates_explicit_compile_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_write_variant(variant: str, **kwargs: object) -> tuple[Path, None]:
        calls.append((variant, kwargs))
        return tmp_path / "probe.ipynb", None

    monkeypatch.setattr(candidate, "_write_variant", fake_write_variant)

    assert candidate.main(
        [
            "--variant",
            "fixed",
            "--compile",
            "--output",
            str(tmp_path / "compiled.ipynb"),
        ]
    ) == 0
    assert calls[0][0] == "fixed"
    assert calls[0][1]["compile_enabled"] is True

    calls.clear()
    assert candidate.main(
        [
            "--variant",
            "fixed",
            "--no-compile",
            "--output",
            str(tmp_path / "fixed.ipynb"),
        ]
    ) == 0
    assert calls[0][1]["compile_enabled"] is False

    calls.clear()
    assert candidate.main(
        ["--variant", "fixed", "--output", str(tmp_path / "fixed-default.ipynb")]
    ) == 0
    assert calls[0][1]["compile_enabled"] is True

    calls.clear()
    assert candidate.main(
        ["--variant", "baseline", "--output", str(tmp_path / "baseline-default.ipynb")]
    ) == 0
    assert calls[0][1]["compile_enabled"] is False


def test_legacy_cli_delegates_without_calling_frozen_unsafe_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_write_variant(variant: str, **kwargs: object) -> tuple[Path, None]:
        calls.append((variant, kwargs))
        return tmp_path / "canonical.ipynb", None

    def fail_frozen_builder() -> str:
        raise AssertionError("legacy CLI called the obsolete visible-smoke builder")

    monkeypatch.setattr(candidate, "_write_variant", fake_write_variant)
    monkeypatch.setattr(audited, "build", fail_frozen_builder)

    assert audited.main() == 0
    assert calls == [
        (
            "fixed",
            {
                "output_dir": audited.DEST.parent,
                "runtime_code_slug": None,
                "runtime_manifest": None,
                "output": audited.DEST,
                "compile_enabled": True,
            },
        )
    ]


def test_visible_selection_is_first_12_lexicographic_and_label_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges = {
        f"task-{index:02d}": {"train": [], "test": [{"input": [[index % 10]]}]}
        for index in range(14, -1, -1)
    }
    source.write_text(json.dumps(challenges))
    monkeypatch.setenv("DRM_EVALUATION_CHALLENGES_PATH", str(source))
    env = _namespace(tmp_path, "baseline")

    target, selected, source_path = env["_freeze_eval12"]()

    assert source_path == source.resolve()
    assert list(selected) == sorted(challenges)[:12]
    assert target.name == "arc-agi_test_challenges.json"
    assert json.loads(target.read_text()) == selected
    assert not (tmp_path / "arc-agi_evaluation_solutions.json").exists()


def test_eval12_score_uses_unweighted_task_macro_and_keeps_whole_task_hits(
    tmp_path: Path,
) -> None:
    env = _namespace(tmp_path, "baseline")
    challenges = {
        "task-a": {"test": [{"input": [[0]]}, {"input": [[1]]}]},
        "task-b": {"test": [{"input": [[2]]}]},
    }
    solutions = {
        "task-a": [[[10]], [[11]]],
        "task-b": [[[12]]],
    }
    submission = {
        "task-a": [
            {"attempt_1": [[10]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[11]]},
        ],
        "task-b": [{"attempt_1": [[12]], "attempt_2": [[0]]}],
    }

    score = env["_score_eval12"](submission, solutions, challenges)

    # (1/2 + 1/1) / 2 = 0.75; exact whole-task solving is 1/2.
    assert score["attempt_1_query_hits"] == 2
    assert score["attempt_1_query_accuracy"] == pytest.approx(2 / 3)
    assert score["attempt_1_task_macro_points"] == pytest.approx(1.5)
    assert score["attempt_1_task_macro"] == pytest.approx(0.75)
    assert score["attempt_1_task_macro_percent"] == pytest.approx(75.0)
    assert score["attempt_1_whole_task_hits"] == 1
    assert score["attempt_1_whole_task_macro"] == pytest.approx(0.5)
    assert score["top_2_query_hits"] == 3
    assert score["top_2_task_macro_points"] == pytest.approx(2.0)
    assert score["top_2_task_macro"] == pytest.approx(1.0)


def _write_complete_fixture(tmp_path: Path, variant: str = "fixed") -> tuple[dict, dict]:
    env = _namespace(tmp_path, variant)
    output = Path(env["USER_CONFIG"]["DRM_OUTPUT_DIR"])
    fingerprint = "fingerprint"
    run_root = output / "cohorts" / "cohort_0000" / "runs" / fingerprint
    adapt = run_root / "adapt"
    raw = run_root / "eval" / "step_1750.json" / "evaluators" / "ARC"
    adapt.mkdir(parents=True)
    raw.mkdir(parents=True)
    (adapt / "finetune_report.json").write_text(
        json.dumps(
            {
                "deterministic_cuda": {"enabled": True, "sdpa_backend": "flash"},
                "adaptation": {
                    "optimizer_steps": 1750,
                    "checkpoint": str(adapt / "step_1750.json"),
                    "snapshots": [
                        {"checkpoint": str(adapt / "step_100.json"), "is_final": False},
                        {"checkpoint": str(adapt / "step_1750.json"), "is_final": True},
                    ],
                },
            }
        )
    )
    (adapt / "latest_checkpoint.json").write_text(
        json.dumps({"is_final": True, "ema": True, "step": 1750, "total_steps": 1750})
    )
    submission = {"a": [{"attempt_1": [[1]], "attempt_2": [[1]]}]}
    (run_root / "submission.json").write_text(json.dumps(submission))
    (raw / "submission.json").write_text(json.dumps(submission))
    Path(env["USER_CONFIG"]["DRM_SUBMISSION_PATH"]).write_text(json.dumps(submission))
    report = {
        "status": "complete",
        "ttt_deterministic_cuda": True,
        "ttt_deterministic_sdpa_backend": "flash",
        "cohort_balance": "input_order",
        "cohorts": {
            "cohort_0000": {
                "status": "complete",
                "task_ids": ["a"],
                "run_fingerprint": fingerprint,
                "adapted_checkpoint": str(adapt / "step_1750.json"),
                "nested_submission": str(raw / "submission.json"),
                "submission_repair": {"fallback_attempt_count": 0},
                "storage_cleanup": {
                    "status": "cleaned",
                    "removed_bytes": 100,
                    "retained_bytes": 10,
                },
            }
        },
    }
    return env, report


def test_audit_allows_checkpoint_cleanup_but_requires_terminal_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, report = _write_complete_fixture(tmp_path)
    monkeypatch.setenv("DRM_CLEANUP_COMPLETED_COHORTS", "true")
    monkeypatch.setenv("DRM_SUBMISSION_PATH", env["USER_CONFIG"]["DRM_SUBMISSION_PATH"])
    output = Path(env["USER_CONFIG"]["DRM_OUTPUT_DIR"])

    # The fixed runtime may remove the model file after persisting prediction,
    # report, and raw AIRV JSON.  The audit uses report metadata and basename.
    (output / "cohorts" / "cohort_0000" / "runs" / "fingerprint" / "adapt" / "step_1750.json").unlink(
        missing_ok=True
    )
    audit = env["_audit_cohorts"](output, report, ["a"])
    assert audit["passed"] is True, audit
    assert audit["cohorts"]["cohort_0000"]["checkpoint_exists_after_run"] is False
    assert audit["cleanup_reclaimed_bytes"] == 100

    report["cohorts"]["cohort_0000"]["submission_repair"]["fallback_attempt_count"] = 1
    assert env["_audit_cohorts"](output, report, ["a"])["passed"] is False


def test_nonfinite_audit_allows_only_arc_missing_structure_score_sentinel(
    tmp_path: Path,
) -> None:
    env = _namespace(tmp_path, "fixed")
    output = Path(env["USER_CONFIG"]["DRM_OUTPUT_DIR"])
    diagnostics = output / "nested" / "candidate_diagnostics.json"
    diagnostics.parent.mkdir(parents=True)
    diagnostics.write_text(
        json.dumps(
            {
                "candidate_ranking": "votes",
                "queries": [
                    {
                        "ranked_candidates": [
                            {"structure_score": float("-inf")},
                        ]
                    }
                ]
            },
            allow_nan=True,
        )
    )
    (output / "run_report.json").write_text(json.dumps({"support_aux": "none"}))

    audit = env["_audit_nonfinite"](output)

    assert audit["passed"] is True
    assert audit["json_nonfinite_values"] == []
    assert len(audit["json_allowed_structure_score_sentinels"]) == 1
    assert audit["json_nonfinite_value_count"] == 1

    # The exemption is path- and sign-specific.  A NaN in the same field and
    # a negative infinity in a training metric remain hard failures.
    diagnostics.write_text(
        json.dumps(
            {
                "candidate_ranking": "votes",
                "queries": [
                    {
                        "ranked_candidates": [
                            {"structure_score": float("nan")},
                            {"structure_score": float("inf")},
                            {"structure_score_extra": float("-inf")},
                        ]
                    }
                ],
                "training_loss": float("-inf"),
            },
            allow_nan=True,
        )
    )
    (output / "ttt.log").write_text("loss=inf\n")

    audit = env["_audit_nonfinite"](output)

    assert audit["passed"] is False
    assert audit["json_allowed_structure_score_sentinels"] == []
    assert any(path.endswith(".structure_score") for path in audit["json_nonfinite_values"])
    assert any(path.endswith(".training_loss") for path in audit["json_nonfinite_values"])
    assert audit["log_nonfinite_lines"] == [{"path": str(output / "ttt.log"), "line": 1}]

    diagnostics.write_text(
        json.dumps(
            {
                "candidate_ranking": "votes",
                "queries": [
                    {"ranked_candidates": [{"structure_score": float("-inf")}]}
                ],
            },
            allow_nan=True,
        )
    )
    (output / "run_report.json").write_text(json.dumps({"support_aux": "vicreg"}))
    audit = env["_audit_nonfinite"](output)
    assert audit["passed"] is False
    assert audit["json_allowed_structure_score_sentinels"] == []
    assert len(audit["json_nonfinite_values"]) == 1

    (output / "run_report.json").unlink()
    audit = env["_audit_nonfinite"](output)
    assert audit["passed"] is False
    assert audit["json_allowed_structure_score_sentinels"] == []
    assert len(audit["json_nonfinite_values"]) == 1

    diagnostics.write_text(
        json.dumps(
            {
                "candidate_ranking": "structure_critic",
                "queries": [
                    {"ranked_candidates": [{"structure_score": float("-inf")}]}
                ],
            },
            allow_nan=True,
        )
    )
    (output / "run_report.json").write_text(json.dumps({"support_aux": "none"}))
    audit = env["_audit_nonfinite"](output)
    assert audit["passed"] is False
    assert audit["json_allowed_structure_score_sentinels"] == []
    assert len(audit["json_nonfinite_values"]) == 1


def test_partial_visible_generation_is_not_scored_or_reported_as_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "arc-agi_evaluation_challenges.json"
    source.write_text(
        json.dumps(
            {
                f"task-{index:02d}": {"train": [], "test": [{"input": [[0]]}]}
                for index in range(12)
            }
        )
    )
    monkeypatch.setenv("DRM_EVALUATION_CHALLENGES_PATH", str(source))
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    env = _namespace(tmp_path, "baseline")
    output = Path(env["USER_CONFIG"]["DRM_OUTPUT_DIR"])

    def failed_pipeline() -> int:
        output.mkdir(parents=True)
        challenge_path = env["WORKING_ROOT"] / "eval12" / "arc-agi_test_challenges.json"
        (output / "run_report.json").write_text(
            json.dumps({"status": "partial", "challenge_path": str(challenge_path), "cohorts": {}})
        )
        Path(env["USER_CONFIG"]["DRM_SUBMISSION_PATH"]).write_text(json.dumps({}))
        return 0

    env["run_drm_pipeline"] = failed_pipeline
    with pytest.raises(RuntimeError, match="verification failed"):
        env["_run_eval12"]()
    verification = json.loads((env["WORKING_ROOT"] / "verification.json").read_text())
    assert verification["passed"] is False
    assert verification["score"]["status"] == "not_scored_incomplete_generation"
    assert verification["generation_terminal"] is True
