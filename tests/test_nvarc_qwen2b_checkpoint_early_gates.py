from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "scripts/run_gh200_nvarc_qwen2b_checkpoint_early_gates.sh").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT / "scripts"))
from verify_nvarc_qwen2b_checkpoint_early_gate import stop_decision  # noqa: E402


def test_checkpoint_gates_cover_only_seen_task_retention() -> None:
    assert "GATE_STEPS=(500 1000 2000)" in SCRIPT
    assert "pretraining_seen_task_pair_holdout10_s500_audit2000" in SCRIPT
    assert "RETENTION_CHALLENGES" in SCRIPT
    assert "MECHANISM_CHALLENGES" not in SCRIPT
    assert "--views 32" in SCRIPT and "--steps 0" in SCRIPT
    assert "excluded_holdout30_policy" in SCRIPT


def test_gate_is_prediction_first_and_conservatively_fail_closed() -> None:
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in SCRIPT
    assert SCRIPT.count('touch \"${gate}/FRONTIER_COMPLETE\"') == 1
    assert 'touch \"${mechanism}/FRONTIER_COMPLETE\"' not in SCRIPT
    assert SCRIPT.count("exact_gap>=2 and cell_gap>=0.10") == 1
    assert SCRIPT.count("cell_gap>=0.20") == 1
    assert 'touch \"${gate}/GATE_STOPPED\"' in SCRIPT


def test_pause_targets_owned_service_and_resume_uses_existing_recipe() -> None:
    assert "owned trainer count drift" in SCRIPT
    assert 'systemctl stop \"${TRAIN_SERVICE}\"' in SCRIPT
    assert 'systemd-run --unit=\"${TRAIN_SERVICE%.service}\"' in SCRIPT
    assert "owned transient trainer unit did not unload" in SCRIPT
    assert "for attempt in $(seq 1 30)" in SCRIPT
    assert 'verify_checkpoint \"${factor_checkpoint}\" \"${step}\" true' in SCRIPT
    assert 'verify_checkpoint \"${noid_checkpoint}\" \"${step}\" false' in SCRIPT
    assert 'latest=json.load(open(p.parent/\'latest_checkpoint.json\'))' in SCRIPT
    assert "assert int(latest['step']) == expected" in SCRIPT
    assert 'bash -n "${NEXT_RUNNER}"' in SCRIPT
    assert '"${PYTHON}" -m py_compile "${NEXT_LONG_VERIFIER}"' in SCRIPT
    assert 'mv -f "${NEXT_RUNNER}" "${RUNNER}"' in SCRIPT
    assert 'mv -f "${NEXT_LONG_VERIFIER}" "${LONG_VERIFIER}"' in SCRIPT


def test_stop_rule_requires_a_severe_regression() -> None:
    def score(exact: int, cell: float) -> dict[str, float | int]:
        return {"exact_task_count": exact, "macro_best_attempt_cell_accuracy": cell}

    assert stop_decision(score(5, 0.70), score(3, 0.59))[0]
    assert stop_decision(score(5, 0.80), score(5, 0.59))[0]
    assert not stop_decision(score(5, 0.70), score(4, 0.59))[0]
    assert not stop_decision(score(5, 0.70), score(3, 0.61))[0]


def test_verifier_enforces_holdout_exclusion() -> None:
    verifier = (ROOT / "scripts/verify_nvarc_qwen2b_checkpoint_early_gate.py").read_text(encoding="utf-8")
    assert "excluded_holdout30_policy" in verifier
    assert '\"excluded_holdout30_used\": False' in verifier
    assert '"nonzero_rows"' in verifier
    assert '"conditioning_sha256"' in verifier
    assert '"heldout_exact_pair_selected_through_audit"' in verifier
    assert '"support_examples_consumed"' in verifier
    assert 'panel_verification.get("sampled_pair_count_replayed") == 256000' in verifier
