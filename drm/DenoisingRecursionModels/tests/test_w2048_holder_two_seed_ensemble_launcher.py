from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "scripts/run_w2048_holder_two_seed_ensemble_when_complete.sh"
)


def test_two_seed_ensemble_waits_for_both_mandatory_evaluations() -> None:
    text = SCRIPT.read_text()
    assert "HOLDER_STATIC_REPLICATION_TERMINAL" in text
    assert "evals/static_p2/airv128/step_50" in text
    assert "eval_airv128/step_50" in text
    assert "candidate_diagnostics.json" in text


def test_two_seed_ensemble_is_label_blind_and_materialized() -> None:
    text = SCRIPT.read_text()
    assert "materialize_arc_topk_ensemble.py" in text
    assert "holder/original_seed820081" in text
    assert "holder/replication_seed820181" in text
    assert "--source-top-k 2 --output-k 2" in text
    assert "correctness opens only after every ranking is fixed" in text
    assert 'report["task_count"] == 220 and report["query_count"] == 272' in text


def test_two_seed_ensemble_reports_paired_uncertainty_against_each_seed() -> None:
    text = SCRIPT.read_text()
    assert "compare_materialized_arc_ensemble.py" in text
    assert "for baseline in original replication" in text
    assert "--pass-k 2 --samples 100000" in text
    assert "HOLDER_TWO_SEED_ENSEMBLE_COMPLETE" in text
