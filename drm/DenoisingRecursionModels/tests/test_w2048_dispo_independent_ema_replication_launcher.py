from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "run_gh200_w2048_dispo_independent_ema_replication.sh"


def test_independent_replication_is_not_claimed_as_exact_reconstruction():
    text = SCRIPT.read_text()
    assert "independent TTT replicate" in text
    assert "did not reproduce" in text
    assert "SOURCE_SHA=6d38d9ae" in text
    assert "b1bdd125" not in text


def test_replication_uses_reduced_matched_cohort_and_own_source_control():
    text = SCRIPT.read_text()
    assert "arc15_hard20_arc2_holdout30_aug0" in text
    assert "arc15_hard20_arc2_holdout30_aug8" in text
    assert 'SOURCE_OUT="$RUN/evals/independent_ema_source/airv8"' in text
    assert '"own_source_vs_rl:$SOURCE_DIAG:$RL_DIAG"' in text
    assert 'len(q)==70' in text


def test_replication_keeps_the_proven_dispo_recipe_fixed():
    text = SCRIPT.read_text()
    for flag in (
        "--steps 100",
        "--reinforce-action-score exact_augmented",
        "--fixed-state-step-coef 0.125",
        "--augmentation-view-mode full",
        "--optimizer adamw",
        "--learning-rate 1e-6",
        "--seed \"$RL_SEED\"",
    ):
        assert flag in text


def test_replication_waits_for_row_factorial_and_cleans_recovery_states():
    text = SCRIPT.read_text()
    assert "REDUCED_ROW_EXACT_FACTORIAL_TERMINAL" in text
    assert "REDUCED_ROW_EXACT_FACTORIAL_COMPLETE" in text
    assert "training_state_step_*.pt" in text
    assert "DISPO_INDEPENDENT_EMA_REPLICATION_COMPLETE" in text


def test_relocated_source_carries_lineage_evidence_before_cuda():
    text = SCRIPT.read_text()
    assert 'SOURCE_REPORT_IMPORT="$FAILED_RECON/recreated_ema/finetune_report.json"' in text
    assert 'SOURCE_REPORT="$RUN/source/finetune_report.json"' in text
    assert 'ln "$SOURCE_REPORT_IMPORT" "$SOURCE_REPORT"' in text
    audit = text.index('--training-artifact "$SOURCE_REPORT"')
    cuda_wait = text.index('waiting for predecessor CUDA context')
    training = text.index('"$PY" -u train_drm_rl.py')
    assert audit < cuda_wait < training
