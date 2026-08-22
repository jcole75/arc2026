from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_strict_exact_grpo_replication.sh"


def test_decoded_exact_replication_is_matched_and_serialized() -> None:
    text = SCRIPT.read_text()
    assert "GPU_EVALUATIONS_COMPLETE" in text
    assert "ARMS=(legacy_content_only decoded_exact)" in text
    assert '--exact-reward-mode "$mode"' in text
    assert "known_confound=exact reward and dimension geometry semantics both differ" in text
    assert "'causal_exact_only_comparison':False" in text
    assert "DECODED_EXACT_GRPO_REPLICATION_COMPLETE" in text


def test_strict_exact_replication_uses_established_grpo_budget() -> None:
    text = SCRIPT.read_text()
    assert "STEPS=125" in text and "MILESTONES=(25 125)" in text
    assert "--prompt-batch-size 8" in text
    assert "--group-size 4 --augmentation-views 2" in text
    assert "--optimizer adamw --learning-rate 1e-6 --sft-coef 0.25" in text
    assert "--position-coef 1 --entropy-coef 0.001" in text
    assert "--gradient-boundaries 4" in text


def test_strict_exact_replication_gates_formal_arms_on_real_cuda_views() -> None:
    text = SCRIPT.read_text()
    assert "tests/test_train_drm_rl_views.py" in text
    assert "inspect.signature(augment_arc_batch)" in text
    assert "CUDA_SMOKE_COMPLETE" in text
    assert "decoded_exact_replication_cuda_smoke" in text
    assert "--prompt-batch-size 2" in text
    assert text.index("CUDA_SMOKE_COMPLETE") < text.index("train_arm()")


def test_strict_exact_replication_runs_full_suite_without_label_selection() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "assert len(q)==272" in text
    assert "selection=none; every arm and milestone reported" in text
    gpu_loop = 'for arm in "${ARMS[@]}"; do\n  for step in "${MILESTONES[@]}"; do evaluate_one'
    assert gpu_loop in text
    assert "DECODED_EXACT_GPU_EVALUATIONS_COMPLETE" in text
    assert text.index(gpu_loop) < text.index("# CPU-only paired analysis")


def test_strict_exact_replication_summarizes_verifier_contamination() -> None:
    text = SCRIPT.read_text()
    assert "training_telemetry_means" in text
    assert "rl/content_exact_without_shape" in text
    assert "rl/strict_exact" in text
    assert "rl/decoded_exact" in text
    assert "rl/invalid_fraction" in text
    assert "rl/exact_all_wrong_group_fraction" in text
    assert "historical_content_exact_bonus" in text
    assert "legacy_spatial_reward_term" in text
    assert "strict_spatial_reward_term" in text
    assert "arc15_pass@{k}" in text and "arc2_pass@{k}" in text
    assert "query_exact_count@{k}" in text
    assert "mean_correct_vote_count" in text
    assert "audit_rl_exact_reward_provenance.py" in text
    assert "exact_reward_provenance_after_replication.json" in text
    assert "counts.get('decoded',0)>=1" in text


def test_strict_exact_replication_fails_closed_on_ttt_airv_cohort_drift() -> None:
    text = SCRIPT.read_text()
    assert "tests/test_audit_ttt_eval_lineage.py" in text
    assert "scripts/audit_ttt_eval_lineage.py" in text
    assert '--training-artifact "$SOURCE_DIR/finetune_report.json"' in text
    assert '--eval-data-root "$EVAL_DATA"' in text
    assert 'ttt_eval_lineage_audit.json' in text
    assert text.index("scripts/audit_ttt_eval_lineage.py") < text.index(
        "CUDA_SMOKE_COMPLETE"
    )
