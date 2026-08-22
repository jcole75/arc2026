from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_decoded_geometry_content_control.sh"


def test_control_is_serialized_before_path_critic() -> None:
    text = SCRIPT.read_text()
    assert "DECODED_EXACT_GPU_EVALUATIONS_COMPLETE" in text
    assert "GEOMETRY_MATCHED_CONTROL_GPU_EVALUATIONS_COMPLETE" in text
    assert "PATH_CRITIC_CALIBRATION_COMPLETE" not in text
    assert "while ! test -f \"$WAIT_MARKER\"" in text


def test_control_matches_decoded_training_contract_except_exact_mode() -> None:
    text = SCRIPT.read_text()
    assert "STEPS=125" in text and "MILESTONES=(25 125)" in text
    assert "--exact-reward-mode content_only" in text
    assert "--prompt-batch-size 8" in text
    assert "--group-size 4 --augmentation-views 2" in text
    assert "--optimizer adamw --learning-rate 1e-6 --sft-coef 0.25" in text
    assert "--position-coef 1 --entropy-coef 0.001" in text
    assert "--gradient-boundaries 4" in text
    assert "seed=$TRAIN_SEED" in text


def test_control_proves_geometry_semantics_before_cuda() -> None:
    text = SCRIPT.read_text()
    assert "geometry_semantics_probe.json" in text
    assert "matched_step1_geometry_confound_audit.json" in text
    assert "matched step-1 candidates have different dimension reward semantics" in text
    assert "content_metrics['dimensions']" in text
    assert "decoded_metrics['dimensions']" in text
    assert "content_metrics['cell_accuracy']" in text
    assert "content_metrics['invalid_fraction']" in text
    assert "CUDA_SMOKE_COMPLETE" in text
    assert text.index("geometry_semantics_probe.json") < text.index(
        "CUDA_SMOKE_COMPLETE"
    )


def test_control_evaluates_both_milestones_on_complete_suite() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "assert len(queries)==272" in text
    assert "'arc15_hard100':100,'arc2_full120':172" in text
    assert 'for step in "${MILESTONES[@]}"; do evaluate_one "$step"; done' in text
    assert "selection=none" in text


def test_control_compares_fresh_content_with_existing_decoded_arm() -> None:
    text = SCRIPT.read_text()
    assert "decoded_exact_grpo_replication_20260811" in text
    assert "fresh_content_only" in text
    assert "f'decoded_exact_step{step}'" in text
    assert "compare_arc_candidate_ranks.py" in text
    assert "GEOMETRY_MATCHED_CONTENT_CONTROL_COMPLETE" in text
