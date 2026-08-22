from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_holderpo_two_stage.sh"


def test_two_stage_launcher_preserves_matched_holder_workload() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "--holder-p-start 2 --holder-p-end 0" in text
    assert "--holder-p-schedule two_stage --holder-p-switch-fraction 0.5" in text
    assert "--steps \"$RL_STEPS\" --policy-epochs \"$POLICY_EPOCHS\"" in text
    assert "--prompt-batch-size 8 --group-size 4 --augmentation-views 2" in text
    assert "--optimizer adamw --learning-rate 1e-6 --sft-coef 0.25" in text
    assert "--exact-reward-mode decoded" in text
    assert "dynamic_online_complete_augmentations=true" in text


def test_two_stage_launcher_uses_correct_full_suite_and_gate() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug128_seed20260808" in text
    assert "CONJOINT_50K_FULL_EVAL_COMPLETE" in text
    assert "HOLDER_TWO_STAGE_TERMINAL" in text
    assert 't["combined_pass@2"]>g["combined_pass@2"]' in text
    assert 't["combined_pass@32"]>=g["combined_pass@32"]' in text
    assert 't["oracle_queries"]>g["oracle_queries"]' in text
    assert "audit_holder_static_replication_terminal.py" in text
    assert "HOLDER_STATIC_REPLICATION_VALIDATED" in text
    assert 'REPLICATION_MARKER="${DRM_REPLICATION_MARKER:-$REPLICATION_RUN/HOLDER_STATIC_REPLICATION_TERMINAL}"' in text
    assert "waiting for static Holder replication terminal" in text
    assert text.index('test -f "$REPLICATION_MARKER"') < text.index(
        '"$PY" "$ROOT/scripts/audit_holder_static_replication_terminal.py"'
    )
    assert "CUDA_SMOKE_CHECKPOINT_CLEANED" in text
    assert 'rm -f "$RUN_ROOT/cuda_smoke/step_2"' in text
    assert 'Path(x["checkpoint"])==checkpoint' in text
    assert 'assert len(q)==272 and len({r["task_name"] for r in q})==220' in text
    assert "refusing invalid existing two-stage Holder metrics" in text


def test_pmpo_waits_for_matched_replication_then_odd_waits_for_pmpo() -> None:
    pmpo = (ROOT / "scripts" / "run_gh200_w2048_pmpo_rl.sh").read_text(
        encoding="utf-8"
    )
    odd = (
        ROOT / "scripts" / "run_gh200_w2048_odd_rollout_frontier.sh"
    ).read_text(encoding="utf-8")
    assert "HOLDER_GEOMETRIC_REPLICATION_TERMINAL" in pmpo
    assert "validate_online_ttt_source.py" in pmpo
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in pmpo
    assert "ttt/source/step_6250" not in pmpo
    assert "PMPO_TERMINAL" in odd
    assert "CONJOINT_50K_FULL_EVAL_COMPLETE" not in odd
