from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_dispo_c0125_dose_replication.sh"


def test_dose_replication_is_serialized_and_reduced_suite_only() -> None:
    text = LAUNCHER.read_text()
    assert "DISPO_C0125_SEED_REPLICATION_TERMINAL" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "EVAL_STEPS=(25 50 100 200)" in text
    assert "--steps 200" in text
    assert "--checkpoint-interval 25" in text
    assert "--checkpoint-keep 8" in text
    assert "pass_Ks=[1,2,5,8]" in text
    assert "AIRV-128" not in text
    assert "100000" not in text


def test_dose_replication_changes_seed_not_recipe() -> None:
    text = LAUNCHER.read_text()
    assert "RL_SEED=820233" in text
    assert "EVAL_SEED=20260810" in text
    assert "--fixed-state-step-coef 0.125" in text
    assert "--fixed-state-branches 2" in text
    assert "--fixed-state-late-power 4" in text
    assert "--reinforce-action-score exact_augmented" in text
    assert "--reinforce-token-normalization boundary_mean" in text
    assert "--prompt-batch-size 8 --group-size 4 --augmentation-views 2" in text
    assert "--learning-rate 1e-6 --sft-coef 0.25" in text


def test_dose_replication_audits_and_cleans_payloads() -> None:
    text = LAUNCHER.read_text()
    assert "validate_short_horizon_ttt_source.py" in text
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert 'assert len(q)==70' in text
    assert 'Counter(r["task_group"] for r in q)' in text
    assert "checkpoint_cleanup.json" in text
    assert "hashlib.sha256" in text
    assert "training_state_step_*.pt" in text


def test_dose_replication_uses_one_trajectory_not_four_training_runs() -> None:
    text = LAUNCHER.read_text()
    assert text.count('"$PY" -u train_drm_rl.py') == 1
    assert 'for step in "${EVAL_STEPS[@]}"' in text
    assert '"protocol":"one independent seed trajectory; checkpoints 25/50/100/200"' in text
