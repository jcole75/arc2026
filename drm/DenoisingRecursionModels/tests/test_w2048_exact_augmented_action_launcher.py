from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_exact_augmented_action_rl.sh"


def test_exact_action_launcher_is_matched_and_fail_closed() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "training_arms=(normalized exact_augmented)" in text
    assert "--policy-epochs 1" in text
    assert "--reinforce-token-normalization boundary_mean" in text
    assert "--gradient-boundary-selection uniform" in text
    assert "--position-coef 1 --entropy-coef 0" in text
    assert "--exact-augmented-action-scale 0.0011111111111111111" in text
    assert "--expected-optimizer-updates \"$RL_STEPS\"" in text
    assert 'x["reinforce_action_score"]==sys.argv[2]' in text


def test_exact_action_launcher_adds_paper_matched_dispo_arm() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'INCLUDE_DISPO="${DRM_INCLUDE_DISPO:-1}"' in text
    assert "training_arms+=(exact_augmented_dispo)" in text
    assert "--fixed-state-step-coef 0.5" in text
    assert "--fixed-state-branches 2" in text
    assert "--fixed-state-late-power 4" in text
    assert "fixed_state or online_complete_group_padding" in text
    assert 'x["fixed_state_step_coef"]==0.5' in text
    assert 'x["fixed_state_branches"]==2' in text
    assert 'x["fixed_state_late_power"]==4' in text
    assert 'x["fixed_state_source"]=="https://arxiv.org/abs/2602.06462"' in text
    assert 'x["fixed_state_gradient_scope"]=="only_cells_masked_in_selected_state"' in text
    assert "dispo_summary.json" in text
    assert '"training_diagnostics":training_diagnostics' in text
    assert '"rl/fixed_state_active"' in text
    assert '"rl/fixed_state_action_count"' in text
    assert '"dispo_improves":advance' in text
    assert "DISPO_AIRV8_COMPLETE" in text


def test_exact_action_launcher_uses_bounded_suite_and_gated_airv32() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    for budget in (0, 8, 32):
        assert f"arc15_hard20_arc2_holdout30_aug{budget}_seed20260810" in text
    assert "validate_online_ttt_source.py" in text
    assert "validate_short_horizon_ttt_source.py" in text
    assert 'SOURCE_CONTRACT="${DRM_SOURCE_CONTRACT:-online_ema999}"' in text
    assert "short_horizon)" in text
    assert "--maximum-examples 27000" in text
    assert 'ONLINE_TTT_RECORD="${DRM_ONLINE_TTT_RECORD:-$ONLINE_TTT_RUN/source.json}"' in text
    assert "tests/test_train_drm_rl_views.py" in text
    assert "implementation_parity.json" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert 'cohort_lineage_audit.json' in text
    assert "exact-action model lineage drift" in text
    assert '"models/recursive_reasoning/rm.py"' in text
    assert "online_complete_group_padding" in text
    assert "ttt/source/step_6250" not in text
    assert 'MINIMUM_TTT_EXAMPLES="${DRM_MINIMUM_TTT_EXAMPLES:-100000}"' in text
    assert '--minimum-examples "$MINIMUM_TTT_EXAMPLES"' in text
    assert 'MAX_AIRV="${DRM_MAX_AIRV:-32}"' in text
    assert 'if test "$MAX_AIRV" = 32' in text
    assert "hard100" not in text and "full120" not in text and "aug128" not in text
    assert 'assert len(q)==70' in text
    assert '"advance_to_airv32":advance' in text
    assert 'e["pass@2"]>n["pass@2"]' in text
    assert 'm["all"]["accuracy"]' in text
    assert 'm["all/accuracy"]' not in text
    assert "EXACT_ACTION_RL_TERMINAL" in text


def test_exact_action_launcher_runs_real_cuda_smoke_and_cleans_recovery() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "EXACT_CUDA_SMOKE_COMPLETE" in text
    assert 'rows[0]["rl/exact_augmented_action_scoring"]==1' in text
    assert 'float(rows[0]["train/grad_norm"])>0' in text
    assert 'delta <= 1e-3' in text
    assert "exact_replay_audit.json" in text
    assert 'max(deltas) <= 1e-3' in text
    assert "not full-trajectory marginal likelihood" in text
    assert 'rm -f "$SMOKE/step_1"' in text
    assert "training_state_step_*.pt' -delete" in text


def test_dispo_arm_has_production_batch_cuda_smoke() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'DISPO_SMOKE="$RUN/dispo_cuda_smoke"' in text
    assert "DISPO_CUDA_SMOKE_COMPLETE" in text
    assert 'dispo_smoke_args=("${common_args[@]}")' in text
    assert "--fixed-state-step-coef 0.5" in text
    assert 'r["rl/fixed_state_ratio"]' in text
    assert 'r["rl/fixed_state_action_count"]' in text
    assert 'float(r["rl/fixed_state_action_count"])>0' in text
    assert 'abs(float(r["rl/fixed_state_ratio"])-1) <= 1e-3' in text
    assert 'float(r["rl/fixed_state_log_ratio_abs_max"]) <= 1e-3' in text
    assert 'rm -f "$DISPO_SMOKE/step_1"' in text


def test_exact_action_runtime_guard_allows_dispo_as_the_only_added_credit() -> None:
    trainer = (ROOT / "train_drm_rl.py").read_text(encoding="utf-8")
    start = trainer.index('if reinforce_action_score == "exact_augmented" and (')
    end = trainer.index("total_selected_token_actions", start)
    runtime_guard = trainer[start:end]
    assert "fixed_state_step_coef" not in runtime_guard
    assert "token_exact_coef" in runtime_guard
    assert "trajectory_delta_coef" in runtime_guard
