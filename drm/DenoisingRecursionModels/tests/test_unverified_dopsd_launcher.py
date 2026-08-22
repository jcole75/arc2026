from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_unverified_dopsd_diagnostic.sh"


def test_launcher_is_serialized_and_fail_closed() -> None:
    text = SCRIPT.read_text()
    assert "SELF_AWARE_SCHEDULER_RL_COMPLETE" in text
    assert "UNVERIFIED_DOPSD_COMPLETE" in text
    assert "while nvidia-smi" in text


def test_launcher_uses_matched_unverified_dopsd_protocol() -> None:
    text = SCRIPT.read_text()
    assert "--token-objective dopsd" in text
    assert "VERIFIERS=(exact cell_validity none)" in text
    assert '--dopsd-verifier "$verifier"' in text
    assert "--exact-reward-mode decoded" in text
    assert "--dopsd-jsd-beta 0.5" in text
    assert "--steps \"$STEPS\"" in text
    assert "--prompt-batch-size 16 --group-size 1" in text
    assert "--augmentation-views 1" in text
    assert "--optimizer adamw --learning-rate 1e-6" in text
    assert "--checkpoint-interval 25" in text
    assert "evaluator_maximum_color_rectangle" in text
    assert "audit_dopsd_verifier_arm.py" in text


def test_launcher_reports_all_milestones_on_fixed_dev50() -> None:
    text = SCRIPT.read_text()
    assert "MILESTONES=(25 75 125)" in text
    assert "arc15_hard20_arc2_holdout30_aug32_seed20260810" in text
    assert "evaluators.0.pass_Ks=[1,2,5,10,32]" in text
    assert 'evaluate_one "$verifier" "$step"' in text


def test_launcher_confirms_every_terminal_arm_on_full_suite_without_selection() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "FULL_EVAL_CONFIG=" in text
    assert 'for verifier in "${VERIFIERS[@]}"; do evaluate_full_one "$verifier"; done' in text
    assert "step=125" in text
    assert "FULL_GPU_EVALUATIONS_COMPLETE" in text
    assert "every prespecified terminal arm evaluated" in text
    assert "assert len(q)==272" in text
    assert "'arc15_hard100':100,'arc2_full120':172" in text
    assert "tests/test_audit_ttt_eval_lineage.py" in text
    assert "ttt_eval_lineage_audit.json" in text


def test_launcher_does_not_expand_output_before_local_assignment() -> None:
    text = SCRIPT.read_text()
    assert 'local out="$RUN_ROOT/evals/$verifier/airv32"\n  local metrics="$out/step_$step/metrics.json"' in text
    assert 'local out="$RUN_ROOT/evals/$verifier/airv32" metrics=' not in text
