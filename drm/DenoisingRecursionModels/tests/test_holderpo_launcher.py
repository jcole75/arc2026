from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/run_gh200_w2048_holderpo_rl.sh"


def test_holderpo_launcher_is_serialized_and_compute_matched() -> None:
    text = SCRIPT.read_text()
    assert "SPATIAL_FRONTIER_SCREEN_COMPLETE" in text
    assert "RL_STEPS=50" in text
    assert "POLICY_EPOCHS=4" in text
    assert "OPTIMIZER_UPDATES=$((RL_STEPS * POLICY_EPOCHS))" in text
    assert "train_arm geometric_p0 0 0" in text
    assert "train_arm static_p2 2 2" in text
    assert "train_arm linear_p2_m2 2 -2" in text
    assert '--expected-optimizer-updates "$OPTIMIZER_UPDATES"' in text
    assert 'local arm="$1" p_start="$2" p_end="$3" out=' not in text
    assert 'local arm="$1" views="$2" checkpoint=' not in text
    assert 'local out="$RUN_ROOT/evals/$arm/airv$views" metrics=' not in text
    assert text.count('local out="$RUN_ROOT/arms/$arm"') == 2
    assert 'local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEPS"' in text
    assert 'local metrics="$out/step_$RL_STEPS/metrics.json"' in text


def test_holderpo_launcher_uses_dynamic_support_training_and_full_evaluation() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug128_seed20260808" in text
    assert 'assert train_manifest["num_aug"] == 0' in text
    assert '"dynamic_online_complete_augmentation": True' in text
    assert '"evaluation_queries": 272' in text
    assert "--augmentation-views 2" in text
    assert "--augmentation-view-mode full" in text
    assert "CUDA_SMOKE_COMPLETE" in text
    assert "--steps 1 --policy-epochs 2 --holder-p-start 2 --holder-p-end -2" in text
    assert "--prompt-batch-size 2 --group-size 2 --augmentation-views 2" in text
    assert "train/steps_per_second" in text


def test_holderpo_launcher_marks_label_informed_source_and_selection() -> None:
    text = SCRIPT.read_text()
    assert '"source_selection": "label-informed high-AIRV32-oracle diagnostic"' in text
    assert '"deployable_source_selection": False' in text
    assert '"selection_is_label_informed":True' in text
    assert '"deployable":False' in text
    assert "advance_winner_to_airv128" in text
    assert "evaluator_maximum_color_rectangle" in text
    assert "--exact-reward-mode decoded" in text


def test_holderpo_launcher_runs_matched_airv128_control_before_terminal_marker() -> None:
    text = SCRIPT.read_text()
    assert "evaluate_arm geometric_p0 128" in text
    assert 'evaluate_arm "$WINNER" 128' in text
    assert 'root / "airv128_summary.json"' in text
    assert '"status": "matched_airv128_complete"' in text
    assert 'touch "$RUN_ROOT/HOLDERPO_COMPLETE" "$RUN_ROOT/HOLDERPO_MATCHED_AIRV128_COMPLETE"' in text


def test_holderpo_launcher_audits_full_suite_ttt_lineage() -> None:
    text = SCRIPT.read_text()
    assert "tests/test_audit_ttt_eval_lineage.py" in text
    assert "scripts/audit_ttt_eval_lineage.py" in text
    assert '--training-artifact "$CONJOINT_RUN/ttt/source/finetune_report.json"' in text
    assert '--eval-data-root "$EVAL32"' in text
    assert 'ttt_eval_lineage_audit.json' in text


def test_holderpo_launcher_emits_complete_apmpo_trace_diagnostic() -> None:
    text = SCRIPT.read_text()
    assert "scripts/analyze_apmpo_holder_trace.py" in text
    assert '--output "$RUN_ROOT/apmpo_trace_diagnostic.json"' in text
    assert "'reward_source']=='decoded_exact_binary_batch_mean'" in text
    assert "set(payload['arms'])=={'geometric_p0','static_p2','linear_p2_m2'}" in text
    assert "row['complete'] and row['rows']==50" in text
