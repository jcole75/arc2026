from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_dev50_short_ttt_exposure_curve.sh"


def test_short_ttt_curve_uses_only_the_reduced_dev50_suite() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "ARC-1.5 hard20 plus ARC-2 holdout30" in text
    assert 'x["train_rows"]==174 and x["test_query_rows"]==70' in text
    assert 'assert len(q)==70' in text
    assert "hard100" not in text and "full120" not in text
    assert "aug32" not in text and "AIRV-32" not in text


def test_short_ttt_curve_reconstructs_early_part_of_the_same_protocol() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "SNAPSHOT_STEPS=(50 100 200 400 800)" in text
    assert "FINAL_STEP=800" in text
    assert "--online-steps \"$FINAL_STEP\"" in text
    assert "--ema-snapshot-steps 50 100 200 400" in text
    assert 'TTT_LR="${DRM_TTT_LR:-1e-4}"' in text
    assert 'global_batch_size="$TTT_BATCH" optimizer=adam_atan2 lr="$TTT_LR"' in text
    assert "--ema-rate 0.999" in text
    assert "lr_warmup_steps=0" in text
    assert "augment_train=true" in text
    assert "augment_dihedral=true" in text
    assert "augment_color=true" in text
    assert "augment_translate=true" in text
    assert 'a["support_complete_puzzles"] is True' in text
    assert 'row["invocation_effective_examples"]' in text
    assert '"mean_augmented_presentations_per_support_row":examples/174' in text
    assert '1.0-0.999**step' in text
    assert "repo_w2048_pmpo_20260811" in text
    assert "implementation_parity.json" in text
    assert 'assert a==b, f"implementation drift from 102k TTT source: {name}"' in text
    assert "finetune implementation differs beyond snapshot exposure reporting" in text


def test_short_ttt_curve_reuses_label_free_capacity_and_compares_102k() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "batch_selection.json" in text
    assert 'capacity["selection_uses_labels"] is False' in text
    assert 'capacity["selected_batch"]==64' in text
    assert "prior_102k" in text
    assert "pretrain_ttt0" in text
    assert '"best_new_short":best_new_short' in text
    assert 'best_new_short_source.json' in text
    assert '"selection_uses_query_labels":True' in text
    assert 'r["arc2_holdout30"]["pass@2"]' in text
    assert '"protocol":"pretraining_no_ttt"' in text
    assert 'record=dict(prior)' in text
    assert 'the current curve\'s LR did not create this reference checkpoint' in text


def test_short_ttt_curve_cleans_nonwinning_models_after_metrics() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" in text
    assert "TTT_EXPOSURE_CURVE_TERMINAL" in text
    assert "training_state_step_*.pt" in text
    assert 'rm -f "$CHECKPOINTS/latest_checkpoint.json"' in text
    assert 'test "$candidate" = "$SHORT_WINNER_CHECKPOINT" || rm -f "$candidate"' in text
    assert text.index('summary.json").write_text') < text.index(
        'WINNER_CHECKPOINT="$($PY'
    )


def test_finetune_reports_effective_exposure_at_each_ema_snapshot() -> None:
    source = (ROOT / "finetune_checkpoint.py").read_text(encoding="utf-8")
    assert source.count(
        '"invocation_effective_examples": invocation_effective_examples'
    ) >= 3


def test_pretrain_config_exposes_online_ttt_fields_used_by_finetune() -> None:
    source = (ROOT / "pretrain.py").read_text(encoding="utf-8")
    assert "online_train_steps: Optional[int] = None" in source
    assert "support_complete_puzzles: bool = False" in source
