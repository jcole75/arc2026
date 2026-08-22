from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_dev50_short_horizon_ema.sh"


def test_short_horizon_is_exposure_normalized_and_online_loo() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "FINAL_STEP=400" in text
    assert "TTT_BATCH=64" in text
    assert "TTT_LR=6e-5" in text
    assert "EMA_RATE=0.996" in text
    assert 'augment_train=true augment_dihedral=true augment_color=true' in text
    assert "augment_translate=true" in text
    assert 'x["train_rows"]==174 and x["test_query_rows"]==70' in text
    assert 'x["query_labels_loaded_by_adaptation"] is False' in text


def test_short_horizon_compares_same_trajectory_raw_and_ema() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "training_state_step_$FINAL_STEP.pt" in text
    assert "scripts/extract_raw_ttt_checkpoint.py" in text
    assert 'r["ema"] is False' in text
    assert "torch.equal" in text
    assert "evaluate_one ema996" in text
    assert "evaluate_one raw" in text


def test_short_horizon_uses_reduced_airv8_and_cleans_large_losers() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert 'evaluators.0.pass_Ks=[1,2,5,8]' in text
    assert "EVAL_BATCH=192" in text
    assert 'rm -f "$STATE"' in text
    assert 'rm -f "$RAW"' in text and 'rm -f "$EMA"' in text
    assert "postselection_checkpoint_cleanup.json" in text
    assert '(root/"source.json").write_text' in text
    assert '"weight_variant":winner["tag"]' in text
    assert 'test -f "$RUN/SHORT_HORIZON_EMA_COMPLETE"' in text
    assert "VGRPO_VARIANCE_DIAGNOSTIC_TERMINAL" in text
