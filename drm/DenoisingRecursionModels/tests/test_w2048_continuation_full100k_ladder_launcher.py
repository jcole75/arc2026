from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "scripts"
    / "run_gh200_w2048_continuation_full100k_ladder.sh"
)


def test_full100k_ladder_preserves_historical_ttt_contract() -> None:
    text = SCRIPT.read_text()
    for required in (
        "TTT_BATCH=16",
        "TTT_STEPS=6250",
        "TTT_LR=3e-5",
        "TTT_WARMUP=400",
        "EMA_RATE=0.99",
        "TTT_SEED=0",
        "EVAL_SEED=20260808",
        "--ema-snapshot-steps 1563 3125 4688 6250",
        '--online-steps "$TTT_STEPS"',
        "seed=\"$TTT_SEED\"",
        "arch.input_denoising_anneal_start_fraction=0.5",
        "arch.input_denoising_anneal_end_fraction=0.9",
        "arch.diffusion_inference_confidence_masking=false",
    ):
        assert required in text
    assert "TTT_BATCH=64" not in text
    assert "TTT_LR=6e-5" not in text
    assert "lr_warmup_steps=0" not in text
    assert '--adapt-epochs "$TTT_STEPS"' not in text
    assert 'a["online_train_steps"]==6250' in text
    assert 'a["support_complete_puzzles"] is True' in text


def test_full100k_ladder_covers_all_requested_lineages() -> None:
    text = SCRIPT.read_text()
    for arm in (
        "source_1600",
        "ordinary_1650",
        "conjoint_1650",
        "ordinary_1675",
        "conjoint_1675",
        "ordinary_1700",
        "conjoint_1700",
    ):
        assert arm in text
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug8_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "query_labels_loaded_by_ttt" in text
    assert "WANDB_RUN_GROUP=\"$WANDB_GROUP\"" in text
    assert "WANDB_RUN_REVISION=corrected_online_v2" in text
    assert "20260813-${WANDB_RUN_REVISION}" in text
    assert "NEW_ARMS=(source_1600 ordinary_1650 conjoint_1650 ordinary_1675 conjoint_1675 ordinary_1700 conjoint_1700)" in text
    assert "HISTORICAL=" not in text
