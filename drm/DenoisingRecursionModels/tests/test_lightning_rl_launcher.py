from pathlib import Path


def test_lightning_rl_launcher_is_matched_and_waits_for_factorial() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_gh200_w2048_lightning_decoupled_rl.sh"
    ).read_text(encoding="utf-8")

    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in launcher
    assert "query-label-free; both prespecified sources always retained" in launcher
    assert "--steps \"$RL_STEP\"" in launcher
    assert "RL_STEP=125" in launcher
    assert "--optimizer adamw" in launcher
    assert "--learning-rate 1e-6" in launcher
    assert "--prompt-batch-size 8" in launcher
    assert "--group-size 4" in launcher
    assert "--augmentation-views 2" in launcher
    assert "--lightning-decoupled-rewards" in launcher
    assert "--lightning-nll-coef 0.1" in launcher
    assert "--sft-coef 0.25" in launcher
    assert "dynamic_group_filtering=false" in launcher
    assert "query_labels_loaded_by_adaptation" in launcher
    assert "audit['train_rows']==758" in launcher
    assert launcher.count("analyze_conjoint_rl_interaction.py") == 2
    assert "lightning_vs_no_rl.json" in launcher
    assert "lightning_vs_conventional_rl.json" in launcher
    assert "LIGHTNING_DECOUPLED_RL_COMPLETE" in launcher
