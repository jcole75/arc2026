from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_monotonic_duel_screen.sh"


def test_monotonic_duel_screen_is_zero_update_and_support_only() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "adaptive_support_leave_one_out_dev50_aug0_seed20260811" in text
    assert 'x["pseudo_task_count"]==174' in text
    assert 'x["contains_query_labels"] is False' in text
    assert 'x["held_pair_excluded_from_context"] is True' in text
    assert "validate_online_ttt_source.py" in text
    assert "ttt/source/step_6250" not in text
    assert "--minimum-examples 100000" in text
    assert "train_drm_rl.py" not in text and "finetune_checkpoint.py" not in text
    assert "optimizer_updates=0" in text


def test_monotonic_duel_screen_compares_matched_decoder_policies() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "for arm in random revocable_confidence monotonic_confidence monotonic_margin" in text
    assert 'arch.diffusion_inference_confidence_masking="$confidence"' in text
    assert 'arch.diffusion_inference_monotonic_rule="$monotonic"' in text
    assert '"evaluators.0.pass_Ks=[1]"' in text
    assert 'm["all"]["accuracy"]' in text
    assert 'm["all"]["shape_accuracy"]' in text


def test_monotonic_duel_screen_gates_likelihood_work_and_cleans_cache() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "inference_quality_preserved" in text
    assert "at most one exact loss" in text
    assert "duel_likelihood_computed=false" in text
    assert 'rm -rf "$RUN/torchinductor_cache"' in text
    assert "MONOTONIC_DUEL_SCREEN_TERMINAL" in text
