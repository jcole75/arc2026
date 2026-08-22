from __future__ import annotations

from pathlib import Path


def test_dpr_launcher_is_support_only_and_serialized() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_denoising_process_reward_diagnostic.sh"
    ).read_text(encoding="utf-8")

    assert "EARLY_STEP_FOCUS_RL_COMPLETE" in launcher
    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in launcher
    assert "input_denoising_lite_annealed_aux" in launcher
    assert "source_selection_uses_query_labels" in launcher
    assert "--max-prompts 94" in launcher
    assert "--prompt-group-quotas arc15_hard100=47,arc2_full120=47" in launcher
    assert "--max-prompts-per-task 1" in launcher
    assert "prompt_group_counts" in launcher
    assert "--augmentation-views 2" in launcher
    assert "--group-size 4" in launcher
    assert "--suffix-branches 3" in launcher
    assert "query_labels_loaded" in launcher
    assert "optimizer_updates" in launcher
    assert "DENOISING_PROCESS_REWARD_DIAGNOSTIC_COMPLETE" in launcher


def test_dpr_training_launcher_is_matched_gated_and_full_suite() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_dpr_rl.sh"
    ).read_text(encoding="utf-8")

    assert "promote_matched_training_arm" in launcher
    assert "DPR_RL_SKIPPED" in launcher
    assert "DPR_RL_TERMINAL" in launcher
    assert "scalar_control" in launcher
    assert "scalar_plus_dpr" in launcher
    assert "--denoising-process-reward-coef 1.0" in launcher
    assert "--denoising-process-branches 3" in launcher
    assert "I[A_exact-mean(A_exact)>0]" in launcher
    assert "--gradient-boundary-selection random_uniform_all" in launcher
    assert "arc15_hard100" in launcher
    assert "arc2_full120" in launcher
    assert "--paired-samples 10000" in launcher
    assert "query-label-free practical annealed-conjoint source" in launcher


def test_denoising_progress_waits_for_dpr_terminal_arm() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_denoising_progress_rl.sh"
    ).read_text(encoding="utf-8")

    assert "DENOISING_PROCESS_REWARD_DIAGNOSTIC_COMPLETE" in launcher
    assert "DPR_RL_TERMINAL" in launcher
    assert "DPS_FULLSUITE_TERMINAL" in launcher


def test_current_source_dps_is_matched_and_uses_full_suites() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint_dps_fullsuite.sh"
    ).read_text(encoding="utf-8")

    assert "DPR_RL_TERMINAL" in launcher
    assert "input_denoising_lite_annealed_aux" in launcher
    assert "source_selection_uses_query_labels" in launcher
    assert "arc15_hard100_arc2_full120_aug0" in launcher
    assert "arc15_hard100_arc2_full120_aug32" in launcher
    assert "--optimizer adamw" in launcher
    assert "--steps \"$RL_STEP\"" in launcher
    assert "--denoising-progress-coef 0.1" in launcher
    assert "checkpoint_selection=none" in launcher
    assert "airv128_gate_is_query_label_informed_screen" in launcher
