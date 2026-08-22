from pathlib import Path


LAUNCHER = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_gh200_w2048_rl_clean_tail_full_confirmation.sh"
)
HANDOFF_MONITOR = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "monitor_w2048_fullconfirm_gpu_handoff.sh"
)


def test_full_confirmation_has_fixed_four_arm_contract() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    for arm in (
        "topd_transfer_1e6_step25",
        "dopsd_symmetric_jsd_step125",
        "clean_tail05",
        "clean_tail20",
    ):
        assert arm in text
    assert "ARMS=(topd_transfer_1e6_step25" in text
    assert "all four treatments reported" in text
    assert "full_suite_query_label_selection=false" in text
    assert "later_airv128_trigger=false" in text


def test_full_confirmation_uses_requested_complete_suite() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "'arc15_hard100':{'tasks':100" in text
    assert "'arc2_full120':{'tasks':120" in text
    assert "assert len(queries)==272" in text
    assert "'arc15_hard100':100,'arc2_full120':172" in text
    assert '"evaluators.0.pass_Ks=[1,2,5,10,32]"' in text


def test_full_confirmation_is_resumable_and_serialized() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "SPATIAL_FRONTIER_SCREEN_COMPLETE" in text
    assert "flock -n 9" in text
    assert "metrics_valid" in text
    assert "refusing to overwrite invalid metrics" in text
    assert "actual=audit['actual']" in text
    assert "actual['masked_cell_fraction']==0.0" in text
    assert "RL_CLEAN_TAIL_FULL_CONFIRMATION_COMPLETE" in text


def test_each_treatment_has_the_correct_causal_control() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert text.count("input_denoising_lite_no_aux/airv32") >= 2
    assert text.count("input_denoising_lite_annealed_aux/airv32") >= 2
    assert "delta_vs_control" in text
    assert "compare_arc_candidate_ranks.py" in text
    assert "--paired-samples 100000" in text
    assert "arc15_pass@{k}" in text
    assert "arc2_pass@{k}" in text
    assert "query_exact_count@{k}" in text
    assert "mean_correct_vote_count" in text


def test_cpu_bootstraps_are_deferred_until_after_gpu_evaluations() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    evaluations = 'for arm in "${ARMS[@]}"; do evaluate_arm "$arm"; done'
    assert evaluations in text
    assert text.index(evaluations) < text.index(
        "# Keep the GH200 continuously occupied"
    )
    assert text.index(evaluations) < text.index(
        'touch "$RUN_ROOT/GPU_EVALUATIONS_COMPLETE"'
    )
    assert text.index(evaluations) < text.index("--paired-samples 100000")


def test_recovery_monitor_releases_only_after_all_metrics_validate() -> None:
    text = HANDOFF_MONITOR.read_text(encoding="utf-8")
    for arm in (
        "topd_transfer_1e6_step25",
        "dopsd_symmetric_jsd_step125",
        "clean_tail05",
        "clean_tail20",
    ):
        assert arm in text
    assert "assert len(q)==272" in text
    assert "'arc15_hard100':100,'arc2_full120':172" in text
    assert 'touch "$RUN_ROOT/GPU_EVALUATIONS_COMPLETE"' in text
