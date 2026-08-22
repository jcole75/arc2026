from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/run_gh200_w2048_mosc_fullsuite.sh"


def test_mosc_formal_waits_for_smoke_and_uses_full_support_cohort() -> None:
    text = SCRIPT.read_text()
    assert "MOSC_CUDA_SMOKE_COMPLETE" in text
    assert 'smoke["status"] == "pass"' in text
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert '"support_rows": 758' in text
    assert '"queries_used_for_training": 0' in text
    assert "9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9" in text


def test_mosc_formal_selects_safe_prompt_batch_on_the_actual_objective() -> None:
    text = SCRIPT.read_text()
    assert "for batch in 2 4 8" in text
    assert "--mosc-mixed-context" in text
    assert 'MEMORY_CAP_GIB="${DRM_MEMORY_CAP_GIB:-86}"' in text
    assert 'row["train/max_cuda_memory_reserved_gib"]' in text
    assert 'r["peak_reserved_gib"] <= cap' in text
    assert 'max(eligible, key=lambda r: (r["steps_per_second"]' in text
    assert "BATCH_SCREEN_COMPLETE" in text


def test_mosc_formal_arms_are_matched_and_finish_with_clean_full_output() -> None:
    text = SCRIPT.read_text()
    assert "RL_STEPS=125" in text
    assert "RL_SEED=820191" in text
    assert "--policy-epochs 1" in text
    assert "--group-size 4" in text
    assert "--augmentation-views 2" in text
    assert "--position-coef 0" in text
    assert "run_arm reveal --mosc-reveal-context" in text
    assert "run_arm mixed --mosc-reveal-context --mosc-mixed-context" in text
    assert "run_arm zero_reveal --no-mosc-reveal-context" in text
    assert '"final_clean_full_fraction": 0.2' in text
    assert "collections.Counter(stages) == {0: 25, 1: 25, 2: 25, 3: 25, 4: 25}" in text
    assert 'metadata["mosc_mixed_context"] is expected_mixed' in text
    assert "--objective reinforce" in text


def test_mosc_formal_uses_nested_all_arm_airv_funnel() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard100_arc2_full120_nestedv1_aug16_seed20260808" in text
    assert "arc15_hard100_arc2_full120_nestedv1_aug32_seed20260808" in text
    assert "arc15_hard100_arc2_full120_nestedv1_aug128_seed20260808" in text
    assert 'manifest["augmentation_rng_mode"] == "per_puzzle_v1"' in text
    assert 'audit[str(budget)]["nested_prefix_groups"] == 220' in text
    assert 'for arm in reveal mixed zero_reveal; do evaluate_arm "$arm" 16; done' in text
    assert 'for arm in reveal mixed zero_reveal; do evaluate_arm "$arm" 32; done' in text
    assert 'for arm in reveal mixed zero_reveal; do evaluate_arm "$arm" 128; done' in text
    assert '"arc15_hard100": 100, "arc2_full120": 172' in text
    assert '"advance_all_arms_to_airv32": advance' in text
    assert 'r["pass@2"] > control["pass@2"]' in text
    assert 'r["pass@32"] > control["pass@32"]' in text
    assert '"selection_uses_query_labels": True' in text
    assert "MOSC_FORMAL_TERMINAL" in text


def test_mosc_formal_uses_online_logging_and_paired_analysis() -> None:
    text = SCRIPT.read_text()
    assert "WANDB_MODE=online" in text
    assert "--wandb-project ARC-2026-DRM-RL" in text
    assert "compare_arc_candidate_ranks.py" in text
    assert "--paired-samples 100000" in text
