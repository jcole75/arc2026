from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_gempo_linear_dose_curve.sh"


def test_dose_curve_is_continuous_and_reduced() -> None:
    text = SCRIPT.read_text()
    assert "MILESTONES=(25 50 100)" in text
    assert "--steps 100" in text and "--checkpoint-interval 25" in text
    assert "adaptive_support_leave_one_out_dev50_aug0_seed20260811" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "fullsuite" not in text.lower() and "AIRV-8" in text


def test_dose_curve_freezes_selected_gempo_recipe() -> None:
    text = SCRIPT.read_text()
    assert "--token-objective gempo --gempo-temperature 2 --gempo-negative-floor 0" in text
    assert "--prompt-batch-size 16 --group-size 4" in text
    assert "--optimizer adamw --learning-rate 1e-6" in text
    assert "seed in {820240,820241}" in text
    assert "compare_arc_candidate_ranks.py" in text
