from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_gempo_reduced_dev50.sh"


def test_w2048_gempo_reduced_dev50_scope_is_bounded() -> None:
    text = SCRIPT.read_text()
    assert "adaptive_support_leave_one_out_dev50_aug0_seed20260811" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "total_groups\"]==174" in text
    assert "len(q)==70" in text
    assert "AIRV-8" in text
    assert "100000" not in text and "fullsuite" not in text.lower()


def test_w2048_gempo_reduced_dev50_has_matched_arms_and_geometry_gate() -> None:
    text = SCRIPT.read_text()
    assert "formal_arms=WD1-group, GeMPO-Linear, GeMPO-Neg" in text
    assert "train_arm wd1_group wd1" in text
    assert "train_arm gempo_linear gempo" in text
    assert "train_arm gempo_neg gempo" in text
    assert "t05_m01:0.5:-0.1" in text
    assert "t1_m01:1.0:-0.1" in text
    assert "t2_m01:2.0:-0.1" in text
    assert "mean_negative_fraction" in text
    assert "lowest mean then maximum preclip gradient" in text
    assert 'gempo_floor_gate_$tag' in text
    assert '$floor' not in text
    assert "--sft-coef 0 --position-coef 0 --entropy-coef 0" in text


def test_w2048_gempo_reduced_dev50_preserves_source_and_cleans_losers() -> None:
    text = SCRIPT.read_text()
    assert "validate_short_horizon_ttt_source.py" in text
    assert "echo \"$SOURCE_SHA  $SOURCE\" | sha256sum -c -" in text
    assert 'if row["tag"] in {"ttt_source",selected["tag"]}: continue' in text
    assert "checkpoint_cleanup.json" in text
