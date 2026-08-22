from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_reduced_row_exact_c0125_followup.sh"


def test_followup_is_one_arm_reduced_dev50_and_serialized() -> None:
    text = LAUNCHER.read_text()
    assert "DISPO_INDEPENDENT_EMA_REPLICATION_TERMINAL" in text
    assert "DISPO_INDEPENDENT_EMA_REPLICATION_COMPLETE" in text
    assert "REDUCED_ROW_EXACT_FACTORIAL_COMPLETE" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "--row-exact-coef 0.125" in text
    assert "--steps 100" in text
    assert "RL_SEED=820234" in text
    assert "full120" not in text and "hard100" not in text
    assert "100000" == re.search(r"--paired-samples (\d+)", text).group(1)


def test_followup_reuses_control_and_cleans_a_loser() -> None:
    text = LAUNCHER.read_text()
    assert "row_aligned_scalar/airv8/step_100" in text
    assert "scalar_vs_exact0125_paired_rank.json" in text
    assert '"selection":"combined p2, p8, cell, p1"' in text
    assert 'winner["arm"]!=t["arm"]' in text
    assert "ck.unlink()" in text


def test_followup_embedded_python_compiles() -> None:
    text = LAUNCHER.read_text()
    blocks = re.findall(r"<<'(?P<tag>PY_[A-Z_]+)'\n(?P<body>.*?)\n(?P=tag)", text, re.S)
    assert len(blocks) == 3
    for tag, body in blocks:
        compile(body, tag, "exec")
