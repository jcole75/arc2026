from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w2048_gempo_linear_seed_replication.sh"


def test_replication_is_same_reduced_protocol_except_seed() -> None:
    text = SCRIPT.read_text()
    assert "adaptive_support_leave_one_out_dev50_aug0_seed20260811" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "--steps 50" in text and "--prompt-batch-size 16 --group-size 4" in text
    assert "--token-objective gempo" in text
    assert "--gempo-temperature 2 --gempo-negative-floor 0" in text
    assert '--seed "$SEED"' in text
    assert "fullsuite" not in text.lower() and "AIRV-8" in text


def test_replication_requires_parent_and_records_paired_behavior() -> None:
    text = SCRIPT.read_text()
    assert "GEMPO_REDUCED_DEV50_TERMINAL" in text
    assert 'x["winner"]["tag"]=="gempo_linear"' in text
    assert "compare_arc_candidate_ranks.py" in text
    assert "source_vs_replication_paired_rank.json" in text
    assert "checkpoint_sha256" in text
