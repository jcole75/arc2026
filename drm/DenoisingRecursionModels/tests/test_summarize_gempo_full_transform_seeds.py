import pytest

from scripts.summarize_gempo_full_transform_seeds import summarize


def _run(seed, p1, p2, covered):
    metrics = {f"pass@{k}": p2 for k in (1, 2, 5, 8)}
    metrics["pass@1"] = p1
    return {
        "status": "complete",
        "seed": seed,
        "result": {
            "checkpoint": f"step_{seed}",
            "checkpoint_sha256": str(seed).zfill(64),
            "combined": metrics,
            "arc15_hard20": metrics,
            "arc2_holdout30": metrics,
            "cell_accuracy": 0.8,
            "shape_accuracy": 0.1,
            "covered": covered,
        },
    }


def test_summary_identifies_robust_improvement_seeds():
    source = {
        "winner": {
            "combined": {"pass@1": 0.2, "pass@2": 0.25},
            "oracle_queries": 14,
            "checkpoint_sha256": "a" * 64,
        }
    }
    result = summarize(
        source,
        [_run(2, 0.24, 0.25, 14), _run(1, 0.26, 0.27, 15)],
    )
    assert [row["seed"] for row in result["rows"]] == [1, 2]
    assert result["advance_to_airv32"] == [1]
    assert result["seeds_improving_pass2"] == [1]
    assert result["seeds_improving_coverage"] == [1]
    assert result["airv8_winner_seed"] == 1
    assert result["aggregate"]["pass@2"]["mean"] == pytest.approx(0.26)


def test_summary_rejects_duplicate_seeds():
    source = {
        "winner": {
            "combined": {"pass@1": 0.2, "pass@2": 0.25},
            "oracle_queries": 14,
            "checkpoint_sha256": "a" * 64,
        }
    }
    with pytest.raises(ValueError, match="duplicate"):
        summarize(source, [_run(1, 0.2, 0.2, 14), _run(1, 0.3, 0.3, 15)])
