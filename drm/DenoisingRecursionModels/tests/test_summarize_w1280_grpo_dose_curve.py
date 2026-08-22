import json
from pathlib import Path

from scripts.summarize_w1280_grpo_dose_curve import summarize


def _write_run(root: Path, source_seed: int, result: tuple[float, float]) -> None:
    (root / "eval_airv8/step_50/evaluators/ARC").mkdir(parents=True)
    (root / "arm").mkdir()
    (root / "arm/step_50").write_bytes(f"seed-{source_seed}".encode())
    (root / "summary.json").write_text(
        json.dumps(
            {
                "source_seed": source_seed,
                "rl_seed": 10 + source_seed,
                "settings": {"steps": 50},
                "source": {
                    "combined": {"pass@1": 0.1, "pass@2": 0.2, "pass@5": 0.3, "pass@8": 0.4},
                    "covered": 2,
                },
            }
        )
    )
    metrics = {
        "metrics": {
            "ARC/pass@1": result[0],
            "ARC/pass@2": result[1],
            "ARC/pass@5": 0.3,
            "ARC/pass@8": 0.4,
            "all": {"accuracy": 0.8, "shape_accuracy": 0.25},
        }
    }
    (root / "eval_airv8/step_50/metrics.json").write_text(json.dumps(metrics))
    (root / "eval_airv8/step_50/evaluators/ARC/candidate_diagnostics.json").write_text(
        json.dumps({"queries": [{"correct_rank": 1}, {"correct_rank": None}]})
    )


def test_summarize_replicated_dose_curve(tmp_path: Path) -> None:
    roots = [tmp_path / "seed0", tmp_path / "seed1"]
    _write_run(roots[0], 0, (0.12, 0.23))
    _write_run(roots[1], 1, (0.11, 0.19))

    result = summarize(roots, [50])

    assert result["status"] == "complete"
    assert [run["source_seed"] for run in result["runs"]] == [0, 1]
    assert result["runs"][0]["rows"][0]["delta_vs_source"]["pass@2"] == 0.03
    assert result["runs"][1]["rows"][0]["covered"] == 1
    assert len(result["runs"][0]["rows"][0]["checkpoint_sha256"]) == 64
