import json
from pathlib import Path

import pytest

from scripts.select_coverage_first_source import select_coverage_first_source


def _write_eval(
    root: Path,
    name: str,
    *,
    pass_max: float,
    pass_two: float,
    ranks: list[int | None],
    seed: int = 7,
) -> Path:
    step = root / name / "step_5"
    diagnostics = step / "evaluators" / "ARC"
    diagnostics.mkdir(parents=True)
    metrics_path = step / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "checkpoint": f"/checkpoints/{name}",
                "step": 5,
                "benchmark": {"parameter_noise": {"seed": seed}},
                "metrics": {
                    "ARC/arc/pass@1": 0.1,
                    "ARC/arc/pass@2": pass_two,
                    "ARC/arc/pass@5": 0.2,
                    "ARC/arc/pass@10": 0.3,
                    "ARC/arc/pass@32": pass_max,
                    "all": {"accuracy": 0.8},
                },
            }
        ),
        encoding="utf-8",
    )
    (diagnostics / "candidate_diagnostics.json").write_text(
        json.dumps(
            {
                "pass_Ks": [1, 2, 5, 10, 32],
                "queries": [
                    {
                        "task_group": "arc",
                        "task_name": f"task_{index}",
                        "query_index": 0,
                        "correct_rank": rank,
                    }
                    for index, rank in enumerate(ranks)
                ],
            }
        ),
        encoding="utf-8",
    )
    return metrics_path


def test_coverage_precedes_rank_and_pass_two(tmp_path: Path) -> None:
    lower_coverage = _write_eval(
        tmp_path, "lower", pass_max=0.3, pass_two=0.3, ranks=[1, 1]
    )
    higher_coverage = _write_eval(
        tmp_path, "higher", pass_max=0.4, pass_two=0.1, ranks=[5, 5]
    )

    result = select_coverage_first_source(
        [lower_coverage, higher_coverage], task_group="arc", max_k=32
    )

    assert result["winner"]["checkpoint"] == "/checkpoints/higher"
    assert result["query_count"] == 2
    assert result["recorded_eval_seed"] == 7
    assert result["selection_uses_query_labels"] is True
    assert result["deployable_selection"] is False


def test_mean_rank_then_pass_two_break_coverage_ties(tmp_path: Path) -> None:
    worse_rank = _write_eval(
        tmp_path, "worse_rank", pass_max=0.4, pass_two=0.4, ranks=[1, 5]
    )
    better_rank = _write_eval(
        tmp_path, "better_rank", pass_max=0.4, pass_two=0.1, ranks=[1, 2]
    )
    result = select_coverage_first_source(
        [worse_rank, better_rank], task_group="arc", max_k=32
    )
    assert result["winner"]["checkpoint"] == "/checkpoints/better_rank"


def test_selector_rejects_different_query_cohorts(tmp_path: Path) -> None:
    first = _write_eval(tmp_path, "first", pass_max=0.4, pass_two=0.2, ranks=[1, 2])
    second = _write_eval(tmp_path, "second", pass_max=0.4, pass_two=0.2, ranks=[1])
    with pytest.raises(ValueError, match="same query cohort"):
        select_coverage_first_source([first, second], task_group="arc", max_k=32)


def test_selector_rejects_different_recorded_seeds(tmp_path: Path) -> None:
    first = _write_eval(tmp_path, "first", pass_max=0.4, pass_two=0.2, ranks=[1], seed=7)
    second = _write_eval(tmp_path, "second", pass_max=0.4, pass_two=0.2, ranks=[1], seed=8)
    with pytest.raises(ValueError, match="different recorded seeds"):
        select_coverage_first_source([first, second], task_group="arc", max_k=32)


def test_selector_rank_and_cohort_are_restricted_to_requested_group(
    tmp_path: Path,
) -> None:
    first = _write_eval(
        tmp_path, "first", pass_max=0.4, pass_two=0.2, ranks=[1, 5]
    )
    second = _write_eval(
        tmp_path, "second", pass_max=0.4, pass_two=0.2, ranks=[2, 2]
    )
    for path, other_rank in ((first, 1), (second, 100)):
        diagnostics_path = path.parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
        payload = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        payload["queries"].append(
            {
                "task_group": "other",
                "task_name": "shared_name",
                "query_index": 0,
                "correct_rank": other_rank,
            }
        )
        diagnostics_path.write_text(json.dumps(payload), encoding="utf-8")

    result = select_coverage_first_source(
        [first, second], task_group="arc", max_k=32
    )

    assert result["winner"]["checkpoint"] == "/checkpoints/second"
    assert result["query_count"] == 2
    assert result["winner"]["mean_correct_rank_covered_only"] == 2.0


@pytest.mark.parametrize(
    "launcher_name",
    (
        "run_gh200_w2048_row_aligned_grpo.sh",
        "run_gh200_w2048_tree_tmpo_rl.sh",
    ),
)
def test_coverage_selected_launchers_fail_closed_on_label_provenance(
    launcher_name: str,
) -> None:
    launcher = (
        Path(__file__).resolve().parents[1] / "scripts" / launcher_name
    ).read_text(encoding="utf-8")
    assert "selection_uses_query_labels" in launcher
    assert "deployable_selection" in launcher
    assert "source_selection_uses_query_labels=true" in launcher
    assert "source_selection_deployable=false" in launcher
