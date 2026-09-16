from scripts.analyze_opencode_multi_test_first_opportunity_20260915 import wave_summary


def task(test_count, size=1):
    grid = [[0] * size]
    return {
        "train": [{"input": grid, "output": grid}],
        "test": [{"input": grid} for _ in range(test_count)],
    }


def test_wave_summary_counts_visible_opportunity_without_outputs():
    challenges = {"single": task(1), "double": task(2), "triple": task(3, 2)}
    summary = wave_summary(["double", "triple"], challenges)
    assert summary["task_count"] == 2
    assert summary["multi_test_task_count"] == 2
    assert summary["test_output_opportunities"] == 5
    assert summary["visible_grid_cells"] == 14
