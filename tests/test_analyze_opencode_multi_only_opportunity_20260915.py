from scripts.analyze_opencode_multi_test_first_opportunity_20260915 import wave_summary


def test_wave_summary_counts_outputs_and_visible_cells():
    tasks = {
        "a": {
            "train": [{"input": [[1, 2]], "output": [[3], [4]]}],
            "test": [{"input": [[1]]}, {"input": [[2, 3]]}],
        },
        "b": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[4]]}],
        },
    }
    result = wave_summary(["a", "b"], tasks)
    assert result["task_count"] == 2
    assert result["multi_test_task_count"] == 1
    assert result["test_output_opportunities"] == 3
    assert result["visible_grid_cells"] == 10
