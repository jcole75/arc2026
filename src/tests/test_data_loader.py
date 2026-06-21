from pathlib import Path
import json

from src.modules.data_loader import load_data


def test_load_data_deterministic_sampling_uses_seed_and_sorted_order(capsys):
    data_path = Path(__file__).with_name("test_data.json")

    first = load_data(str(data_path), limit=2, random_seed=42)
    first_output = capsys.readouterr().out

    second = load_data(str(data_path), limit=2, random_seed=42)
    second_output = capsys.readouterr().out

    assert list(first.keys()) == list(second.keys())
    assert "deterministically sampled challenges" in first_output
    assert "seed=42" in first_output
    assert "deterministically sampled challenges" in second_output


def test_load_data_accepts_full_task_keys():
    data_path = Path(__file__).with_name("test_data.json")

    loaded = load_data(str(data_path), task_ids=["025d127b_0"])

    assert list(loaded.keys()) == ["025d127b_0"]


def test_load_data_base_task_id_expands_all_test_items(tmp_path):
    data_path = tmp_path / "challenges.json"
    data_path.write_text(
        json.dumps(
            {
                "multi": {
                    "train": [{"input": [[1]], "output": [[2]]}],
                    "test": [{"input": [[3]]}, {"input": [[4]]}, {"input": [[5]]}],
                },
                "single": {
                    "train": [{"input": [[6]], "output": [[7]]}],
                    "test": [{"input": [[8]]}],
                },
            }
        )
    )

    loaded = load_data(str(data_path), task_ids=["multi"])

    assert list(loaded.keys()) == ["multi_0", "multi_1", "multi_2"]
