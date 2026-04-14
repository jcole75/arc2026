from pathlib import Path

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
