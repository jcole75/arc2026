import random

from src.main_implicit_grid_search import _seed_runtime_from_env


def test_seed_runtime_from_env_repeats_python_rng(monkeypatch):
    monkeypatch.setenv("ARC_INFERENCE_SEED", "515151")
    assert _seed_runtime_from_env() == 515151
    first = random.random()
    assert _seed_runtime_from_env() == 515151
    assert random.random() == first


def test_seed_runtime_from_env_is_optional(monkeypatch):
    monkeypatch.delenv("ARC_INFERENCE_SEED", raising=False)
    assert _seed_runtime_from_env() is None
