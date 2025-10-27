from __future__ import annotations

import sys
from pathlib import Path

import pytest

try:
    from src.modules.config.grid_search import expand_model_configurations
except ModuleNotFoundError:  # pragma: no cover - fallback when root not on PYTHONPATH
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.config.grid_search import expand_model_configurations


def test_expand_model_configurations_with_zip_groups():
    settings = {
        "modelA": {
            "training": {
                "learning_rate": [1e-5, 2e-5],
                "lora": {
                    "_grid_zip_groups": [["r", "alpha"]],
                    "r": [8, 16],
                    "alpha": [16, 32],
                },
            }
        }
    }

    combos = expand_model_configurations(settings)
    # Two zipped pairs × two learning rates = 4 combinations
    assert len(combos) == 4

    observed = {tuple(sorted(combo["parameters_used"].items())) for combo in combos}
    expected = {
        tuple(
            sorted(
                {
                    "training.learning_rate": 1e-05,
                    "training.lora.r": 8,
                    "training.lora.alpha": 16,
                }.items()
            )
        ),
        tuple(
            sorted(
                {
                    "training.learning_rate": 1e-05,
                    "training.lora.r": 16,
                    "training.lora.alpha": 32,
                }.items()
            )
        ),
        tuple(
            sorted(
                {
                    "training.learning_rate": 2e-05,
                    "training.lora.r": 8,
                    "training.lora.alpha": 16,
                }.items()
            )
        ),
        tuple(
            sorted(
                {
                    "training.learning_rate": 2e-05,
                    "training.lora.r": 16,
                    "training.lora.alpha": 32,
                }.items()
            )
        ),
    }
    assert observed == expected

    for combo in combos:
        assert "_grid_zip_groups" not in str(combo["model_settings"])


def test_expand_model_configurations_with_dotted_zip_paths():
    settings = {
        "modelA": {
            "_grid_zip_groups": [["training.lr", "training.weight_decay"]],
            "training": {
                "lr": [1e-5, 3e-5],
                "weight_decay": [0.01, 0.02],
            },
        }
    }

    combos = expand_model_configurations(settings)
    assert len(combos) == 2
    observed = {tuple(sorted(combo["parameters_used"].items())) for combo in combos}
    expected = {
        tuple(
            sorted(
                {
                    "training.lr": 1e-05,
                    "training.weight_decay": 0.01,
                }.items()
            )
        ),
        tuple(
            sorted(
                {
                    "training.lr": 3e-05,
                    "training.weight_decay": 0.02,
                }.items()
            )
        ),
    }
    assert observed == expected
    for combo in combos:
        assert "_grid_zip_groups" not in str(combo["model_settings"])


def test_format_run_title_placeholders():
    mod = pytest.importorskip("src.main_implicit_grid_search")
    _format_run_title = getattr(mod, "_format_run_title")
    template = "Sweep {combo_id} repeat {repeat_number}/{repeat_count}"
    meta = {
        'combo_id': 7,
        'base_combo_id': 3,
        'repeat_index': 1,
        'repeat_number': 2,
        'repeat_count': 4,
        'run_index': 12,
    }
    assert _format_run_title(template, meta) == "Sweep 7 repeat 2/4"
    # Unknown placeholders should survive unchanged
    assert _format_run_title("Test {unknown}", meta) == "Test {unknown}"


def test_detect_lists_excludes_control_fields():
    settings = {
        "modelA": {
            "training": {
                "mini_lr_grid": {
                    "enabled": True,
                    "metric": ["loss_train_min", "loss_train_final"],
                    "metrics": ["loss_train_min", "loss_train_final"],
                },
                "power_sampling": {
                    "enabled": True,
                    "targets": ["ttt", "inference"],
                },
            }
        }
    }

    combos = expand_model_configurations(settings)
    assert len(combos) == 1
    assert combos[0]["parameters_used"] == {}
