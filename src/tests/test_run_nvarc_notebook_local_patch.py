from __future__ import annotations

import contextlib
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_module() -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    path = scripts / "run_nvarc_notebook_local.py"
    spec = importlib.util.spec_from_file_location("run_nvarc_notebook_local", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_arc_loader_patch_accepts_current_safe_shuffle(tmp_path: Path) -> None:
    path = tmp_path / "arc_loader.py"
    source = (
        '            sep = "-" if len(p) and p.max() > 9 else ""\n'
        '            new_key = f"{key}.ex" + sep.join(map(str, p.tolist()))\n'
    )
    path.write_text(source)
    MODULE._patch_local_arc_loader(path)
    assert path.read_text() == source


def test_arc_loader_patch_repairs_legacy_empty_permutation_bug(tmp_path: Path) -> None:
    path = tmp_path / "arc_loader.py"
    path.write_text(
        "            new_key = f'{key}.ex' + "
        "('-' if (p.max()>9) else '').join(map(str, p.tolist()))\n"
    )
    MODULE._patch_local_arc_loader(path)
    assert "if len(p) == 0" in path.read_text()


def test_modern_settings_binding_changes_only_runtime_paths(tmp_path: Path) -> None:
    class Settings:
        MODEL_PATH = "old-model"
        OUTPUT_DIR = "old-output"
        TEST_CHALLENGES_PATH = "old-test"
        EVALUATION_CHALLENGES_PATH = "old-eval"
        EVAL_ONLY_KEYS = None
        NUM_GPUS = 4
        RUN_LOCAL_BENCHMARK = True
        TRAIN_AUG_PERMUTE_N = 4
        INFERENCE_AUG_PERMUTE_N = 2
        KGMON_RESCORING_MODE = "both"

    settings = Settings()
    data = tmp_path / "challenge.json"
    output = tmp_path / "outputs"
    MODULE._bind_modern_settings(
        settings,
        model_path=str(tmp_path / "model"),
        data_path=data,
        inference_dir=output,
        selected_keys=["a", "b"],
    )
    assert str((tmp_path / "model").resolve()) == settings.MODEL_PATH
    assert str(output.resolve()) == settings.OUTPUT_DIR
    assert str(data.resolve()) == settings.TEST_CHALLENGES_PATH
    assert str(data.resolve()) == settings.EVALUATION_CHALLENGES_PATH
    assert settings.EVAL_ONLY_KEYS == ["a", "b"]
    assert settings.NUM_GPUS == 1
    assert settings.RUN_LOCAL_BENCHMARK is False
    assert settings.TRAIN_AUG_PERMUTE_N == 4
    assert settings.INFERENCE_AUG_PERMUTE_N == 2
    assert settings.KGMON_RESCORING_MODE == "both"


def test_training_augmentation_override_contract() -> None:
    class Settings:
        TRAIN_AUG_PERMUTE_N = 4
        TRAIN_AUG_EXACT_COUNT = 64

    settings = Settings()
    MODULE._apply_training_augmentation_override(settings, 2)
    assert settings.TRAIN_AUG_PERMUTE_N == 2
    assert settings.TRAIN_AUG_EXACT_COUNT is None


def test_modern_runtime_guard_removes_only_unsupported_compat_key_and_records_errors() -> None:
    @dataclass
    class TrainingArgs:
        bf16: bool = True

    class Solver:
        UnslothTrainingArguments = TrainingArgs

        @staticmethod
        def make_train_args():
            return {"bf16": True, "half_precision_backend": "cpu_amp", "no_cuda": False}

        @staticmethod
        def process_group(*args, **kwargs):
            raise TypeError("boom")

    adjustments, errors = MODULE._install_modern_runtime_guards(Solver)
    assert Solver.make_train_args() == {"bf16": True}
    assert adjustments == [
        {
            "key": "half_precision_backend",
            "removed_value": "cpu_amp",
            "reason": "unsupported by local TrainingArgs runtime",
        },
        {
            "key": "no_cuda",
            "removed_value": False,
            "reason": "unsupported by local TrainingArgs runtime",
        },
    ]
    with contextlib.suppress(TypeError):
        Solver.process_group(group_keys=("a",))
    assert errors[0]["group_keys"] == "('a',)"
    assert errors[0]["exception_type"] == "TypeError"
