from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_module() -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    path = scripts / "run_arc2_stateful_successive_reveal_screen_v2.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()
TASK = {
    "train": [
        {"input": [[1]], "output": [[2]]},
        {"input": [[3]], "output": [[4]]},
        {"input": [[5]], "output": [[6]]},
    ],
    "test": [{"input": [[7]]}],
}


def test_initial_message_hides_probe_output_and_later_pair() -> None:
    text, probe_index = MODULE._initial_user_message(TASK, (0,))
    assert probe_index == 1
    assert '"input":[[3]]' in text
    assert '"output":[[4]]' not in text
    assert '"input":[[5]]' not in text
    assert '"input":[[7]]' in text


def test_delta_reveals_only_completed_probe_and_next_input() -> None:
    text = MODULE._delta_user_message(TASK, 1, 2)
    assert '"true_output":[[4]]' in text
    assert '"input":[[5]]' in text
    assert '"output":[[6]]' not in text
    assert '"input":[[1]]' not in text


def test_final_delta_contains_no_test_or_unrevealed_data() -> None:
    text = MODULE._delta_user_message(TASK, 2, None)
    assert '"true_output":[[6]]' in text
    assert '"next_probe":null' in text
    assert '"input":[[7]]' not in text
