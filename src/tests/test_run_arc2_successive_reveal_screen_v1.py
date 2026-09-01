from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_module() -> ModuleType:
    scripts = Path(__file__).parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    path = scripts / "run_arc2_successive_reveal_screen_v1.py"
    spec = importlib.util.spec_from_file_location("run_arc2_successive_reveal_screen_v1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()
TASK = {
    "train": [
        {"input": [[1]], "output": [[2]]},
        {"input": [[3, 3]], "output": [[4, 4]]},
    ],
    "test": [{"input": [[5]]}],
}


def test_successive_prompt_hides_probe_and_test_outputs() -> None:
    prompt, probe_index = MODULE.successive_prompt(TASK, (0,))
    assert probe_index == 1
    assert '"input":[[3,3]]' in prompt
    assert '"output":[[4,4]]' not in prompt
    assert '"test":[{"input":[[5]]}]' in prompt


def test_parse_successive_completion_extracts_prediction_and_code() -> None:
    content = (
        'PROBE_OUTPUT_JSON=[[4,4]]\n---PYTHON---\n'
        '```python\ndef transform(grid):\n    return grid\n```'
    )
    code, prediction, reason = MODULE.parse_successive_completion(content, 1)
    assert prediction == [[4, 4]]
    assert code == "def transform(grid):\n    return grid\n"
    assert reason == "outer_fence_removed"


def test_full_prompt_contains_only_visible_task_fields() -> None:
    prompt = MODULE.full_prompt(TASK)
    assert '"train"' in prompt
    assert '"test":[{"input":[[5]]}]' in prompt
    assert "PROBE_OUTPUT_JSON" not in prompt
