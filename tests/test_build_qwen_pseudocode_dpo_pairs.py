from scripts.build_qwen_pseudocode_dpo_pairs import extract_python, training_verification


def test_extract_python_prefers_last_fenced_program():
    value = "draft\n```python\ndef transform(grid): return []\n```\nfinal\n```python\ndef transform(grid): return grid\n```"
    assert extract_python(value) == "def transform(grid): return grid"


def test_training_verification_uses_only_demonstrations(monkeypatch):
    seen = {}

    def execute(source, *, inputs, timeout_seconds):
        seen["inputs"] = inputs
        return {"ok": True, "outputs": [[[0]], [[9]]]}

    monkeypatch.setattr("scripts.build_qwen_pseudocode_dpo_pairs.execute_canonical_solver", execute)
    task = {
        "train": [
            {"input": [[1]], "output": [[0]]},
            {"input": [[2]], "output": [[0]]},
        ],
        "test": [{"input": [[3]], "output": [[7]]}],
    }
    result = training_verification("def transform(grid): return grid", task, 1)
    assert seen["inputs"] == [[[1]], [[2]]]
    assert result["query_labels_used"] is False
    assert result["execution_ok"] is True
    assert result["all_training_exact"] is False
    assert result["exact_training_pairs"] == 1
