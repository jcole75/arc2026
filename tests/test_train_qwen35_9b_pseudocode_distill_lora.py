import pytest

from scripts.train_qwen35_9b_pseudocode_distill_lora import encode_rows, load_rows


class TinyTokenizer:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(char) for char in text]}


def _row(task_id="12345678"):
    return {
        "schema": "qwen-pseudocode-code-distill-corpus-v1",
        "task_id": task_id,
        "messages": [
            {"role": "user", "content": "solve"},
            {"role": "assistant", "content": "PSEUDOCODE\ncopy\n\nPYTHON\n```python\ndef transform(grid): return grid\n```"},
        ],
        "verification": {
            "all_exact": True,
            "query_outputs_present_in_sandbox": False,
        },
    }


def test_load_rows_rejects_nonexact_trajectory(tmp_path):
    row = _row()
    row["verification"]["all_exact"] = False
    path = tmp_path / "bad.jsonl"
    path.write_text(__import__("json").dumps(row) + "\n")
    with pytest.raises(ValueError, match="verified trajectory contract"):
        load_rows(path)


def test_encoding_masks_prompt_and_keeps_assistant_loss():
    examples, stats = encode_rows(TinyTokenizer(), [_row()], 10000)
    assert stats == {"rows": 1, "kept": 1, "skipped_long": 0}
    example = examples[0]
    boundary = next(index for index, label in enumerate(example.labels) if label != -100)
    assert all(label == -100 for label in example.labels[:boundary])
    assert example.labels[boundary:] == example.input_ids[boundary:]


def test_load_rows_accepts_verified_reasoning_trajectory(tmp_path):
    row = _row()
    row["schema"] = "qwen-reasoning-pseudocode-code-distill-corpus-v2"
    row["messages"][1]["content"] = (
        "<think>\nCompare the objects.\n</think>\n\n" + row["messages"][1]["content"]
    )
    path = tmp_path / "reasoning.jsonl"
    path.write_text(__import__("json").dumps(row) + "\n")
    assert load_rows(path) == [row]
