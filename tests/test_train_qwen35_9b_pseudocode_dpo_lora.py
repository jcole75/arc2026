import pytest

from scripts.train_qwen35_9b_pseudocode_dpo_lora import load_rows, tokenize_sequence


class Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode())}


def test_tokenize_sequence_masks_prompt_boundary_by_count():
    row = tokenize_sequence(Tokenizer(), "TASK_JSON={}", "PSEUDOCODE\nx\n\nPYTHON\n```python\ndef transform(grid): return grid\n```", 1000)
    assert row.prompt_tokens > 0
    assert len(row.input_ids) > row.prompt_tokens


def test_load_rows_rejects_training_exact_negative(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"schema":"qwen-pseudocode-code-dpo-pairs-v1","task_id":"a","prompt":"p","chosen":"c","rejected":"r","chosen_verification":{"all_exact":true},"rejected_verification":{"execution_ok":true,"all_training_exact":true,"query_labels_used":false}}\n' * 5)
    with pytest.raises(ValueError):
        load_rows(path)
