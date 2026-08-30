from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_qwen38_light_ttt_airv",
    ROOT / "scripts" / "run_qwen38_light_ttt_airv.py",
)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class FakeTokenizer:
    eos_token = "<eos>"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "\n".join(row["content"] for row in messages) + "\nassistant:"

    def __call__(self, text, **_kwargs):
        return {"input_ids": list(range(len(text.split())))}


class OldJinjaTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        raise ImportError("apply_chat_template requires jinja2>=3.1.0")


class CharacterTokenizer(FakeTokenizer):
    def __call__(self, text, **_kwargs):
        return {"input_ids": [ord(char) for char in text]}


def challenges():
    return {
        "a": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3]], "output": [[4]]},
            ],
            "test": [{"input": [[5]]}],
        }
    }


def test_challenges_only_contract_rejects_test_output():
    payload = challenges()
    assert runner._validate_challenges_only(payload, ["a"])["query_count"] == 1
    payload["a"]["test"][0]["output"] = [[6]]
    with pytest.raises(ValueError, match="not label-free"):
        runner._validate_challenges_only(payload, ["a"])


def test_ttt_encoding_uses_training_targets_and_inference_has_none():
    tokenizer = FakeTokenizer()
    ttt_rows = runner.build_leave_one_out_ttt_rows(challenges(), ["a"], views=("identity",))
    inference_rows = runner.build_inference_rows(challenges(), ["a"], views=("identity",))
    encoded_ttt = runner._encode_ttt_rows(tokenizer, ttt_rows, 8192)
    encoded_inference = runner._encode_inference_rows(tokenizer, inference_rows, 8192, 2048)

    assert len(encoded_ttt) == 2
    assert any(label != -100 for label in encoded_ttt[0].labels)
    assert len(encoded_inference) == 1
    assert "target" not in vars(encoded_inference[0].metadata)


def test_task_ids_are_exact_and_unique():
    assert runner._task_ids("a", challenges()) == ["a"]
    with pytest.raises(ValueError, match="unique"):
        runner._task_ids("a,a", challenges())
    with pytest.raises(ValueError, match="unknown"):
        runner._task_ids("b", challenges())


def test_explicit_parser_uses_last_complete_json_grid():
    assert runner._parse_explicit_grid("draft [[0]] final [[1,2],[3,4]]") == [
        [1, 2],
        [3, 4],
    ]
    assert runner._parse_explicit_grid("no complete grid [") is None


def test_old_jinja_fallback_matches_no_thinking_chatml_prefix():
    rendered = runner._chat_prompt(OldJinjaTokenizer(), "hello")
    assert rendered.startswith(f"<|im_start|>system\n{runner.SYSTEM_PROMPT}<|im_end|>\n")
    assert "<|im_start|>user\nhello<|im_end|>\n" in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_json_prefill_is_part_of_prompt_and_removed_from_training_target():
    tokenizer = CharacterTokenizer()
    ttt_rows = runner.build_leave_one_out_ttt_rows(challenges(), ["a"], views=("identity",))
    inference_rows = runner.build_inference_rows(challenges(), ["a"], views=("identity",))

    encoded_ttt = runner._encode_ttt_rows(
        tokenizer,
        ttt_rows,
        8192,
        runner.JSON_GRID_PREFILL,
    )
    encoded_inference = runner._encode_inference_rows(
        tokenizer,
        inference_rows,
        8192,
        2048,
        runner.JSON_GRID_PREFILL,
    )

    assert encoded_inference[0].prompt.endswith(runner.JSON_GRID_PREFILL)
    supervised = [value for value in encoded_ttt[0].labels if value != -100]
    assert "".join(chr(value) for value in supervised).startswith("2]]")
    assert not "".join(chr(value) for value in supervised).startswith("[[")


def test_json_prefill_reconstructs_a_parseable_completion():
    completion = "1,2],[3,4]]<eos>"
    assert runner._parse_explicit_grid(runner.JSON_GRID_PREFILL + completion) == [
        [1, 2],
        [3, 4],
    ]
