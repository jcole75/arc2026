from collections import UserDict

import pytest

from scripts.replay_qwen38_compaction_pairs_20260908 import input_token_count, token_fit


@pytest.mark.parametrize("value", [list(range(17)), [list(range(17))],
    UserDict(input_ids=list(range(17)), attention_mask=[1] * 17)])
def test_single_prompt_token_count(value):
    assert input_token_count(value) == 17


@pytest.mark.parametrize("value", [[], [[], []], [[1], [2]], [True], ["1"], {}])
def test_reject_ambiguous_or_invalid_encoding(value):
    with pytest.raises((ValueError, KeyError)):
        input_token_count(value)


def test_mapping_count_cannot_falsely_admit_oversized_prompt():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            n = 34000 if kwargs.get("enable_thinking") is False else 35000
            return UserDict(input_ids=[1] * n, attention_mask=[1] * n)

    rows = token_fit([{"sequence": 92, "source_body": {"messages": []}}], Tokenizer(), 32000)
    assert rows[0]["default_input_tokens"] == 35000
    assert rows[0]["nonthinking_input_tokens"] == 34000
    assert rows[0]["default_fits"] is False
    assert rows[0]["nonthinking_fits"] is False
