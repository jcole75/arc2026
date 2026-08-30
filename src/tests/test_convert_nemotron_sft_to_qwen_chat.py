from scripts.convert_nemotron_sft_to_qwen_chat import convert_row


def test_convert_single_turn_no_tools_row():
    converted = convert_row(
        {
            "uuid": "abc",
            "used_in": ["ultra_v3"],
            "tools": [],
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "puzzle"},
                {"role": "assistant", "content": "answer"},
            ],
        }
    )
    assert converted is not None
    assert converted["prompt"].endswith("<|im_start|>assistant\n")
    assert converted["correct_answer"] == "answer<|im_end|>\n"
    assert converted["task_id"] == "abc"


def test_rejects_tools_and_multiturn_rows():
    base = {
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "puzzle"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    assert convert_row({**base, "tools": [{"name": "x"}]}) is None
    assert convert_row({**base, "messages": base["messages"] + [{"role": "user", "content": "x"}]}) is None
