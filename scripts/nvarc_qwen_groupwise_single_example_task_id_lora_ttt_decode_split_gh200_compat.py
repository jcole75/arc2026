#!/usr/bin/env python3
"""Run the frozen groupwise evaluator with the PyTorch 2.7 input-grad hook."""

from __future__ import annotations

import nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split as evaluator


_get_peft_model = evaluator.get_peft_model


def get_peft_model_with_input_grads(*args, **kwargs):
    model = _get_peft_model(*args, **kwargs)
    model.enable_input_require_grads()
    return model


evaluator.get_peft_model = get_peft_model_with_input_grads


if __name__ == "__main__":
    raise SystemExit(evaluator.main())
