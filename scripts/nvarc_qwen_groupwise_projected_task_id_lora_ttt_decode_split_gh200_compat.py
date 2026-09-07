#!/usr/bin/env python3
"""Run projected fresh-ID TTT with the PyTorch 2.7 input-grad hook."""

from __future__ import annotations

import nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split as projected


_get_peft_model = projected.evaluator.get_peft_model


def get_peft_model_with_input_grads(*args, **kwargs):
    model = _get_peft_model(*args, **kwargs)
    model.enable_input_require_grads()
    return model


projected.evaluator.get_peft_model = get_peft_model_with_input_grads


if __name__ == "__main__":
    raise SystemExit(projected.main())
