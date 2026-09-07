#!/usr/bin/env python3
"""Run the model-neutral Qwen groupwise evaluator with GH200 input gradients."""

from __future__ import annotations

import nvarc_qwen_generic_groupwise_task_id_ttt as generic


_get_peft_model = generic.runner.get_peft_model


def get_peft_model_with_input_grads(*args, **kwargs):
    model = _get_peft_model(*args, **kwargs)
    model.enable_input_require_grads()
    return model


generic.runner.get_peft_model = get_peft_model_with_input_grads


if __name__ == "__main__":
    raise SystemExit(generic.runner.main())
