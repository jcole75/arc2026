"""Typical T5Gemma2 1B ARC2 eval with the difference-map auxiliary only."""

from __future__ import annotations

import copy

from . import t5gemma2_1b_numericchars_nvarc_ttt_airv_grid as _base_module


MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False
MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)


# Preserve the ordinary longmix checkpoint-eval recipe and add only the
# difference-map training target. Grid-feature training and reranking remain
# disabled so this isolates the contribution from diffmap.
MODEL_CONFIG.setdefault("training", {})["difference_map"] = {
    "enabled": True,
    "loss_weight": 0.2,
    "positive_weight": 2.0,
    "head_dim": 128,
    "dropout": 0.0,
    "weight_sharing": False,
}
MODEL_CONFIG["training"]["grid_features"] = {
    "enabled": False,
}
MODEL_CONFIG.setdefault("inference", {})["grid_features"] = {
    "enabled": False,
    "rerank_enabled": False,
}

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "Adds only the independent difference-map head to the standard "
        "T5Gemma2 1B longmix ARC2 TTT/AIRV eval; grid features and reranking "
        "are disabled."
    )
