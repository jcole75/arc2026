"""Typical T5Gemma2 1B ARC2 eval with diff-map and grid-feature auxiliaries."""

from __future__ import annotations

import copy

from . import t5gemma2_1b_numericchars_nvarc_ttt_airv_grid as _base_module


MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False
MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)


# Keep the ordinary longmix checkpoint-eval recipe unchanged. These are the
# only additional training-time targets in this variant.
MODEL_CONFIG.setdefault("training", {})["difference_map"] = {
    "enabled": True,
    "loss_weight": 0.2,
    "positive_weight": 2.0,
    "head_dim": 128,
    "dropout": 0.0,
    "weight_sharing": False,
}
MODEL_CONFIG["training"]["grid_features"] = {
    "enabled": True,
    "loss_weight": 0.2,
    "head_dim": 256,
    "dropout": 0.0,
    "weight_sharing": False,
}

# Grid-feature predictions are prompt-conditioned and are used to rerank the
# generated AIRV candidates. Dimensions are the only near-hard constraint.
MODEL_CONFIG.setdefault("inference", {})["grid_features"] = {
    "enabled": True,
    "rerank_enabled": True,
    "dimension_mass": 0.995,
    "hard_dimensions": True,
}

notes = MODEL_CONFIG.setdefault("notes", [])
if isinstance(notes, list):
    notes.append(
        "Adds the independent difference-map head and six-family grid-feature "
        "head/reranker to the standard T5Gemma2 1B longmix ARC2 TTT/AIRV eval."
    )
