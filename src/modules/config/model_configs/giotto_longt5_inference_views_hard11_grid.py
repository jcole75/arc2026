from __future__ import annotations

import copy
import importlib

from . import giotto_longt5_fullft_best_support1 as _base_module


_base_module = importlib.reload(_base_module)

MODEL_PATH = _base_module.MODEL_PATH
DEFAULT_ACTIVE = False

MODEL_CONFIG = copy.deepcopy(_base_module.MODEL_CONFIG)

# Isolate the effect of Giotto's larger inference candidate pool while holding
# the best local full-FT support-1 TTT recipe fixed.
generation_views = [4, 8, 12, 18]
generation_beams = [3, 3, 5, 5]
scoring_candidate_limits = [4, 8, 8, 12]

inference_cfg = MODEL_CONFIG.setdefault("inference", {})
inference_cfg["eval_batch_size"] = 2
inference_cfg["num_beams"] = generation_beams
inference_cfg["num_return_sequences"] = generation_beams

giotto_cfg = inference_cfg.setdefault("giotto", {})
giotto_cfg["adaptive"] = {"enabled": False}
giotto_cfg["return_top_k"] = 2
generation_cfg = giotto_cfg.setdefault("generation", {})
generation_cfg.update(
    {
        "num_views": generation_views,
        "beam_size": generation_beams,
        "traversal": "row_by_row",
        "max_support_pairs": 1,
    }
)
scoring_cfg = giotto_cfg.setdefault("scoring", {})
scoring_cfg.update(
    {
        "use_d4": True,
        "traversals": ["row_by_row"],
        "candidate_limit": scoring_candidate_limits,
    }
)

MODEL_CONFIG["_grid_zip_groups"] = [
    [
        "inference.num_beams",
        "inference.num_return_sequences",
        "inference.giotto.generation.num_views",
        "inference.giotto.generation.beam_size",
        "inference.giotto.scoring.candidate_limit",
    ]
]
