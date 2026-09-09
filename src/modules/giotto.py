from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
import random
import time
from typing import Any


try:
    import torch
except Exception:  # pragma: no cover - torch is optional for import-time tests
    torch = None  # type: ignore[assignment]

try:
    from .grid_utils import grid_to_string, is_grid, makeprompt, output_prefix, output_to_grid
    from .safe_uniform_crop import (
        SAFE_UNIFORM_CROP_DECODER_KEY,
        crop_task_with_safe_uniform_crop,
        restore_grid_with_spec,
    )
    from .transformations import GEOM_FUNCTIONS
except Exception:  # pragma: no cover - script fallback
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import grid_to_string, is_grid, makeprompt, output_prefix, output_to_grid  # type: ignore
    from safe_uniform_crop import (  # type: ignore
        SAFE_UNIFORM_CROP_DECODER_KEY,
        crop_task_with_safe_uniform_crop,
        restore_grid_with_spec,
    )
    from transformations import GEOM_FUNCTIONS  # type: ignore


START_EXAMPLE = "<|start_example|>"
END_EXAMPLE = "<|end_example|>"
START_INPUT = "<|start_input|>"
END_INPUT = "<|end_input|>"
START_OUTPUT = "<|start_output|>"
END_OUTPUT = "<|end_output|>"
START_ROW = "<|start_row|>"
END_ROW = "<|end_row|>"
TRAVERSAL_TOKENS = {
    "row_by_row": "<|row_by_row|>",
    "snake": "<|snake|>",
}
SPECIAL_STOP_TOKENS = {END_OUTPUT, END_EXAMPLE, "</s>", "<pad>"}
TOKENIZER_EMPTY_TARGET_SUFFIX = "</s>"
SERIALIZATION_GIOTTO_TOKENS = "giotto_tokens"
SERIALIZATION_LEGACY = "legacy"
SERIALIZATION_DIGITS_HOLDOUT = "digits_holdout"
COLOR_TOKENS = {idx: f"<|color_{idx}|>" for idx in range(10)}
TOKEN_TO_COLOR = {token: idx for idx, token in COLOR_TOKENS.items()}

_TRANSFORM_SPECS: tuple[tuple[str, str], ...] = (
    ("identity", "identity"),
    ("rot90", "rot270"),
    ("rot180", "rot180"),
    ("rot270", "rot90"),
    ("hmirror", "hmirror"),
    ("vmirror", "vmirror"),
    ("dmirror", "dmirror"),
    ("cmirror", "cmirror"),
)


def is_giotto_enabled(model_settings: dict[str, Any] | None) -> bool:
    if not isinstance(model_settings, dict):
        return False
    inf = model_settings.get("inference") or {}
    giotto_cfg = (inf.get("giotto") or inf.get("giotti")) if isinstance(inf, dict) else None
    return isinstance(giotto_cfg, dict) and bool(giotto_cfg.get("enabled"))


@dataclass(frozen=True)
class GiottoSettings:
    enabled: bool = False
    return_top_k: int = 2
    max_input_length: int = 4096
    max_target_length: int = 1024
    max_generation_length: int = 1024
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS
    force_single_worker: bool = True
    disable_task_sharding: bool = True
    worker_processes: int = 0
    group_all_tasks: bool = False
    generation_num_views: int = 18
    generation_beam_size: int = 10
    generation_traversal: str = "row_by_row"
    use_dynamic_batching: bool = False
    max_tokens_per_batch: int = 0
    dynamic_max_batch_size: int = 0
    dynamic_oom_backoff_factor: float = 0.9
    ttt_train_epochs: int = 1
    scoring_traversals: tuple[str, ...] = ("row_by_row",)
    ttt_use_all_d4: bool = True
    ttt_color_permutations: int = 1
    ttt_demo_reorders: int = 1
    ttt_match_generation_views: bool = False
    ttt_views_per_support: int = 0
    ttt_traversals: tuple[str, ...] = ("row_by_row",)
    ttt_max_items: int = 0
    ttt_max_support_pairs: int = 0
    skip_task_ttt: bool = False
    inference_max_support_pairs: int = 0
    safe_uniform_crop_enabled: bool = False
    safe_uniform_crop_border_only: bool = False
    filtering_enabled: bool = True
    filtering_fallback_enabled: bool = True
    scoring_enabled: bool = True
    scoring_use_d4: bool = True
    scoring_candidate_limit: int = 0
    scoring_batch_size: int = 1
    scoring_max_tokens_per_batch: int = 0
    scoring_oom_backoff_factor: float = 0.9
    candidate_pool_top_k: int = 0
    rerank_policy: str = "occurrence_first"
    hybrid_slot2_ratio_lte: float = 2.5
    hybrid_slot2_raw_min_occurrence: int = 20
    hybrid_slot2_raw_min_score_per_cell_rankpct: float = 0.85
    hybrid_slot2_low_occurrence_override_enabled: bool = True
    hybrid_slot2_low_occurrence_max_occurrence: int = 2
    hybrid_slot2_low_occurrence_max_current_occurrence: int = 20
    hybrid_slot2_low_occurrence_min_score_per_cell_rankpct: float = 0.95
    hybrid_slot2_low_occurrence_min_score_per_cell_delta: float = 0.05
    hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current: float = 0.20
    hybrid_slot2_low_occurrence_min_beam_rankpct: float = 0.50
    hybrid_slot2_near_top1_override_enabled: bool = True
    hybrid_slot2_near_top1_min_similarity: float = 0.998
    hybrid_slot2_near_top1_min_similarity_gain_vs_current: float = 0.02
    hybrid_slot2_near_top1_min_occurrence: int = 40
    hybrid_slot2_near_top1_min_beam_rankpct: float = 0.95
    hybrid_slot2_weak_raw_override_enabled: bool = True
    hybrid_slot2_weak_raw_max_current_occurrence: int = 10
    hybrid_slot2_weak_raw_min_occurrence: int = 6
    hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current: float = 0.50
    hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current: float = 0.05
    hybrid_slot2_weak_raw_min_similarity_gain_vs_current: float = 0.0
    hybrid_slot2_small_consensus_raw_override_enabled: bool = True
    hybrid_slot2_small_consensus_max_group_size: int = 4
    hybrid_slot2_small_consensus_min_agreement: float = 0.97
    hybrid_slot2_small_consensus_raw_min_occurrence: int = 12
    hybrid_slot2_small_consensus_raw_min_occurrence_rankpct: float = 0.95
    hybrid_slot2_small_consensus_raw_min_beam_rankpct: float = 0.98
    hybrid_slot2_small_consensus_raw_max_similarity_to_top1: float = 0.999
    hybrid_slot2_consensus_min_agreement: float = 0.90
    hybrid_slot2_consensus_min_group_size: int = 2
    hybrid_slot2_consensus_top_k: tuple[int, ...] = (4,)
    hybrid_slot2_consensus_weight_modes: tuple[str, ...] = ("occurrence",)
    hybrid_slot2_consensus_score_per_cell_weight: float = 0.5
    hybrid_slot2_consensus_new_bonus: float = 0.0
    hybrid_slot2_slot1_swap_enabled: bool = True
    hybrid_slot2_slot1_swap_max_occ_ratio: float = 1.15
    hybrid_slot2_slot1_swap_min_score_diff: float = 10.0
    hybrid_slot2_slot1_swap_min_pct_diff: float = 0.30
    hybrid_slot2_slot1_guard_enabled: bool = True
    hybrid_slot2_slot1_guard_score_weight: float = 1.0
    hybrid_slot2_slot1_guard_occurrence_weight: float = 0.25
    hybrid_slot2_slot1_guard_beam_weight: float = 0.05
    hybrid_slot2_slot1_guard_max_occurrence_rank: int = 4
    hybrid_slot2_slot1_guard_max_occ_ratio: float = 2.0
    hybrid_slot2_slot1_guard_min_occurrence: float = 16.0
    hybrid_slot2_slot1_guard_min_score_per_cell_rankpct: float = 0.90
    hybrid_slot2_slot1_guard_min_score_per_cell_delta: float = 0.40
    hybrid_slot2_slot1_guard_min_beam_rankpct: float = 0.70
    diagnostics_enabled: bool | None = None
    diagnostics_dir: str = ""
    diagnostics_include_raw: bool = True
    diagnostics_raw_limit: int = 0
    diagnostics_ranked_limit: int = 0
    oom_retries: int = 2

    @classmethod
    def from_model_settings(cls, model_settings: dict[str, Any] | None) -> "GiottoSettings":
        model_settings = model_settings or {}
        general = model_settings.get("general") if isinstance(model_settings, dict) else {}
        training = model_settings.get("training") if isinstance(model_settings, dict) else {}
        inference = model_settings.get("inference") if isinstance(model_settings, dict) else {}
        if not isinstance(general, dict):
            general = {}
        if not isinstance(training, dict):
            training = {}
        if not isinstance(inference, dict):
            inference = {}
        raw = inference.get("giotto") or inference.get("giotti") or {}
        if not isinstance(raw, dict):
            raw = {}
        generation = raw.get("generation") if isinstance(raw.get("generation"), dict) else {}
        scoring = raw.get("scoring") if isinstance(raw.get("scoring"), dict) else {}
        ttt = raw.get("ttt") if isinstance(raw.get("ttt"), dict) else {}
        diagnostics = raw.get("diagnostics") if isinstance(raw.get("diagnostics"), dict) else {}
        safe_crop = raw.get("safe_uniform_crop") if isinstance(raw.get("safe_uniform_crop"), dict) else {}
        general_safe_crop = (
            general.get("safe_uniform_crop") if isinstance(general.get("safe_uniform_crop"), dict) else {}
        )
        training_safe_crop = (
            training.get("safe_uniform_crop") if isinstance(training.get("safe_uniform_crop"), dict) else {}
        )
        inference_safe_crop = (
            inference.get("safe_uniform_crop") if isinstance(inference.get("safe_uniform_crop"), dict) else {}
        )
        diagnostics_enabled: bool | None
        if "enabled" in diagnostics:
            diagnostics_enabled = bool(diagnostics.get("enabled"))
        elif "diagnostics_enabled" in raw:
            diagnostics_enabled = bool(raw.get("diagnostics_enabled"))
        else:
            diagnostics_enabled = None
        return cls(
            enabled=bool(raw.get("enabled")),
            return_top_k=max(1, int(raw.get("return_top_k", 2) or 2)),
            max_input_length=int(general.get("max_input_length", 4096) or 4096),
            max_target_length=int(general.get("max_target_length", 1024) or 1024),
            max_generation_length=int(
                inference.get("max_generation_length", general.get("max_generation_length", 1024)) or 1024
            ),
            serialization_format=_normalize_serialization_format(
                raw.get("serialization_format", raw.get("format", SERIALIZATION_GIOTTO_TOKENS))
            ),
            force_single_worker=bool(raw.get("force_single_worker", True)),
            disable_task_sharding=bool(raw.get("disable_task_sharding", True)),
            worker_processes=max(
                0,
                int(
                    raw.get(
                        "worker_processes",
                        raw.get("num_processes", raw.get("num_workers", 0)),
                    )
                    or 0
                ),
            ),
            group_all_tasks=bool(raw.get("group_all_tasks", raw.get("global_group_ttt", False))),
            generation_num_views=max(1, int(generation.get("num_views", 18) or 18)),
            generation_beam_size=max(1, int(generation.get("beam_size", inference.get("num_beams", 10)) or 10)),
            generation_traversal=_normalize_traversal(generation.get("traversal", "row_by_row")),
            use_dynamic_batching=bool(
                generation.get(
                    "use_dynamic_batching",
                    raw.get("use_dynamic_batching", inference.get("use_dynamic_batching", False)),
                )
            ),
            max_tokens_per_batch=max(
                0,
                int(
                    generation.get(
                        "max_tokens_per_batch",
                        raw.get("max_tokens_per_batch", inference.get("max_tokens_per_batch", 0)),
                    )
                    or 0
                ),
            ),
            dynamic_max_batch_size=max(
                0,
                int(
                    generation.get(
                        "max_batch_size",
                        raw.get(
                            "max_batch_size",
                            raw.get(
                                "dynamic_max_batch_size",
                                inference.get(
                                    "giotto_max_batch_size",
                                    inference.get("dynamic_max_batch_size", 0),
                                ),
                            ),
                        ),
                    )
                    or 0
                ),
            ),
            dynamic_oom_backoff_factor=min(
                0.99,
                max(
                    0.1,
                    float(
                        generation.get(
                            "oom_backoff_factor",
                            raw.get(
                                "oom_backoff_factor",
                                inference.get("giotto_oom_backoff_factor", inference.get("oom_backoff_factor", 0.9)),
                            ),
                        )
                        or 0.9
                    ),
                ),
            ),
            ttt_train_epochs=max(1, int(raw.get("ttt_train_epochs", training.get("num_train_epochs", 1)) or 1)),
            scoring_traversals=_normalize_traversals(scoring.get("traversals", ("row_by_row",))),
            ttt_use_all_d4=bool(ttt.get("use_all_d4", True)),
            ttt_color_permutations=max(1, int(ttt.get("color_permutations", 1) or 1)),
            ttt_demo_reorders=max(1, int(ttt.get("demo_reorders", 1) or 1)),
            ttt_match_generation_views=bool(ttt.get("match_generation_views", False)),
            ttt_views_per_support=max(0, int(ttt.get("views_per_support", 0) or 0)),
            ttt_traversals=_normalize_traversals(ttt.get("traversals", ("row_by_row",))),
            ttt_max_items=max(0, int(ttt.get("max_items", raw.get("ttt_max_items", 0)) or 0)),
            ttt_max_support_pairs=max(0, int(ttt.get("max_support_pairs", raw.get("ttt_max_support_pairs", 0)) or 0)),
            skip_task_ttt=bool(ttt.get("skip_task_ttt", raw.get("skip_task_ttt", raw.get("decode_only", False)))),
            inference_max_support_pairs=max(
                0,
                int(
                    generation.get(
                        "max_support_pairs",
                        raw.get("inference_max_support_pairs", raw.get("max_support_pairs", 0)),
                    )
                    or 0
                ),
            ),
            safe_uniform_crop_enabled=_bool_setting(
                raw.get(
                    "safe_uniform_crop_enabled",
                    safe_crop.get(
                        "enabled",
                        inference_safe_crop.get(
                            "enabled",
                            training_safe_crop.get("enabled", general_safe_crop.get("enabled", False)),
                        ),
                    ),
                ),
                False,
            ),
            safe_uniform_crop_border_only=_bool_setting(
                raw.get(
                    "safe_uniform_crop_border_only",
                    safe_crop.get(
                        "border_only",
                        inference_safe_crop.get(
                            "border_only",
                            training_safe_crop.get("border_only", general_safe_crop.get("border_only", False)),
                        ),
                    ),
                ),
                False,
            ),
            filtering_enabled=bool(raw.get("filtering_enabled", True)),
            filtering_fallback_enabled=bool(raw.get("filtering_fallback_enabled", True)),
            scoring_enabled=bool(raw.get("scoring_enabled", True)),
            scoring_use_d4=bool(scoring.get("use_d4", True)),
            scoring_candidate_limit=max(0, int(scoring.get("candidate_limit", 0) or 0)),
            scoring_batch_size=max(1, int(scoring.get("batch_size", scoring.get("eval_batch_size", 1)) or 1)),
            scoring_max_tokens_per_batch=max(
                0,
                int(scoring.get("max_tokens_per_batch", scoring.get("token_budget", 0)) or 0),
            ),
            scoring_oom_backoff_factor=min(
                0.99,
                max(0.1, float(scoring.get("oom_backoff_factor", raw.get("oom_backoff_factor", 0.9)) or 0.9)),
            ),
            candidate_pool_top_k=max(
                0,
                int(
                    raw.get(
                        "candidate_pool_top_k",
                        scoring.get("candidate_pool_top_k", scoring.get("emit_candidates", 0)),
                    )
                    or 0
                ),
            ),
            rerank_policy=_normalize_rerank_policy(raw.get("rerank_policy", scoring.get("rerank_policy", "occurrence_first"))),
            hybrid_slot2_ratio_lte=max(
                1.0,
                float(
                    raw.get(
                        "hybrid_slot2_ratio_lte",
                        scoring.get("hybrid_slot2_ratio_lte", 2.5),
                    )
                    or 2.5
                ),
            ),
            hybrid_slot2_raw_min_occurrence=max(
                1,
                int(
                    raw.get(
                        "hybrid_slot2_raw_min_occurrence",
                        scoring.get("hybrid_slot2_raw_min_occurrence", 20),
                    )
                    or 20
                ),
            ),
            hybrid_slot2_raw_min_score_per_cell_rankpct=min(
                1.0,
                max(
                    0.0,
                    float(
                        raw.get(
                            "hybrid_slot2_raw_min_score_per_cell_rankpct",
                            scoring.get("hybrid_slot2_raw_min_score_per_cell_rankpct", 0.85),
                        )
                        or 0.85
                    ),
                ),
            ),
            hybrid_slot2_low_occurrence_override_enabled=_bool_setting(
                raw.get(
                    "hybrid_slot2_low_occurrence_override_enabled",
                    scoring.get("hybrid_slot2_low_occurrence_override_enabled", True),
                ),
                True,
            ),
            hybrid_slot2_low_occurrence_max_occurrence=max(
                1,
                int(
                    raw.get(
                        "hybrid_slot2_low_occurrence_max_occurrence",
                        scoring.get("hybrid_slot2_low_occurrence_max_occurrence", 2),
                    )
                    or 2
                ),
            ),
            hybrid_slot2_low_occurrence_max_current_occurrence=max(
                1,
                int(
                    raw.get(
                        "hybrid_slot2_low_occurrence_max_current_occurrence",
                        scoring.get("hybrid_slot2_low_occurrence_max_current_occurrence", 20),
                    )
                    or 20
                ),
            ),
            hybrid_slot2_low_occurrence_min_score_per_cell_rankpct=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_low_occurrence_min_score_per_cell_rankpct",
                            scoring.get("hybrid_slot2_low_occurrence_min_score_per_cell_rankpct", 0.95),
                        ),
                        0.95,
                    ),
                ),
            ),
            hybrid_slot2_low_occurrence_min_score_per_cell_delta=_float_setting(
                raw.get(
                    "hybrid_slot2_low_occurrence_min_score_per_cell_delta",
                    scoring.get("hybrid_slot2_low_occurrence_min_score_per_cell_delta", 0.05),
                ),
                0.05,
            ),
            hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current=_float_setting(
                raw.get(
                    "hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current",
                    scoring.get("hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current", 0.20),
                ),
                0.20,
            ),
            hybrid_slot2_low_occurrence_min_beam_rankpct=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_low_occurrence_min_beam_rankpct",
                            scoring.get("hybrid_slot2_low_occurrence_min_beam_rankpct", 0.50),
                        ),
                        0.50,
                    ),
                ),
            ),
            hybrid_slot2_near_top1_override_enabled=_bool_setting(
                raw.get(
                    "hybrid_slot2_near_top1_override_enabled",
                    scoring.get("hybrid_slot2_near_top1_override_enabled", True),
                ),
                True,
            ),
            hybrid_slot2_near_top1_min_similarity=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_near_top1_min_similarity",
                            scoring.get("hybrid_slot2_near_top1_min_similarity", 0.998),
                        ),
                        0.998,
                    ),
                ),
            ),
            hybrid_slot2_near_top1_min_similarity_gain_vs_current=_float_setting(
                raw.get(
                    "hybrid_slot2_near_top1_min_similarity_gain_vs_current",
                    scoring.get("hybrid_slot2_near_top1_min_similarity_gain_vs_current", 0.02),
                ),
                0.02,
            ),
            hybrid_slot2_near_top1_min_occurrence=max(
                1,
                int(
                    raw.get(
                        "hybrid_slot2_near_top1_min_occurrence",
                        scoring.get("hybrid_slot2_near_top1_min_occurrence", 40),
                    )
                    or 40
                ),
            ),
            hybrid_slot2_near_top1_min_beam_rankpct=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_near_top1_min_beam_rankpct",
                            scoring.get("hybrid_slot2_near_top1_min_beam_rankpct", 0.95),
                        ),
                        0.95,
                    ),
                ),
            ),
            hybrid_slot2_weak_raw_override_enabled=_bool_setting(
                raw.get(
                    "hybrid_slot2_weak_raw_override_enabled",
                    scoring.get("hybrid_slot2_weak_raw_override_enabled", True),
                ),
                True,
            ),
            hybrid_slot2_weak_raw_max_current_occurrence=max(
                1,
                int(
                    raw.get(
                        "hybrid_slot2_weak_raw_max_current_occurrence",
                        scoring.get("hybrid_slot2_weak_raw_max_current_occurrence", 10),
                    )
                    or 10
                ),
            ),
            hybrid_slot2_weak_raw_min_occurrence=max(
                1,
                int(
                    raw.get(
                        "hybrid_slot2_weak_raw_min_occurrence",
                        scoring.get("hybrid_slot2_weak_raw_min_occurrence", 6),
                    )
                    or 6
                ),
            ),
            hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current=max(
                0.0,
                _float_setting(
                    raw.get(
                        "hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current",
                        scoring.get("hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current", 0.50),
                    ),
                    0.50,
                ),
            ),
            hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current=_float_setting(
                raw.get(
                    "hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current",
                    scoring.get("hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current", 0.05),
                ),
                0.05,
            ),
            hybrid_slot2_weak_raw_min_similarity_gain_vs_current=_float_setting(
                raw.get(
                    "hybrid_slot2_weak_raw_min_similarity_gain_vs_current",
                    scoring.get("hybrid_slot2_weak_raw_min_similarity_gain_vs_current", 0.0),
                ),
                0.0,
            ),
            hybrid_slot2_small_consensus_raw_override_enabled=_bool_setting(
                raw.get(
                    "hybrid_slot2_small_consensus_raw_override_enabled",
                    scoring.get("hybrid_slot2_small_consensus_raw_override_enabled", True),
                ),
                True,
            ),
            hybrid_slot2_small_consensus_max_group_size=max(
                2,
                int(
                    raw.get(
                        "hybrid_slot2_small_consensus_max_group_size",
                        scoring.get("hybrid_slot2_small_consensus_max_group_size", 4),
                    )
                    or 4
                ),
            ),
            hybrid_slot2_small_consensus_min_agreement=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_small_consensus_min_agreement",
                            scoring.get("hybrid_slot2_small_consensus_min_agreement", 0.97),
                        ),
                        0.97,
                    ),
                ),
            ),
            hybrid_slot2_small_consensus_raw_min_occurrence=max(
                1,
                int(
                    raw.get(
                        "hybrid_slot2_small_consensus_raw_min_occurrence",
                        scoring.get("hybrid_slot2_small_consensus_raw_min_occurrence", 12),
                    )
                    or 12
                ),
            ),
            hybrid_slot2_small_consensus_raw_min_occurrence_rankpct=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_small_consensus_raw_min_occurrence_rankpct",
                            scoring.get("hybrid_slot2_small_consensus_raw_min_occurrence_rankpct", 0.95),
                        ),
                        0.95,
                    ),
                ),
            ),
            hybrid_slot2_small_consensus_raw_min_beam_rankpct=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_small_consensus_raw_min_beam_rankpct",
                            scoring.get("hybrid_slot2_small_consensus_raw_min_beam_rankpct", 0.98),
                        ),
                        0.98,
                    ),
                ),
            ),
            hybrid_slot2_small_consensus_raw_max_similarity_to_top1=min(
                1.0,
                max(
                    0.0,
                    _float_setting(
                        raw.get(
                            "hybrid_slot2_small_consensus_raw_max_similarity_to_top1",
                            scoring.get("hybrid_slot2_small_consensus_raw_max_similarity_to_top1", 0.999),
                        ),
                        0.999,
                    ),
                ),
            ),
            hybrid_slot2_consensus_min_agreement=min(
                1.0,
                max(
                    0.0,
                    float(
                        raw.get(
                            "hybrid_slot2_consensus_min_agreement",
                            scoring.get("hybrid_slot2_consensus_min_agreement", 0.90),
                        )
                        or 0.90
                    ),
                ),
            ),
            hybrid_slot2_consensus_min_group_size=max(
                2,
                int(
                    raw.get(
                        "hybrid_slot2_consensus_min_group_size",
                        scoring.get("hybrid_slot2_consensus_min_group_size", 2),
                    )
                    or 2
                ),
            ),
            hybrid_slot2_consensus_top_k=_normalize_int_tuple(
                raw.get(
                    "hybrid_slot2_consensus_top_k",
                    scoring.get("hybrid_slot2_consensus_top_k", (4,)),
                ),
                default=(4,),
                minimum=1,
            ),
            hybrid_slot2_consensus_weight_modes=_normalize_weight_modes(
                raw.get(
                    "hybrid_slot2_consensus_weight_modes",
                    scoring.get("hybrid_slot2_consensus_weight_modes", ("occurrence",)),
                )
            ),
            hybrid_slot2_consensus_score_per_cell_weight=max(
                0.0,
                _float_setting(
                    raw.get(
                        "hybrid_slot2_consensus_score_per_cell_weight",
                        scoring.get("hybrid_slot2_consensus_score_per_cell_weight", None),
                    ),
                    0.5,
                ),
            ),
            hybrid_slot2_consensus_new_bonus=float(
                raw.get(
                    "hybrid_slot2_consensus_new_bonus",
                    scoring.get("hybrid_slot2_consensus_new_bonus", 0.0),
                )
                or 0.0
            ),
            hybrid_slot2_slot1_swap_enabled=_bool_setting(
                raw.get(
                    "hybrid_slot2_slot1_swap_enabled",
                    scoring.get("hybrid_slot2_slot1_swap_enabled", False),
                ),
                False,
            ),
            hybrid_slot2_slot1_swap_max_occ_ratio=float(
                raw.get(
                    "hybrid_slot2_slot1_swap_max_occ_ratio",
                    scoring.get("hybrid_slot2_slot1_swap_max_occ_ratio", 1.15),
                )
                or 1.15
            ),
            hybrid_slot2_slot1_swap_min_score_diff=float(
                raw.get(
                    "hybrid_slot2_slot1_swap_min_score_diff",
                    scoring.get("hybrid_slot2_slot1_swap_min_score_diff", 10.0),
                )
                or 10.0
            ),
            hybrid_slot2_slot1_swap_min_pct_diff=float(
                raw.get(
                    "hybrid_slot2_slot1_swap_min_pct_diff",
                    scoring.get("hybrid_slot2_slot1_swap_min_pct_diff", 0.30),
                )
                or 0.30
            ),
            hybrid_slot2_slot1_guard_enabled=_bool_setting(
                raw.get(
                    "hybrid_slot2_slot1_guard_enabled",
                    scoring.get("hybrid_slot2_slot1_guard_enabled", True),
                ),
                True,
            ),
            hybrid_slot2_slot1_guard_score_weight=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_score_weight",
                    scoring.get("hybrid_slot2_slot1_guard_score_weight", 1.0),
                )
                or 1.0
            ),
            hybrid_slot2_slot1_guard_occurrence_weight=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_occurrence_weight",
                    scoring.get("hybrid_slot2_slot1_guard_occurrence_weight", 0.25),
                )
                or 0.25
            ),
            hybrid_slot2_slot1_guard_beam_weight=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_beam_weight",
                    scoring.get("hybrid_slot2_slot1_guard_beam_weight", 0.05),
                )
                or 0.05
            ),
            hybrid_slot2_slot1_guard_max_occurrence_rank=int(
                raw.get(
                    "hybrid_slot2_slot1_guard_max_occurrence_rank",
                    scoring.get("hybrid_slot2_slot1_guard_max_occurrence_rank", 4),
                )
                or 4
            ),
            hybrid_slot2_slot1_guard_max_occ_ratio=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_max_occ_ratio",
                    scoring.get("hybrid_slot2_slot1_guard_max_occ_ratio", 2.0),
                )
                or 2.0
            ),
            hybrid_slot2_slot1_guard_min_occurrence=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_min_occurrence",
                    scoring.get("hybrid_slot2_slot1_guard_min_occurrence", 16.0),
                )
                or 16.0
            ),
            hybrid_slot2_slot1_guard_min_score_per_cell_rankpct=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_min_score_per_cell_rankpct",
                    scoring.get("hybrid_slot2_slot1_guard_min_score_per_cell_rankpct", 0.90),
                )
                or 0.90
            ),
            hybrid_slot2_slot1_guard_min_score_per_cell_delta=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_min_score_per_cell_delta",
                    scoring.get("hybrid_slot2_slot1_guard_min_score_per_cell_delta", 0.40),
                )
                or 0.40
            ),
            hybrid_slot2_slot1_guard_min_beam_rankpct=float(
                raw.get(
                    "hybrid_slot2_slot1_guard_min_beam_rankpct",
                    scoring.get("hybrid_slot2_slot1_guard_min_beam_rankpct", 0.70),
                )
                or 0.70
            ),
            diagnostics_enabled=diagnostics_enabled,
            diagnostics_dir=str(diagnostics.get("dir", raw.get("diagnostics_dir", "")) or ""),
            diagnostics_include_raw=bool(diagnostics.get("include_raw", True)),
            diagnostics_raw_limit=max(0, int(diagnostics.get("raw_limit", diagnostics.get("raw_candidate_limit", 0)) or 0)),
            diagnostics_ranked_limit=max(
                0,
                int(diagnostics.get("ranked_limit", diagnostics.get("ranked_candidate_limit", 0)) or 0),
            ),
            oom_retries=max(0, int(raw.get("oom_retries", 2) or 0)),
        )


def _normalize_traversal(value: Any) -> str:
    candidate = str(value or "row_by_row").strip().lower()
    if candidate in {"snake", "snk"}:
        return "snake"
    return "row_by_row"


def _normalize_serialization_format(value: Any) -> str:
    candidate = str(value or SERIALIZATION_GIOTTO_TOKENS).strip().lower().replace("-", "_")
    if candidate in {"legacy", "codet5", "codet5_legacy", "nvarc_legacy"}:
        return SERIALIZATION_LEGACY
    if candidate in {"digits", "digits_holdout", "numeric", "numericchars", "t5gemma", "t5gemma_numericchars"}:
        return SERIALIZATION_DIGITS_HOLDOUT
    return SERIALIZATION_GIOTTO_TOKENS


def _uses_giotto_pair_tokenization(serialization_format: str) -> bool:
    return _normalize_serialization_format(serialization_format) == SERIALIZATION_GIOTTO_TOKENS


def _normalize_traversals(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip() for part in value if str(part).strip()]
    else:
        items = [str(value).strip()] if value not in (None, "") else []
    normalized = [_normalize_traversal(item) for item in items] or ["row_by_row"]
    deduped: list[str] = []
    for item in normalized:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _normalize_rerank_policy(value: Any) -> str:
    candidate = str(value or "occurrence_first").strip().lower().replace("-", "_")
    aliases = {
        "occurrence": "occurrence_first",
        "occurrence_first": "occurrence_first",
        "score": "score_first",
        "score_first": "score_first",
        "hybrid": "hybrid_slot2",
        "hybrid_slot2": "hybrid_slot2",
        "codet5_hybrid": "hybrid_slot2",
    }
    return aliases.get(candidate, "occurrence_first")


def _float_setting(value: Any, default: float) -> float:
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except Exception:
        return float(default)


def _bool_setting(value: Any, default: bool) -> bool:
    if value is None or value == "":
        return bool(default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return bool(default)


def _normalize_int_tuple(value: Any, *, default: tuple[int, ...], minimum: int = 1) -> tuple[int, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value] if value not in (None, "") else []
    out: list[int] = []
    for item in items:
        try:
            parsed = max(int(minimum), int(item))
        except Exception:
            continue
        if parsed not in out:
            out.append(parsed)
    return tuple(out) or tuple(default)


def _normalize_weight_modes(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip() for part in value if str(part).strip()]
    else:
        items = [str(value).strip()] if value not in (None, "") else []
    out: list[str] = []
    for item in items or ["occurrence", "rank"]:
        mode = str(item or "").strip().lower().replace("-", "_")
        if mode == "votes":
            mode = "occurrence"
        if mode in {"occurrence", "rank", "flat"} and mode not in out:
            out.append(mode)
    return tuple(out) or ("occurrence", "rank")


def _tokenizer_missing_giotto_tokens(tokenizer) -> list[str]:
    required = [START_OUTPUT, END_OUTPUT, START_ROW, END_ROW, *COLOR_TOKENS.values()]
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        return required
    return [token for token in required if token not in vocab]


def validate_giotto_tokenizer_compatibility(tokenizer, serialization_format: str) -> None:
    if _normalize_serialization_format(serialization_format) != SERIALIZATION_GIOTTO_TOKENS:
        return
    missing = _tokenizer_missing_giotto_tokens(tokenizer)
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(
            "Giotto token serialization requires a tokenizer with ARC special tokens; "
            f"missing {len(missing)} token(s): {preview}{suffix}. "
            "Use serialization_format='legacy' for CodeT5/base LongT5 tokenizers or load the Giotto tokenizer."
        )


def _deep_copy_grid(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in grid]


def _deep_copy_task(task: dict[str, Any]) -> dict[str, Any]:
    result = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []) or []:
            copied: dict[str, Any] = {}
            if "input" in example:
                copied["input"] = _deep_copy_grid(example["input"]) if is_grid(example["input"]) else example["input"]
            if "output" in example:
                copied["output"] = _deep_copy_grid(example["output"]) if is_grid(example["output"]) else example["output"]
            result[split].append(copied)
    return result


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _seed_from_text(text: str) -> int:
    acc = 0
    for idx, char in enumerate(text):
        acc = (acc + (idx + 1) * ord(char)) % (2**32)
    return acc


def serialize_grid_tokens(grid: list[list[int]], traversal: str = "row_by_row") -> list[str]:
    if not is_grid(grid):
        return []
    traversal = _normalize_traversal(traversal)
    tokens: list[str] = []
    for row_idx, row in enumerate(grid):
        cells = list(row)
        start_row, end_row = START_ROW, END_ROW
        if traversal == "snake" and row_idx % 2 == 1:
            cells = list(reversed(cells))
            # The released Giotto formatter reverses the row boundaries too.
            start_row, end_row = END_ROW, START_ROW
        tokens.append(start_row)
        tokens.extend(COLOR_TOKENS[int(cell)] for cell in cells)
        tokens.append(end_row)
    return tokens


def serialize_task_prompt(task: dict[str, Any], traversal: str = "row_by_row") -> str:
    traversal = _normalize_traversal(traversal)
    tokens: list[str] = [TRAVERSAL_TOKENS[traversal]]
    for example in task.get("train", []) or []:
        if not (is_grid(example.get("input")) and is_grid(example.get("output"))):
            continue
        tokens.extend(
            [
                START_EXAMPLE,
                START_INPUT,
                *serialize_grid_tokens(example["input"], traversal),
                END_INPUT,
                START_OUTPUT,
                *serialize_grid_tokens(example["output"], traversal),
                END_OUTPUT,
                END_EXAMPLE,
            ]
        )
    test_examples = task.get("test", []) or []
    if test_examples and is_grid(test_examples[0].get("input")):
        tokens.extend(
            [
                START_EXAMPLE,
                START_INPUT,
                *serialize_grid_tokens(test_examples[0]["input"], traversal),
                END_INPUT,
            ]
        )
    return "".join(tokens)


def serialize_output_target(grid: list[list[int]], traversal: str = "row_by_row") -> str:
    traversal = _normalize_traversal(traversal)
    return "".join([START_OUTPUT, *serialize_grid_tokens(grid, traversal), END_OUTPUT, END_EXAMPLE])


def format_task_prompt(
    task: dict[str, Any],
    traversal: str = "row_by_row",
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> str:
    normalized = _normalize_serialization_format(serialization_format)
    if normalized == SERIALIZATION_LEGACY:
        prompt = makeprompt(task, style="legacy").rstrip()
        return f"{prompt} " if prompt else prompt
    if normalized == SERIALIZATION_DIGITS_HOLDOUT:
        return makeprompt(task, style="digits_holdout")
    return serialize_task_prompt(task, traversal)


def format_output_target(
    grid: list[list[int]],
    traversal: str = "row_by_row",
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> str:
    normalized = _normalize_serialization_format(serialization_format)
    if normalized == SERIALIZATION_LEGACY:
        return f" {output_prefix(grid)}{grid_to_string(grid)}."
    if normalized == SERIALIZATION_DIGITS_HOLDOUT:
        try:
            from .t5gemma_numeric_encoding import build_digits_holdout_target
        except Exception:  # pragma: no cover - script fallback
            from t5gemma_numeric_encoding import build_digits_holdout_target  # type: ignore

        return build_digits_holdout_target(grid)
    return serialize_output_target(grid, traversal)


def format_ttt_prompt(
    task: dict[str, Any],
    traversal: str,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> str:
    prompt = format_task_prompt(task, traversal, serialization_format)
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_GIOTTO_TOKENS:
        return append_empty_target_suffix(prompt)
    return prompt


def append_empty_target_suffix(prompt_text: str) -> str:
    """Mirror Giotto TaskProcessor tokenizing encoder input as (prompt, '')."""
    if not prompt_text:
        return prompt_text
    return prompt_text if prompt_text.endswith(TOKENIZER_EMPTY_TARGET_SUFFIX) else prompt_text + TOKENIZER_EMPTY_TARGET_SUFFIX


def parse_output_token_ids(tokenizer, token_ids: list[int], traversal: str = "row_by_row") -> list[list[int]] | None:
    traversal = _normalize_traversal(traversal)
    if not token_ids:
        return None
    try:
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
    except Exception:
        return None
    rows: list[list[int]] = []
    current_row: list[int] = []
    started = False
    snake_row_end: str | None = None
    for token in tokens:
        if token in {"<pad>", "</s>"}:
            continue
        if token in TRAVERSAL_TOKENS.values():
            continue
        if token == START_OUTPUT:
            started = True
            current_row = []
            snake_row_end = None
            continue
        if traversal == "snake" and token in {START_ROW, END_ROW}:
            # Accept the official alternating boundaries and earlier local
            # outputs with fixed boundaries; normalize before parsing rows.
            if snake_row_end is None:
                snake_row_end = END_ROW if token == START_ROW else START_ROW
                token = START_ROW
            elif token == snake_row_end:
                snake_row_end = None
                token = END_ROW
            else:
                return None
        if token == START_ROW:
            started = True
            current_row = []
            continue
        if not started:
            continue
        if token == END_ROW:
            if not current_row:
                return None
            if traversal == "snake" and len(rows) % 2 == 1:
                current_row = list(reversed(current_row))
            rows.append(current_row)
            current_row = []
            continue
        if token in SPECIAL_STOP_TOKENS:
            break
        color = TOKEN_TO_COLOR.get(token)
        if color is None:
            continue
        current_row.append(color)
    if current_row:
        if traversal == "snake" and len(rows) % 2 == 1:
            current_row = list(reversed(current_row))
        rows.append(current_row)
    return rows if is_grid(rows) else None


def parse_candidate_token_ids(
    tokenizer,
    token_ids: list[int],
    traversal: str = "row_by_row",
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> list[list[int]] | None:
    if _normalize_serialization_format(serialization_format) == SERIALIZATION_GIOTTO_TOKENS:
        return parse_output_token_ids(tokenizer, token_ids, traversal)
    try:
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
    except Exception:
        try:
            text = tokenizer.batch_decode([token_ids], skip_special_tokens=True)[0]
        except Exception:
            return None
    return output_to_grid(text)


def _apply_transform(grid: list[list[int]], geom_name: str) -> list[list[int]]:
    fn = GEOM_FUNCTIONS.get(geom_name)
    if fn is None:
        return _deep_copy_grid(grid)
    return fn(_deep_copy_grid(grid))


def _apply_task_transform(task: dict[str, Any], geom_name: str) -> dict[str, Any]:
    transformed = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []) or []:
            copied: dict[str, Any] = {}
            if "input" in example and is_grid(example["input"]):
                copied["input"] = _apply_transform(example["input"], geom_name)
            if "output" in example and is_grid(example["output"]):
                copied["output"] = _apply_transform(example["output"], geom_name)
            transformed[split].append(copied)
    return transformed


def _make_color_map(rng: random.Random) -> dict[int, int]:
    values = list(range(10))
    rng.shuffle(values)
    return {src: dst for src, dst in enumerate(values)}


def _invert_color_map(color_map: dict[int, int]) -> dict[int, int]:
    return {dst: src for src, dst in color_map.items()}


def _apply_color_map_to_grid(grid: list[list[int]], color_map: dict[int, int]) -> list[list[int]]:
    return [[color_map.get(int(cell), int(cell)) for cell in row] for row in grid]


def _apply_color_map_to_task(task: dict[str, Any], color_map: dict[int, int]) -> dict[str, Any]:
    transformed = {"train": [], "test": []}
    for split in ("train", "test"):
        for example in task.get(split, []) or []:
            copied: dict[str, Any] = {}
            if "input" in example and is_grid(example["input"]):
                copied["input"] = _apply_color_map_to_grid(example["input"], color_map)
            if "output" in example and is_grid(example["output"]):
                copied["output"] = _apply_color_map_to_grid(example["output"], color_map)
            transformed[split].append(copied)
    return transformed


def _reorder_train_examples(task: dict[str, Any], permutation: list[int]) -> dict[str, Any]:
    reordered = _deep_copy_task(task)
    train_examples = reordered.get("train", [])
    reordered["train"] = [train_examples[idx] for idx in permutation if 0 <= idx < len(train_examples)]
    return reordered


def _limit_support_examples(examples: list[Any], max_support_pairs: int) -> list[Any]:
    limit = max(0, int(max_support_pairs or 0))
    if limit <= 0 or len(examples) <= limit:
        return list(examples)
    return list(examples[:limit])


def _limit_task_support(task: dict[str, Any], max_support_pairs: int) -> dict[str, Any]:
    if max_support_pairs <= 0:
        return _deep_copy_task(task)
    limited = _deep_copy_task(task)
    limited["train"] = _limit_support_examples(limited.get("train", []) or [], max_support_pairs)
    return limited


def _sample_reorders(num_examples: int, count: int, rng: random.Random) -> list[list[int]]:
    base = list(range(num_examples))
    if num_examples <= 1:
        return [base]
    seen: set[tuple[int, ...]] = set()
    orders: list[list[int]] = []
    max_attempts = max(16, count * 8)
    attempts = 0
    while len(orders) < max(1, count) and attempts < max_attempts:
        attempts += 1
        candidate = base[:]
        rng.shuffle(candidate)
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        orders.append(candidate)
    if not orders:
        orders.append(base)
    return orders


def _sample_support_orders(
    num_examples: int,
    max_support_pairs: int,
    count: int,
    rng: random.Random,
) -> list[list[int]]:
    limit = max(0, int(max_support_pairs or 0))
    if limit <= 0 or limit >= num_examples:
        return _sample_reorders(num_examples, count, rng)
    if num_examples <= 0:
        return [[]]

    base = list(range(num_examples))
    target_count = max(1, int(count or 1))
    seen: set[tuple[int, ...]] = set()
    orders: list[list[int]] = []

    max_attempts = max(32, target_count * 16)
    attempts = 0
    while len(orders) < target_count and attempts < max_attempts:
        attempts += 1
        candidate = rng.sample(base, limit)
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)
        orders.append(candidate)

    # Deterministic fill keeps small support caps from collapsing to one prompt.
    start = 0
    while len(orders) < target_count and start < num_examples:
        candidate = [base[(start + offset) % num_examples] for offset in range(limit)]
        key = tuple(candidate)
        if key not in seen:
            seen.add(key)
            orders.append(candidate)
        start += 1

    if not orders:
        orders.append(base[:limit])
    return orders


def build_giotto_inference_payload(task: dict[str, Any], settings: GiottoSettings, *, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    prompt_task = task
    crop_spec: dict[str, Any] | None = None
    if settings.safe_uniform_crop_enabled:
        prompt_task, crop_spec = crop_task_with_safe_uniform_crop(
            task,
            require_test_match=True,
            border_only=settings.safe_uniform_crop_border_only,
        )
    tasks: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []
    transforms = list(_TRANSFORM_SPECS)
    rng.shuffle(transforms)
    support_orders = _sample_support_orders(
        len(prompt_task.get("train", []) or []),
        settings.inference_max_support_pairs,
        settings.generation_num_views,
        rng,
    )
    for idx in range(settings.generation_num_views):
        geom_name, inverse_geom = transforms[idx % len(transforms)]
        color_map = _make_color_map(rng)
        inverse_color_map = _invert_color_map(color_map)
        permutation = support_orders[idx % len(support_orders)]
        transformed = _apply_task_transform(prompt_task, geom_name)
        transformed = _apply_color_map_to_task(transformed, color_map)
        transformed = _reorder_train_examples(transformed, permutation)
        tasks.append(transformed)
        view_meta = {
            "transform_name": geom_name,
            "inverse_transform_name": inverse_geom,
            "color_inverse": inverse_color_map,
            "traversal": settings.generation_traversal,
            "demo_permutation": permutation,
        }
        if crop_spec:
            view_meta[SAFE_UNIFORM_CROP_DECODER_KEY] = crop_spec
        views.append(view_meta)
    return {
        "original_task": _reorder_train_examples(_deep_copy_task(prompt_task), support_orders[0]),
        "scoring_task": _deep_copy_task(task),
        "tasks": tasks,
        "decs": [{} for _ in tasks],
        "views": views,
    }


def build_giotto_ttt_items(
    task: dict[str, Any],
    settings: GiottoSettings,
    *,
    task_key: str = "",
    seed: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed or _seed_from_text(task_key or "giotto"))
    prompt_task = task
    if settings.safe_uniform_crop_enabled:
        prompt_task, _crop_spec = crop_task_with_safe_uniform_crop(
            task,
            require_test_match=True,
            border_only=settings.safe_uniform_crop_border_only,
        )
    train_examples = prompt_task.get("train", []) or []
    if not train_examples:
        return []
    transforms = list(_TRANSFORM_SPECS) if settings.ttt_use_all_d4 else [("identity", "identity")]
    if settings.ttt_match_generation_views:
        target_views = max(1, int(settings.ttt_views_per_support or settings.generation_num_views or 1))
        items: list[dict[str, Any]] = []
        for held_out_idx, held_out in enumerate(train_examples):
            if not (is_grid(held_out.get("input")) and is_grid(held_out.get("output"))):
                continue
            context_pairs = [ex for idx, ex in enumerate(train_examples) if idx != held_out_idx]
            support_orders = _sample_support_orders(
                len(context_pairs),
                settings.ttt_max_support_pairs,
                target_views,
                rng,
            )
            view_transforms = list(transforms)
            rng.shuffle(view_transforms)
            base_task = {"train": context_pairs, "test": [{"input": held_out["input"]}]}
            for view_idx in range(target_views):
                geom_name, _inverse_name = view_transforms[view_idx % len(view_transforms)]
                color_map = _make_color_map(rng)
                permutation = support_orders[view_idx % len(support_orders)]
                transformed = _apply_task_transform(base_task, geom_name)
                transformed_color = _apply_color_map_to_task(transformed, color_map)
                target_grid = _apply_transform(held_out["output"], geom_name)
                target_color = _apply_color_map_to_grid(target_grid, color_map)
                reordered = _reorder_train_examples(transformed_color, permutation)
                for traversal in settings.ttt_traversals:
                    items.append(
                        {
                            "task_key": task_key,
                            "augmentation": f"matched_view{view_idx}:{geom_name}:{traversal}",
                            "prompt": format_ttt_prompt(reordered, traversal, settings.serialization_format),
                            "target": format_output_target(target_color, traversal, settings.serialization_format),
                            "target_grid": target_color,
                            "prompt_task": {
                                "train": list(reordered.get("train", []) or []),
                                "test": [
                                    {"input": copy.deepcopy((reordered.get("test") or [{"input": held_out["input"]}])[0]["input"])}
                                ],
                            },
                        }
                    )
        return items

    color_maps = [_make_color_map(rng) for _ in range(settings.ttt_color_permutations)]
    items: list[dict[str, Any]] = []
    for held_out_idx, held_out in enumerate(train_examples):
        if not (is_grid(held_out.get("input")) and is_grid(held_out.get("output"))):
            continue
        context_pairs = [ex for idx, ex in enumerate(train_examples) if idx != held_out_idx]
        support_orders = _sample_support_orders(
            len(context_pairs),
            settings.ttt_max_support_pairs,
            settings.ttt_demo_reorders,
            rng,
        )
        base_task = {"train": context_pairs, "test": [{"input": held_out["input"]}]}
        for geom_name, _inverse_name in transforms:
            transformed = _apply_task_transform(base_task, geom_name)
            target_grid = _apply_transform(held_out["output"], geom_name)
            for color_map in color_maps:
                transformed_color = _apply_color_map_to_task(transformed, color_map)
                target_color = _apply_color_map_to_grid(target_grid, color_map)
                for permutation in support_orders:
                    reordered = _reorder_train_examples(transformed_color, permutation)
                    for traversal in settings.ttt_traversals:
                        items.append(
                        {
                            "task_key": task_key,
                            "augmentation": f"{geom_name}:{traversal}",
                            "prompt": format_ttt_prompt(reordered, traversal, settings.serialization_format),
                            "target": format_output_target(target_color, traversal, settings.serialization_format),
                            "target_grid": target_color,
                            "prompt_task": {
                                "train": list(reordered.get("train", []) or []),
                                "test": [
                                    {"input": copy.deepcopy((reordered.get("test") or [{"input": held_out["input"]}])[0]["input"])}
                                ],
                            },
                        }
                        )
    return items


def _grid_shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _grid_colors(grid: list[list[int]]) -> set[int]:
    return {int(cell) for row in grid for cell in row}


def _allowed_colors(task: dict[str, Any]) -> set[int]:
    colors: set[int] = set()
    for example in task.get("train", []) or []:
        if is_grid(example.get("input")):
            colors.update(_grid_colors(example["input"]))
        if is_grid(example.get("output")):
            colors.update(_grid_colors(example["output"]))
    for example in task.get("test", []) or []:
        if is_grid(example.get("input")):
            colors.update(_grid_colors(example["input"]))
    return colors


def _fixed_output_shape(task: dict[str, Any]) -> tuple[int, int] | None:
    shapes = {_grid_shape(example["output"]) for example in task.get("train", []) or [] if is_grid(example.get("output"))}
    return next(iter(shapes)) if len(shapes) == 1 else None


def _fixed_shape_ratio(task: dict[str, Any]) -> tuple[Fraction, Fraction] | None:
    ratios: set[tuple[Fraction, Fraction]] = set()
    for example in task.get("train", []) or []:
        if not (is_grid(example.get("input")) and is_grid(example.get("output"))):
            continue
        in_h, in_w = _grid_shape(example["input"])
        out_h, out_w = _grid_shape(example["output"])
        if in_h <= 0 or in_w <= 0:
            return None
        ratios.add((Fraction(out_h, in_h), Fraction(out_w, in_w)))
    return next(iter(ratios)) if len(ratios) == 1 else None


def _contains_subgrid(container: list[list[int]], target: list[list[int]]) -> bool:
    if not (is_grid(container) and is_grid(target)):
        return False
    ch, cw = _grid_shape(container)
    th, tw = _grid_shape(target)
    if th > ch or tw > cw:
        return False
    for row in range(ch - th + 1):
        for col in range(cw - tw + 1):
            match = True
            for rr in range(th):
                if container[row + rr][col : col + tw] != target[rr]:
                    match = False
                    break
            if match:
                return True
    return False


def _contains_up_to_d4(container: list[list[int]], target: list[list[int]]) -> bool:
    for geom_name, _inverse_name in _TRANSFORM_SPECS:
        transformed_target = _apply_transform(target, geom_name)
        if _contains_subgrid(container, transformed_target):
            return True
    for geom_name, _inverse_name in _TRANSFORM_SPECS:
        transformed_container = _apply_transform(container, geom_name)
        if _contains_subgrid(transformed_container, target):
            return True
    return False


def passes_color_filter(task: dict[str, Any], candidate: list[list[int]]) -> bool:
    return _grid_colors(candidate).issubset(_allowed_colors(task))


def passes_size_filter(task: dict[str, Any], candidate: list[list[int]]) -> bool:
    target_shape = _fixed_output_shape(task)
    if target_shape and _grid_shape(candidate) != target_shape:
        return False
    ratio = _fixed_shape_ratio(task)
    if ratio is None:
        return True
    test_examples = task.get("test", []) or []
    if not test_examples or not is_grid(test_examples[0].get("input")):
        return True
    test_h, test_w = _grid_shape(test_examples[0]["input"])
    expected_h = ratio[0] * test_h
    expected_w = ratio[1] * test_w
    if expected_h.denominator != 1 or expected_w.denominator != 1:
        return True
    return _grid_shape(candidate) == (int(expected_h), int(expected_w))


def passes_inclusion_filter(task: dict[str, Any], candidate: list[list[int]]) -> bool:
    train_examples = task.get("train", []) or []
    if not train_examples:
        return True
    output_in_input = all(
        is_grid(example.get("input"))
        and is_grid(example.get("output"))
        and _contains_up_to_d4(example["input"], example["output"])
        for example in train_examples
    )
    input_in_output = all(
        is_grid(example.get("input"))
        and is_grid(example.get("output"))
        and _contains_up_to_d4(example["output"], example["input"])
        for example in train_examples
    )
    test_examples = task.get("test", []) or []
    if not test_examples or not is_grid(test_examples[0].get("input")):
        return True
    test_input = test_examples[0]["input"]
    if output_in_input and not _contains_up_to_d4(test_input, candidate):
        return False
    return not (input_in_output and not _contains_up_to_d4(candidate, test_input))


def filter_candidates(task: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for candidate in candidates:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        if not passes_color_filter(task, grid):
            continue
        if not passes_size_filter(task, grid):
            continue
        if not passes_inclusion_filter(task, grid):
            continue
        filtered.append(candidate)
    return filtered


def deduplicate_candidates(raw_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[tuple[int, ...], ...], dict[str, Any]] = {}
    for candidate in raw_candidates:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        key = _grid_key(grid)
        beam_logprob = float(candidate.get("beam_logprob", 0.0) or 0.0)
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = {
                "grid": _deep_copy_grid(grid),
                "occurrence_count": int(candidate.get("occurrence_count", 1) or 1),
                "beam_logprob": beam_logprob,
                "beam_logprobs": [beam_logprob],
                "source_views": list(candidate.get("source_views") or []),
            }
            continue
        existing["occurrence_count"] += int(candidate.get("occurrence_count", 1) or 1)
        existing["beam_logprob"] = max(existing["beam_logprob"], beam_logprob)
        existing.setdefault("beam_logprobs", []).append(beam_logprob)
        existing["source_views"].extend(candidate.get("source_views") or [])
    return list(deduped.values())


def invert_view_on_output(grid: list[list[int]], view: dict[str, Any]) -> list[list[int]]:
    color_inverse = view.get("color_inverse") if isinstance(view, dict) else {}
    inverse_transform = view.get("inverse_transform_name") if isinstance(view, dict) else "identity"
    transformed = _apply_color_map_to_grid(grid, color_inverse if isinstance(color_inverse, dict) else {})
    decoded = _apply_transform(transformed, str(inverse_transform or "identity"))
    crop_spec = view.get(SAFE_UNIFORM_CROP_DECODER_KEY) if isinstance(view, dict) else None
    restored = restore_grid_with_spec(decoded, crop_spec if isinstance(crop_spec, dict) else None)
    return restored if is_grid(restored) else decoded


def _encode_text(
    tokenizer,
    text: str,
    max_length: int,
    device,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> dict[str, Any]:
    payload: Any
    if _uses_giotto_pair_tokenization(serialization_format):
        payload = [(text, "")]
    else:
        payload = text
    encoded = tokenizer(payload, return_tensors="pt", truncation=True, max_length=max_length)
    encoded.pop("token_type_ids", None)
    return {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}


def _encode_texts(
    tokenizer,
    texts: list[str],
    max_length: int,
    device,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> dict[str, Any]:
    payload: Any
    if _uses_giotto_pair_tokenization(serialization_format):
        payload = [(text, "") for text in texts]
    else:
        payload = texts
    encoded = tokenizer(
        payload,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )
    encoded.pop("token_type_ids", None)
    return {key: value.to(device) for key, value in encoded.items() if hasattr(value, "to")}


def _giotto_eos_token_ids(tokenizer) -> list[int] | None:
    ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        ids.append(int(eos))
    try:
        vocab = tokenizer.get_vocab()
        end_output_id = vocab.get(END_OUTPUT)
        if end_output_id is not None:
            ids.append(int(end_output_id))
    except Exception:
        pass
    deduped: list[int] = []
    for token_id in ids:
        if token_id not in deduped:
            deduped.append(token_id)
    return deduped or None


def teacher_forced_loglikelihood(
    model,
    tokenizer,
    prompt_text: str,
    target_text: str,
    device,
    *,
    max_input_length: int,
    max_target_length: int,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> float:
    if torch is None:
        return 0.0
    model_inputs = _encode_text(tokenizer, prompt_text, max_input_length, device, serialization_format)
    label_inputs = tokenizer(target_text, return_tensors="pt", truncation=True, max_length=max_target_length)
    labels = label_inputs["input_ids"].to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    labels = labels.clone()
    labels[labels == pad_id] = -100
    with torch.inference_mode():
        outputs = model(**model_inputs, labels=labels)
        logits = outputs.logits
        safe_labels = labels.clone()
        safe_labels[safe_labels < 0] = 0
        log_probs = torch.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        mask = labels.ne(-100)
        return float((gathered * mask).sum().item())


def _encode_target_texts(tokenizer, texts: list[str], max_length: int, device) -> Any:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )
    encoded.pop("token_type_ids", None)
    input_ids = encoded["input_ids"]
    return input_ids.to(device) if hasattr(input_ids, "to") else input_ids


def teacher_forced_loglikelihood_batch(
    model,
    tokenizer,
    prompt_texts: list[str],
    target_texts: list[str],
    device,
    *,
    max_input_length: int,
    max_target_length: int,
    serialization_format: str = SERIALIZATION_GIOTTO_TOKENS,
) -> list[float]:
    if torch is None:
        return [0.0 for _ in prompt_texts]
    if len(prompt_texts) != len(target_texts):
        raise ValueError("prompt_texts and target_texts must have the same length")
    if not prompt_texts:
        return []
    model_inputs = _encode_texts(tokenizer, prompt_texts, max_input_length, device, serialization_format)
    labels = _encode_target_texts(tokenizer, target_texts, max_target_length, device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    labels = labels.clone()
    labels[labels == pad_id] = -100
    with torch.inference_mode():
        outputs = model(**model_inputs, labels=labels)
        logits = outputs.logits
        safe_labels = labels.clone()
        safe_labels[safe_labels < 0] = 0
        log_probs = torch.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        mask = labels.ne(-100)
        scores = (gathered * mask).sum(dim=1)
        return [float(score.item()) for score in scores]


def _score_record_token_count(record: dict[str, Any]) -> int:
    try:
        value = int(record.get("score_token_count") or 0)
    except Exception:
        value = 0
    return max(1, value)


def _next_scoring_batch(
    records: list[dict[str, Any]],
    start: int,
    *,
    batch_size: int,
    max_tokens_per_batch: int,
) -> list[dict[str, Any]]:
    if start >= len(records):
        return []
    max_items = max(1, int(batch_size or 1))
    if max_tokens_per_batch <= 0:
        return records[start : start + max_items]
    token_budget = max(1, int(max_tokens_per_batch))
    batch: list[dict[str, Any]] = []
    total_tokens = 0
    cursor = start
    while cursor < len(records) and len(batch) < max_items:
        record = records[cursor]
        tokens = _score_record_token_count(record)
        if batch and total_tokens + tokens > token_budget:
            break
        batch.append(record)
        total_tokens += tokens
        cursor += 1
        if total_tokens >= token_budget:
            break
    return batch or [records[start]]


def _encoder_reuse_component_loglikelihoods(
    model, tokenizer, device, records: list[dict[str, Any]], settings: GiottoSettings,
) -> list[float]:
    """Score one target at a time, reusing exact encoder inputs within this call.

    Only tokenized inputs are retained across groups; a single group's encoder
    state lives on the accelerator. No state survives adaptation or another call.
    """
    from transformers.modeling_outputs import BaseModelOutput

    if model.training:
        raise ValueError("Giotto encoder reuse requires model.eval()")
    started = time.perf_counter()
    by_text = {}
    groups = {}
    with torch.inference_mode():
        for index, record in enumerate(records):
            text = str(record["prompt_text"])
            if text not in by_text:
                encoded = _encode_text(tokenizer, text, settings.max_input_length,
                                       "cpu", settings.serialization_format)
                key = tuple((name, tuple(value.shape), tuple(value.flatten().tolist()))
                            for name, value in sorted(encoded.items()))
                by_text[text] = key
                groups.setdefault(key, (encoded, []))
            groups[by_text[text]][1].append((index, str(record["target_text"])))
        print(f"[Giotto] Encoder reuse scoring: {len(records)} component(s), "
              f"{len(groups)} encoder input(s), decoder_batch_size=1", flush=True)
        scores = [0.0] * len(records)
        for encoded_cpu, targets in groups.values():
            encoded = {key: value.to(device) for key, value in encoded_cpu.items()}
            hidden = model.get_encoder()(**encoded, return_dict=True).last_hidden_state
            for index, target_text in targets:
                label_inputs = tokenizer(target_text, return_tensors="pt", truncation=True,
                                         max_length=settings.max_target_length)
                labels = label_inputs["input_ids"].to(device).clone()
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                labels[labels == pad_id] = -100
                outputs = model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                                attention_mask=encoded.get("attention_mask"), labels=labels)
                safe_labels = labels.masked_fill(labels < 0, 0)
                log_probs = torch.log_softmax(outputs.logits, dim=-1)
                gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
                scores[index] = float((gathered * labels.ne(-100)).sum().item())
                del outputs, log_probs, gathered, labels, safe_labels
            del hidden, encoded
    print(f"[Giotto] Encoder reuse scoring complete: components={len(records)}; "
          f"encoder_calls={len(groups)}; elapsed={time.perf_counter() - started:.3f}s", flush=True)
    return scores


def _batched_component_loglikelihoods(
    model,
    tokenizer,
    device,
    records: list[dict[str, Any]],
    settings: GiottoSettings,
) -> list[float]:
    if not records:
        return []
    if os.environ.get("GIOTTO_SCORING_ENCODER_REUSE", "false").lower() in {"1", "true", "yes"}:
        if settings.scoring_batch_size != 1 or settings.scoring_max_tokens_per_batch > 0:
            raise ValueError("Giotto encoder reuse currently requires scalar decoder scoring")
        try:
            return _encoder_reuse_component_loglikelihoods(model, tokenizer, device, records, settings)
        except torch.cuda.OutOfMemoryError:
            # Leave the exception scope before retrying so its traceback cannot
            # keep the failed encoder/decoder tensors alive during the retry.
            print("[Giotto] Encoder reuse OOM; retrying complete call with scalar scoring", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if settings.scoring_batch_size <= 1 and settings.scoring_max_tokens_per_batch <= 0:
        return [
            teacher_forced_loglikelihood(
                model,
                tokenizer,
                str(record["prompt_text"]),
                str(record["target_text"]),
                device,
                max_input_length=settings.max_input_length,
                max_target_length=settings.max_target_length,
                serialization_format=settings.serialization_format,
            )
            for record in records
        ]

    for record in records:
        prompt_tokens = _estimate_giotto_prompt_tokens(
            tokenizer,
            str(record["prompt_text"]),
            settings.max_input_length,
            settings.serialization_format,
        )
        target_tokens = _estimate_giotto_prompt_tokens(
            tokenizer,
            str(record["target_text"]),
            settings.max_target_length,
            SERIALIZATION_LEGACY,
        )
        record["score_token_count"] = prompt_tokens + target_tokens

    scores: list[float | None] = [None] * len(records)
    start = 0
    batch_size = max(1, int(settings.scoring_batch_size or 1))
    token_budget = max(0, int(settings.scoring_max_tokens_per_batch or 0))
    oom_count = 0
    total_batches = 0
    print(
        f"[Giotto] Batched scoring: {len(records)} component(s), "
        f"batch_size={batch_size}, max_tokens={token_budget or 'off'}",
        flush=True,
    )
    while start < len(records):
        batch_records = _next_scoring_batch(
            records,
            start,
            batch_size=batch_size,
            max_tokens_per_batch=token_budget,
        )
        prompt_texts = [str(record["prompt_text"]) for record in batch_records]
        target_texts = [str(record["target_text"]) for record in batch_records]
        try:
            batch_scores = teacher_forced_loglikelihood_batch(
                model,
                tokenizer,
                prompt_texts,
                target_texts,
                device,
                max_input_length=settings.max_input_length,
                max_target_length=settings.max_target_length,
                serialization_format=settings.serialization_format,
            )
        except Exception as exc:
            if len(batch_records) > 1 and _is_giotto_oom_error(exc):
                old_batch_size = batch_size
                old_token_budget = token_budget
                batch_size = _giotto_backoff_value(
                    batch_size,
                    factor=settings.scoring_oom_backoff_factor,
                    minimum=1,
                )
                if token_budget > 0:
                    token_budget = _giotto_backoff_value(
                        token_budget,
                        factor=settings.scoring_oom_backoff_factor,
                        minimum=1,
                    )
                oom_count += 1
                _clear_giotto_cuda_cache()
                print(
                    f"[Giotto] CUDA OOM during scoring batch; retrying with "
                    f"batch_size={batch_size} (was {old_batch_size}) and "
                    f"max_tokens={token_budget or 'off'} (was {old_token_budget or 'off'}); "
                    f"backoff_factor={settings.scoring_oom_backoff_factor:.3g}",
                    flush=True,
                )
                continue
            raise
        for offset, score in enumerate(batch_scores):
            scores[start + offset] = float(score)
        start += len(batch_records)
        total_batches += 1
    if oom_count:
        print(
            f"[Giotto] Batched scoring settled at batch_size={batch_size}, "
            f"max_tokens={token_budget or 'off'} after {oom_count} OOM backoff(s)",
            flush=True,
        )
    print(f"[Giotto] Batched scoring complete: {total_batches} batch(es)", flush=True)
    return [float(score if score is not None else 0.0) for score in scores]


def score_candidates(
    task: dict[str, Any],
    candidates: list[dict[str, Any]],
    model,
    tokenizer,
    device,
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    scored: list[dict[str, Any]] = []
    transform_specs = list(_TRANSFORM_SPECS) if settings.scoring_use_d4 else [("identity", "identity")]
    ordered_candidates = sorted(
        candidates,
        key=lambda item: (
            int(item.get("occurrence_count", 0)),
            float(item.get("beam_logprob", 0.0)),
        ),
        reverse=True,
    )
    candidate_limit = max(0, int(settings.scoring_candidate_limit or 0))
    if candidate_limit > 0:
        candidate_limit = max(candidate_limit, int(settings.return_top_k or 1))
        candidates_to_score = ordered_candidates[:candidate_limit]
    else:
        candidates_to_score = ordered_candidates
    enriched_by_position: list[dict[str, Any] | None] = []
    score_records: list[dict[str, Any]] = []
    for candidate_position, candidate in enumerate(candidates_to_score):
        grid = candidate.get("grid")
        if not is_grid(grid):
            enriched_by_position.append(None)
            continue
        enriched_by_position.append(dict(candidate))
        for geom_name, _inverse_name in transform_specs:
            task_view = _apply_task_transform(task, geom_name)
            grid_view = _apply_transform(grid, geom_name)
            for traversal in settings.scoring_traversals:
                prompt_text = format_task_prompt(task_view, traversal, settings.serialization_format)
                target_text = format_output_target(grid_view, traversal, settings.serialization_format)
                score_records.append(
                    {
                        "candidate_position": candidate_position,
                        "transform": geom_name,
                        "traversal": traversal,
                        "prompt_text": prompt_text,
                        "target_text": target_text,
                    }
                )
    component_scores = _batched_component_loglikelihoods(model, tokenizer, device, score_records, settings)
    for record, component_score in zip(score_records, component_scores, strict=False):
        candidate_position = int(record["candidate_position"])
        enriched = enriched_by_position[candidate_position]
        if enriched is None:
            continue
        enriched["score"] = float(enriched.get("score", 0.0) or 0.0) + float(component_score)
        enriched.setdefault("score_components", []).append(
            {
                "transform": str(record["transform"]),
                "traversal": str(record["traversal"]),
                "loglikelihood": float(component_score),
            }
        )
    for enriched in enriched_by_position:
        if enriched is None:
            continue
        enriched.setdefault("score", 0.0)
        enriched.setdefault("score_components", [])
        scored.append(enriched)
    if candidate_limit > 0 and len(ordered_candidates) > len(candidates_to_score):
        for candidate in ordered_candidates[len(candidates_to_score) :]:
            enriched = dict(candidate)
            enriched["score"] = float("-inf")
            enriched["unscored"] = True
            enriched["score_components"] = []
            scored.append(enriched)
    scored.sort(
        key=lambda item: (
            int(item.get("occurrence_count", 0)),
            float(item.get("score", 0.0)),
            float(item.get("beam_logprob", 0.0)),
        ),
        reverse=True,
    )
    return scored


def select_top_candidates(scored_candidates: list[dict[str, Any]], top_k: int = 2) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for candidate in scored_candidates:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        selected.append(candidate)
        if len(selected) >= max(1, top_k):
            break
    return selected


def _candidate_float(candidate: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(candidate.get(key, default))
    except Exception:
        return default
    if math.isnan(value):
        return default
    return value


def _candidate_cell_count(candidate: dict[str, Any]) -> int:
    grid = candidate.get("grid")
    if not is_grid(grid):
        return 1
    rows = len(grid)
    cols = len(grid[0]) if grid else 0
    return max(1, rows * cols)


def _candidate_score_per_cell(candidate: dict[str, Any]) -> float:
    return _candidate_float(candidate, "score", 0.0) / float(_candidate_cell_count(candidate))


def _same_shape_pixel_similarity(a: Any, b: Any) -> float:
    if not (is_grid(a) and is_grid(b)):
        return 0.0
    if _grid_shape(a) != _grid_shape(b):
        return 0.0
    total = sum(len(row) for row in a)
    if total <= 0:
        return 0.0
    matches = sum(1 for row_a, row_b in zip(a, b, strict=False) for cell_a, cell_b in zip(row_a, row_b, strict=False) if cell_a == cell_b)
    return float(matches) / float(total)


def _rank_pct_high(values: list[float]) -> list[float]:
    if len(values) <= 1:
        return [1.0] * len(values)
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    idx = 0
    while idx < len(order):
        end = idx + 1
        while end < len(order) and values[order[end]] == values[order[idx]]:
            end += 1
        pct = ((idx + end - 1) / 2.0) / float(len(order) - 1)
        for pos in range(idx, end):
            ranks[order[pos]] = pct
        idx = end
    return ranks


def _annotate_hybrid_rank_features(candidates: list[dict[str, Any]]) -> None:
    occurrence_values = [_candidate_float(candidate, "occurrence_count", 0.0) for candidate in candidates]
    score_per_cell_values = [_candidate_score_per_cell(candidate) for candidate in candidates]
    beam_values = [_candidate_float(candidate, "beam_logprob", 0.0) for candidate in candidates]
    occurrence_rankpct = _rank_pct_high(occurrence_values)
    score_per_cell_rankpct = _rank_pct_high(score_per_cell_values)
    beam_rankpct = _rank_pct_high(beam_values)
    for candidate, occurrence_pct, score_pct, beam_pct in zip(
        candidates,
        occurrence_rankpct,
        score_per_cell_rankpct,
        beam_rankpct,
        strict=False,
    ):
        candidate["_giotto_occurrence_rankpct"] = float(occurrence_pct)
        candidate["_giotto_score_per_cell"] = _candidate_score_per_cell(candidate)
        candidate["_giotto_score_per_cell_rankpct"] = float(score_pct)
        candidate["_giotto_beam_logprob_rankpct"] = float(beam_pct)


def _annotate_hybrid_similarity_features(candidates: list[dict[str, Any]], first_grid: list[list[int]]) -> None:
    for candidate in candidates:
        candidate["_giotto_same_shape_top1_similarity"] = _same_shape_pixel_similarity(candidate.get("grid"), first_grid)


def _consensus_weight(candidate: dict[str, Any], mode: str, rank: int) -> float:
    if mode == "flat":
        return 1.0
    if mode == "rank":
        return 1.0 / float(max(1, rank))
    return max(1.0, _candidate_float(candidate, "occurrence_count", 1.0))


def _synthesize_consensus_candidates(
    raw_candidates: list[dict[str, Any]],
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    if not raw_candidates:
        return []
    occurrence_order = sorted(
        raw_candidates,
        key=lambda item: (
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "score"),
            _candidate_float(item, "beam_logprob"),
        ),
        reverse=True,
    )
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for candidate in occurrence_order:
        grid = candidate.get("grid")
        if not is_grid(grid):
            continue
        groups.setdefault(_grid_shape(grid), []).append(candidate)

    existing_keys = {_grid_key(candidate["grid"]) for candidate in raw_candidates if is_grid(candidate.get("grid"))}
    emitted: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for top_k in settings.hybrid_slot2_consensus_top_k:
        for mode in settings.hybrid_slot2_consensus_weight_modes:
            for shape, group in groups.items():
                selected = group[: int(top_k)]
                if len(selected) < settings.hybrid_slot2_consensus_min_group_size:
                    continue
                rows, cols = shape
                grid: list[list[int]] = []
                agreement_total = 0.0
                weights = [_consensus_weight(candidate, mode, rank) for rank, candidate in enumerate(selected, start=1)]
                for row_idx in range(rows):
                    row: list[int] = []
                    for col_idx in range(cols):
                        counts: Counter[int] = Counter()
                        for candidate, weight in zip(selected, weights, strict=False):
                            counts[int(candidate["grid"][row_idx][col_idx])] += float(weight)
                        total = sum(counts.values()) or 1.0
                        color, vote = counts.most_common(1)[0]
                        row.append(int(color))
                        agreement_total += float(vote) / float(total)
                    grid.append(row)
                key = _grid_key(grid)
                if key in seen:
                    continue
                seen.add(key)
                agreement = agreement_total / float(max(1, rows * cols))
                score_values = [_candidate_float(candidate, "score", float("-inf")) for candidate in selected]
                beam_values = [_candidate_float(candidate, "beam_logprob", float("-inf")) for candidate in selected]
                emitted.append(
                    {
                        "grid": grid,
                        "occurrence_count": sum(weights),
                        "source_view_count": len(selected),
                        "source_views": [],
                        "score": max(score_values) if score_values else 0.0,
                        "beam_logprob": max(beam_values) if beam_values else 0.0,
                        "is_consensus": True,
                        "consensus_source": "existing" if key in existing_keys else "new",
                        "consensus_top_k": int(top_k),
                        "consensus_weight_mode": mode,
                        "consensus_group_size": len(selected),
                        "consensus_agreement": float(agreement),
                        "consensus_matches_existing": key in existing_keys,
                    }
                )
    return emitted


def _rank_hybrid_raw_slot2(candidates: list[dict[str, Any]], exclude_key: tuple[tuple[int, ...], ...]) -> list[dict[str, Any]]:
    raw_candidates = [
        candidate
        for candidate in candidates
        if not bool(candidate.get("is_consensus")) and is_grid(candidate.get("grid")) and _grid_key(candidate["grid"]) != exclude_key
    ]
    return sorted(
        raw_candidates,
        key=lambda item: (
            float(item.get("_giotto_occurrence_rankpct", 0.0))
            + 0.1 * float(item.get("_giotto_score_per_cell_rankpct", 0.0)),
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "score"),
            _candidate_float(item, "beam_logprob"),
        ),
        reverse=True,
    )


def _rank_hybrid_low_occurrence_raw_slot2(
    candidates: list[dict[str, Any]],
    exclude_key: tuple[tuple[int, ...], ...],
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    raw_candidates = [
        candidate
        for candidate in candidates
        if not bool(candidate.get("is_consensus"))
        and is_grid(candidate.get("grid"))
        and _grid_key(candidate["grid"]) != exclude_key
        and 0.0 < _candidate_float(candidate, "occurrence_count", 0.0)
        <= float(settings.hybrid_slot2_low_occurrence_max_occurrence)
        and _candidate_float(candidate, "_giotto_score_per_cell_rankpct", 0.0)
        >= settings.hybrid_slot2_low_occurrence_min_score_per_cell_rankpct
        and _candidate_float(candidate, "_giotto_beam_logprob_rankpct", 0.0)
        >= settings.hybrid_slot2_low_occurrence_min_beam_rankpct
    ]
    return sorted(
        raw_candidates,
        key=lambda item: (
            float(item.get("_giotto_occurrence_rankpct", 0.0))
            + 0.1 * float(item.get("_giotto_score_per_cell_rankpct", 0.0)),
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "score"),
            _candidate_float(item, "beam_logprob"),
        ),
        reverse=True,
    )


def _rank_hybrid_near_top1_raw_slot2(
    candidates: list[dict[str, Any]],
    first: dict[str, Any],
    current_second: dict[str, Any] | None,
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    first_grid = first.get("grid")
    if not is_grid(first_grid):
        return []
    first_key = _grid_key(first_grid)
    current_key = _grid_key(current_second["grid"]) if current_second is not None and is_grid(current_second.get("grid")) else None
    current_similarity = (
        _same_shape_pixel_similarity(current_second.get("grid"), first_grid)
        if current_second is not None and is_grid(current_second.get("grid"))
        else 0.0
    )
    raw_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        if bool(candidate.get("is_consensus")) or not is_grid(candidate.get("grid")):
            continue
        candidate_key = _grid_key(candidate["grid"])
        if candidate_key == first_key or (current_key is not None and candidate_key == current_key):
            continue
        similarity = _same_shape_pixel_similarity(candidate["grid"], first_grid)
        candidate["_giotto_same_shape_top1_similarity"] = similarity
        if similarity < settings.hybrid_slot2_near_top1_min_similarity:
            continue
        if similarity - current_similarity < settings.hybrid_slot2_near_top1_min_similarity_gain_vs_current:
            continue
        if _candidate_float(candidate, "occurrence_count", 0.0) < float(settings.hybrid_slot2_near_top1_min_occurrence):
            continue
        if (
            _candidate_float(candidate, "_giotto_beam_logprob_rankpct", 0.0)
            < settings.hybrid_slot2_near_top1_min_beam_rankpct
        ):
            continue
        raw_candidates.append(candidate)
    return sorted(
        raw_candidates,
        key=lambda item: (
            _candidate_float(item, "_giotto_same_shape_top1_similarity"),
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "_giotto_beam_logprob_rankpct"),
            _candidate_float(item, "score"),
        ),
        reverse=True,
    )


def _rank_hybrid_weak_raw_slot2(
    candidates: list[dict[str, Any]],
    first: dict[str, Any],
    current_second: dict[str, Any],
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    first_grid = first.get("grid")
    current_grid = current_second.get("grid")
    if not (is_grid(first_grid) and is_grid(current_grid)):
        return []
    first_key = _grid_key(first_grid)
    current_key = _grid_key(current_grid)
    current_occurrence = _candidate_float(current_second, "occurrence_count", 0.0)
    current_score_pct = _candidate_float(current_second, "_giotto_score_per_cell_rankpct", 0.0)
    current_similarity = _candidate_float(current_second, "_giotto_same_shape_top1_similarity", 0.0)
    if current_occurrence > float(settings.hybrid_slot2_weak_raw_max_current_occurrence):
        return []

    raw_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        if bool(candidate.get("is_consensus")) or not is_grid(candidate.get("grid")):
            continue
        candidate_key = _grid_key(candidate["grid"])
        if candidate_key == first_key or candidate_key == current_key:
            continue
        occurrence = _candidate_float(candidate, "occurrence_count", 0.0)
        if occurrence < float(settings.hybrid_slot2_weak_raw_min_occurrence):
            continue
        if occurrence < settings.hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current * max(1.0, current_occurrence):
            continue
        if (
            _candidate_float(candidate, "_giotto_score_per_cell_rankpct", 0.0) - current_score_pct
            < settings.hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current
        ):
            continue
        if (
            _candidate_float(candidate, "_giotto_same_shape_top1_similarity", 0.0) - current_similarity
            < settings.hybrid_slot2_weak_raw_min_similarity_gain_vs_current
        ):
            continue
        raw_candidates.append(candidate)

    return sorted(
        raw_candidates,
        key=lambda item: (
            _candidate_float(item, "_giotto_occurrence_rankpct")
            + 0.1 * _candidate_float(item, "_giotto_score_per_cell_rankpct"),
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "score"),
            _candidate_float(item, "beam_logprob"),
        ),
        reverse=True,
    )


def _rank_beam_then_similarity_slot2(
    candidates: list[dict[str, Any]],
    first_key: tuple[tuple[int, ...], ...],
) -> list[dict[str, Any]]:
    raw_candidates = [
        candidate
        for candidate in candidates
        if not bool(candidate.get("is_consensus"))
        and is_grid(candidate.get("grid"))
        and _grid_key(candidate["grid"]) != first_key
    ]
    return sorted(
        raw_candidates,
        key=lambda item: (
            _candidate_float(item, "_giotto_beam_logprob_rankpct", 0.0),
            _candidate_float(item, "beam_logprob", 0.0),
            _candidate_float(item, "occurrence_count", 0.0),
            _candidate_float(item, "score", 0.0),
        ),
        reverse=True,
    )


def _rank_similarity_override_slot2(
    candidates: list[dict[str, Any]],
    first_key: tuple[tuple[int, ...], ...],
    current_key: tuple[tuple[int, ...], ...] | None,
) -> list[dict[str, Any]]:
    raw_candidates = [
        candidate
        for candidate in candidates
        if not bool(candidate.get("is_consensus"))
        and is_grid(candidate.get("grid"))
        and _grid_key(candidate["grid"]) != first_key
        and (current_key is None or _grid_key(candidate["grid"]) != current_key)
        and _candidate_float(candidate, "occurrence_count", 0.0) >= 4.0
        and _candidate_float(candidate, "_giotto_same_shape_top1_similarity", 0.0) >= 0.98
    ]
    return sorted(
        raw_candidates,
        key=lambda item: (
            _candidate_float(item, "_giotto_same_shape_top1_similarity", 0.0),
            _candidate_float(item, "_giotto_occurrence_rankpct", 0.0),
            _candidate_float(item, "_giotto_score_per_cell_rankpct", 0.0),
            _candidate_float(item, "_giotto_beam_logprob_rankpct", 0.0),
            _candidate_float(item, "occurrence_count", 0.0),
        ),
        reverse=True,
    )


def _select_beam_then_similarity_slot2_candidates(
    ranked_candidates: list[dict[str, Any]],
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    raw_order = select_top_candidates(ranked_candidates, max(settings.return_top_k, len(ranked_candidates) or 1))
    if not raw_order:
        return []
    first = raw_order[0]
    first_grid = first.get("grid")
    if not is_grid(first_grid):
        return select_top_candidates(ranked_candidates, settings.return_top_k)
    first_key = _grid_key(first_grid)

    _annotate_hybrid_rank_features(raw_order)
    _annotate_hybrid_similarity_features(raw_order, first_grid)

    beam_order = _rank_beam_then_similarity_slot2(raw_order, first_key)
    order: list[dict[str, Any]] = [first] + beam_order
    selected = select_top_candidates(order, settings.return_top_k)
    if len(selected) >= 2 and is_grid(selected[1].get("grid")):
        current_second = selected[1]
        current_occurrence = _candidate_float(current_second, "occurrence_count", 0.0)
        current_similarity = _candidate_float(current_second, "_giotto_same_shape_top1_similarity", 0.0)
        current_key = _grid_key(current_second["grid"])
        if current_occurrence <= 1.0:
            for candidate in _rank_similarity_override_slot2(raw_order, first_key, current_key):
                if (
                    _candidate_float(candidate, "_giotto_same_shape_top1_similarity", 0.0)
                    - current_similarity
                    < 0.05
                ):
                    continue
                candidate["selection_reason"] = "beam_similarity_low_occurrence_override"
                replacement_order = [selected[0], candidate] + [
                    item
                    for item in selected[1:]
                    if not is_grid(item.get("grid")) or _grid_key(item["grid"]) != _grid_key(candidate["grid"])
                ]
                selected = select_top_candidates(replacement_order + order, settings.return_top_k)
                break

    for idx, candidate in enumerate(selected, start=1):
        candidate["rerank_policy"] = settings.rerank_policy
        if candidate.get("selection_reason") != "beam_similarity_low_occurrence_override":
            candidate["selection_reason"] = (
                "beam_similarity_slot1_occurrence" if idx == 1 else "beam_similarity_slot2_beam"
            )
    return selected


def _rank_hybrid_small_consensus_raw_slot2(
    candidates: list[dict[str, Any]],
    first: dict[str, Any],
    current_second: dict[str, Any],
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    first_grid = first.get("grid")
    current_grid = current_second.get("grid")
    if not (is_grid(first_grid) and is_grid(current_grid)):
        return []
    if not bool(current_second.get("is_consensus")):
        return []
    if _candidate_float(current_second, "consensus_group_size", 0.0) > float(
        settings.hybrid_slot2_small_consensus_max_group_size
    ):
        return []
    if _candidate_float(current_second, "consensus_agreement", 0.0) < settings.hybrid_slot2_small_consensus_min_agreement:
        return []

    first_key = _grid_key(first_grid)
    current_key = _grid_key(current_grid)
    raw_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        if bool(candidate.get("is_consensus")) or not is_grid(candidate.get("grid")):
            continue
        candidate_key = _grid_key(candidate["grid"])
        if candidate_key == first_key or candidate_key == current_key:
            continue
        if _candidate_float(candidate, "occurrence_count", 0.0) < float(
            settings.hybrid_slot2_small_consensus_raw_min_occurrence
        ):
            continue
        if (
            _candidate_float(candidate, "_giotto_occurrence_rankpct", 0.0)
            < settings.hybrid_slot2_small_consensus_raw_min_occurrence_rankpct
        ):
            continue
        if (
            _candidate_float(candidate, "_giotto_beam_logprob_rankpct", 0.0)
            < settings.hybrid_slot2_small_consensus_raw_min_beam_rankpct
        ):
            continue
        if (
            _candidate_float(candidate, "_giotto_same_shape_top1_similarity", 0.0)
            > settings.hybrid_slot2_small_consensus_raw_max_similarity_to_top1
        ):
            continue
        raw_candidates.append(candidate)

    return sorted(
        raw_candidates,
        key=lambda item: (
            _candidate_float(item, "_giotto_occurrence_rankpct")
            + 0.1 * _candidate_float(item, "_giotto_beam_logprob_rankpct"),
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "score"),
            _candidate_float(item, "beam_logprob"),
        ),
        reverse=True,
    )


def _rank_hybrid_consensus_slot2(
    candidates: list[dict[str, Any]],
    exclude_key: tuple[tuple[int, ...], ...],
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    consensus_candidates = [
        candidate
        for candidate in candidates
        if bool(candidate.get("is_consensus"))
        and is_grid(candidate.get("grid"))
        and _grid_key(candidate["grid"]) != exclude_key
        and _candidate_float(candidate, "consensus_agreement") >= settings.hybrid_slot2_consensus_min_agreement
        and _candidate_float(candidate, "consensus_group_size") >= settings.hybrid_slot2_consensus_min_group_size
    ]
    group_sizes = [_candidate_float(candidate, "consensus_group_size") for candidate in consensus_candidates]
    group_rankpct = _rank_pct_high(group_sizes)
    for candidate, pct in zip(consensus_candidates, group_rankpct, strict=False):
        candidate["_giotto_consensus_group_size_rankpct"] = pct
    return sorted(
        consensus_candidates,
        key=lambda item: (
            2.0 * _candidate_float(item, "consensus_agreement")
            + 0.25 * _candidate_float(item, "_giotto_consensus_group_size_rankpct")
            + settings.hybrid_slot2_consensus_score_per_cell_weight
            * _candidate_float(item, "_giotto_score_per_cell_rankpct")
            + settings.hybrid_slot2_consensus_new_bonus * float(item.get("consensus_source") == "new"),
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "score"),
            _candidate_float(item, "beam_logprob"),
        ),
        reverse=True,
    )


def _slot1_guard_allows(
    first: dict[str, Any],
    candidate: dict[str, Any],
    occurrence_rank: int,
    settings: GiottoSettings,
) -> bool:
    if occurrence_rank > settings.hybrid_slot2_slot1_guard_max_occurrence_rank:
        return False

    occurrence = _candidate_float(candidate, "occurrence_count", 0.0)
    first_occurrence = _candidate_float(first, "occurrence_count", 0.0)
    if occurrence < settings.hybrid_slot2_slot1_guard_min_occurrence:
        return False
    if first_occurrence / max(1.0, occurrence) > settings.hybrid_slot2_slot1_guard_max_occ_ratio:
        return False

    score_pct = _candidate_float(candidate, "_giotto_score_per_cell_rankpct", 0.0)
    first_score_pct = _candidate_float(first, "_giotto_score_per_cell_rankpct", 0.0)
    if score_pct < settings.hybrid_slot2_slot1_guard_min_score_per_cell_rankpct:
        return False
    if score_pct - first_score_pct < settings.hybrid_slot2_slot1_guard_min_score_per_cell_delta:
        return False

    beam_pct = _candidate_float(candidate, "_giotto_beam_logprob_rankpct", 0.0)
    if beam_pct < settings.hybrid_slot2_slot1_guard_min_beam_rankpct:
        return False

    return True


def _rank_hybrid_slot1_guard_candidates(
    candidates: list[dict[str, Any]],
    first: dict[str, Any],
    settings: GiottoSettings,
) -> list[dict[str, Any]]:
    first_key = _grid_key(first["grid"]) if is_grid(first.get("grid")) else None
    raw_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        if bool(candidate.get("is_consensus")) or not is_grid(candidate.get("grid")):
            continue
        candidate_key = _grid_key(candidate["grid"])
        if candidate_key == first_key:
            continue
        raw_candidates.append(candidate)

    def _guard_score(item: dict[str, Any]) -> float:
        return (
            settings.hybrid_slot2_slot1_guard_score_weight * _candidate_float(item, "_giotto_score_per_cell_rankpct", 0.0)
            + settings.hybrid_slot2_slot1_guard_occurrence_weight * _candidate_float(item, "_giotto_occurrence_rankpct", 0.0)
            + settings.hybrid_slot2_slot1_guard_beam_weight * _candidate_float(item, "_giotto_beam_logprob_rankpct", 0.0)
        )

    return sorted(
        raw_candidates,
        key=lambda item: (
            _guard_score(item),
            _candidate_float(item, "occurrence_count"),
            _candidate_float(item, "score"),
            _candidate_float(item, "beam_logprob"),
        ),
        reverse=True,
    )


def _select_hybrid_slot2_candidates(ranked_candidates: list[dict[str, Any]], settings: GiottoSettings) -> list[dict[str, Any]]:
    raw_order = select_top_candidates(ranked_candidates, max(settings.return_top_k, len(ranked_candidates) or 1))
    if not raw_order:
        return []
    first = raw_order[0]
    first_grid = first.get("grid")
    if not is_grid(first_grid):
        return select_top_candidates(ranked_candidates, settings.return_top_k)
    first_key = _grid_key(first_grid)

    consensus_candidates = _synthesize_consensus_candidates(raw_order, settings)
    selection_pool = list(raw_order) + consensus_candidates
    _annotate_hybrid_rank_features(selection_pool)

    # Slot 1 Guard / Swap override logic
    if settings.hybrid_slot2_slot1_guard_enabled and len(raw_order) > 1:
        guard_order = _rank_hybrid_slot1_guard_candidates(raw_order, first, settings)
        for candidate in guard_order:
            try:
                occ_rank = raw_order.index(candidate) + 1
            except ValueError:
                occ_rank = 10**9
            if _slot1_guard_allows(first, candidate, occ_rank, settings):
                idx = raw_order.index(candidate)
                first, raw_order[idx] = candidate, first
                first["selection_reason"] = "slot1_guard_override"
                first_grid = first.get("grid")
                first_key = _grid_key(first_grid)
                break
    elif settings.hybrid_slot2_slot1_swap_enabled and len(raw_order) > 1:
        second = raw_order[1]
        occ1 = _candidate_float(first, "occurrence_count", 0.0)
        occ2 = _candidate_float(second, "occurrence_count", 0.0)
        score1 = _candidate_float(first, "_giotto_score_per_cell", -999.0)
        score2 = _candidate_float(second, "_giotto_score_per_cell", -999.0)
        pct1 = _candidate_float(first, "_giotto_score_per_cell_rankpct", 0.0)
        pct2 = _candidate_float(second, "_giotto_score_per_cell_rankpct", 0.0)
        score_diff = score2 - score1
        pct_diff = pct2 - pct1
        occ_ratio = occ1 / max(1.0, occ2)
        if (occ_ratio <= settings.hybrid_slot2_slot1_swap_max_occ_ratio and
            score_diff >= settings.hybrid_slot2_slot1_swap_min_score_diff and
            pct_diff >= settings.hybrid_slot2_slot1_swap_min_pct_diff):
            first, raw_order[1] = second, first
            first["selection_reason"] = "slot1_swap_override"
            first_grid = first.get("grid")
            first_key = _grid_key(first_grid)

    _annotate_hybrid_similarity_features(selection_pool, first_grid)

    raw_fallback = [candidate for candidate in raw_order[1:] if is_grid(candidate.get("grid"))]
    second_occurrence = _candidate_float(raw_fallback[0], "occurrence_count", 0.0) if raw_fallback else 0.0
    first_occurrence = _candidate_float(first, "occurrence_count", 0.0)
    ratio12 = first_occurrence / max(1.0, second_occurrence)

    order: list[dict[str, Any]] = [first]
    raw_score_order = _rank_hybrid_raw_slot2(selection_pool, first_key)
    raw_promoted = raw_score_order[0] if raw_score_order else None
    if (
        raw_promoted is not None
        and ratio12 <= settings.hybrid_slot2_ratio_lte
        and _candidate_float(raw_promoted, "occurrence_count") >= settings.hybrid_slot2_raw_min_occurrence
        and _candidate_float(raw_promoted, "_giotto_score_per_cell_rankpct")
        >= settings.hybrid_slot2_raw_min_score_per_cell_rankpct
    ):
        raw_promoted["selection_reason"] = "hybrid_raw_score_per_cell"
        order.append(raw_promoted)
        order.extend(candidate for candidate in raw_score_order if candidate is not raw_promoted)
        order.extend(raw_fallback)
    else:
        consensus_order = _rank_hybrid_consensus_slot2(selection_pool, first_key, settings)
        for candidate in consensus_order:
            candidate["selection_reason"] = "hybrid_consensus"
        order.extend(consensus_order)
        order.extend(raw_fallback)

    selected = select_top_candidates(order, settings.return_top_k)
    if (
        settings.hybrid_slot2_low_occurrence_override_enabled
        and len(selected) >= 2
        and not bool(selected[1].get("is_consensus"))
    ):
        current_second = selected[1]
        current_key = _grid_key(current_second["grid"]) if is_grid(current_second.get("grid")) else None
        current_occurrence = _candidate_float(current_second, "occurrence_count", 0.0)
        first_score_pct = _candidate_float(first, "_giotto_score_per_cell_rankpct", 0.0)
        current_score_pct = _candidate_float(current_second, "_giotto_score_per_cell_rankpct", 0.0)
        if current_occurrence <= float(settings.hybrid_slot2_low_occurrence_max_current_occurrence):
            for candidate in _rank_hybrid_low_occurrence_raw_slot2(selection_pool, first_key, settings):
                if current_key is not None and _grid_key(candidate["grid"]) == current_key:
                    continue
                candidate_score_pct = _candidate_float(candidate, "_giotto_score_per_cell_rankpct", 0.0)
                if (
                    candidate_score_pct - first_score_pct
                    < settings.hybrid_slot2_low_occurrence_min_score_per_cell_delta
                ):
                    continue
                if (
                    candidate_score_pct - current_score_pct
                    < settings.hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current
                ):
                    continue
                candidate["selection_reason"] = "hybrid_low_occurrence_override"
                replacement_order = [selected[0], candidate] + [
                    item
                    for item in selected[1:]
                    if not is_grid(item.get("grid")) or _grid_key(item["grid"]) != _grid_key(candidate["grid"])
                ]
                selected = select_top_candidates(replacement_order + order, settings.return_top_k)
                break
    if settings.hybrid_slot2_near_top1_override_enabled and len(selected) >= 2:
        current_second = selected[1]
        near_top1_order = _rank_hybrid_near_top1_raw_slot2(selection_pool, first, current_second, settings)
        if near_top1_order:
            candidate = near_top1_order[0]
            candidate["selection_reason"] = "hybrid_near_top1_override"
            replacement_order = [selected[0], candidate] + [
                item
                for item in selected[1:]
                if not is_grid(item.get("grid")) or _grid_key(item["grid"]) != _grid_key(candidate["grid"])
            ]
            selected = select_top_candidates(replacement_order + order, settings.return_top_k)
    if (
        settings.hybrid_slot2_small_consensus_raw_override_enabled
        and len(selected) >= 2
        and bool(selected[1].get("is_consensus"))
    ):
        current_second = selected[1]
        small_consensus_order = _rank_hybrid_small_consensus_raw_slot2(selection_pool, first, current_second, settings)
        if small_consensus_order:
            candidate = small_consensus_order[0]
            candidate["selection_reason"] = "hybrid_small_consensus_raw_override"
            replacement_order = [selected[0], candidate] + [
                item
                for item in selected[1:]
                if not is_grid(item.get("grid")) or _grid_key(item["grid"]) != _grid_key(candidate["grid"])
            ]
            selected = select_top_candidates(replacement_order + order, settings.return_top_k)
    if (
        settings.hybrid_slot2_weak_raw_override_enabled
        and len(selected) >= 2
        and not bool(selected[1].get("is_consensus"))
    ):
        current_second = selected[1]
        weak_raw_order = _rank_hybrid_weak_raw_slot2(selection_pool, first, current_second, settings)
        if weak_raw_order:
            candidate = weak_raw_order[0]
            candidate["selection_reason"] = "hybrid_weak_raw_score_per_cell_override"
            replacement_order = [selected[0], candidate] + [
                item
                for item in selected[1:]
                if not is_grid(item.get("grid")) or _grid_key(item["grid"]) != _grid_key(candidate["grid"])
            ]
            selected = select_top_candidates(replacement_order + order, settings.return_top_k)
    for candidate in selected:
        candidate.setdefault("rerank_policy", settings.rerank_policy)
        candidate.setdefault("hybrid_ratio12", ratio12)
    return selected


def select_giotto_candidates(ranked_candidates: list[dict[str, Any]], settings: GiottoSettings, top_k: int | None = None) -> list[dict[str, Any]]:
    if settings.rerank_policy == "score_first":
        ordered = sorted(
            ranked_candidates,
            key=lambda item: (
                _candidate_float(item, "score", float("-inf")),
                _candidate_float(item, "occurrence_count"),
                _candidate_float(item, "beam_logprob"),
            ),
            reverse=True,
        )
        return select_top_candidates(ordered, top_k or settings.return_top_k)
    if (
        settings.rerank_policy == "beam_then_similarity_slot2"
        and (top_k is None or int(top_k) == int(settings.return_top_k))
    ):
        return _select_beam_then_similarity_slot2_candidates(ranked_candidates, settings)
    if settings.rerank_policy == "hybrid_slot2" and (top_k is None or int(top_k) == int(settings.return_top_k)):
        return _select_hybrid_slot2_candidates(ranked_candidates, settings)
    return select_top_candidates(ranked_candidates, top_k or settings.return_top_k)


def grid_to_legacy_output_text(grid: list[list[int]]) -> str:
    return f"{output_prefix(grid)}{grid_to_string(grid)}."


def _giotto_candidate_metadata(candidate: dict[str, Any], *, rank: int, algorithm: str) -> dict[str, Any]:
    score = candidate.get("selection_score", candidate.get("score"))
    if score is None:
        score = candidate.get("beam_logprob", 0.0)
    try:
        selection_score = float(score)
    except Exception:
        selection_score = 0.0
    return {
        "selection_rank": int(rank),
        "selection_score": selection_score,
        "selection_algorithm": algorithm,
        "giotto_rerank_policy": str(candidate.get("rerank_policy") or ""),
        "giotto_selection_reason": str(candidate.get("selection_reason") or ""),
        "effective_votes": max(1, int(candidate.get("occurrence_count", 1) or 1)),
        "giotto_occurrence_count": int(candidate.get("occurrence_count", 0) or 0),
        "giotto_beam_logprob": float(candidate.get("beam_logprob", 0.0) or 0.0),
        "giotto_beam_logprob_rankpct": float(candidate.get("_giotto_beam_logprob_rankpct", 0.0) or 0.0),
        "giotto_score_per_cell": float(candidate.get("_giotto_score_per_cell", 0.0) or 0.0),
        "giotto_score_per_cell_rankpct": float(candidate.get("_giotto_score_per_cell_rankpct", 0.0) or 0.0),
        "giotto_same_shape_top1_similarity": float(candidate.get("_giotto_same_shape_top1_similarity", 0.0) or 0.0),
        "giotto_scored": not bool(candidate.get("unscored", False)),
        "giotto_source_view_count": int(
            candidate.get("source_view_count", len(candidate.get("source_views") or [])) or 0
        ),
        "giotto_is_consensus": bool(candidate.get("is_consensus", False)),
        "giotto_consensus_source": candidate.get("consensus_source"),
        "giotto_consensus_agreement": candidate.get("consensus_agreement"),
        "giotto_consensus_group_size": candidate.get("consensus_group_size"),
    }


def _giotto_candidate_pool_limit(settings: GiottoSettings) -> int:
    configured = int(settings.candidate_pool_top_k or 0)
    if configured <= 0:
        configured = int(settings.scoring_candidate_limit or 0)
    if configured <= 0:
        configured = int(settings.return_top_k or 2)
    return max(int(settings.return_top_k or 2), configured)


def _resolve_giotto_eval_batch_size(worker_settings: dict[str, Any]) -> int:
    for key in ("giotto_eval_batch_size", "eval_batch_size", "batch_size"):
        try:
            value = int(worker_settings.get(key) or 0)
        except Exception:
            value = 0
        if value > 0:
            return value
    return 1


def _sequence_length(value: Any) -> int:
    shape = getattr(value, "shape", None)
    if shape:
        try:
            return int(shape[-1])
        except Exception:
            pass
    try:
        if hasattr(value, "tolist"):
            value = value.tolist()
    except Exception:
        pass
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], (list, tuple)):
            return len(value[0])
        return len(value)
    return 0


def _estimate_giotto_prompt_tokens(
    tokenizer,
    text: str,
    max_length: int,
    serialization_format: str,
) -> int:
    try:
        payload: Any
        if _uses_giotto_pair_tokenization(serialization_format):
            payload = [(text, "")]
        else:
            payload = text
        encoded = tokenizer(
            payload,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        input_ids = encoded.get("input_ids") if isinstance(encoded, dict) else getattr(encoded, "input_ids", None)
        count = _sequence_length(input_ids)
        if count > 0:
            return max(1, min(int(max_length or count), count))
    except Exception:
        pass
    rough = len(str(text).split())
    if rough <= 0:
        rough = max(1, (len(str(text)) + 3) // 4)
    if max_length and max_length > 0:
        rough = min(int(max_length), rough)
    return max(1, int(rough))


def _giotto_record_token_count(record: dict[str, Any]) -> int:
    try:
        value = int(record.get("prompt_token_count") or 0)
    except Exception:
        value = 0
    return max(1, value)


def _giotto_batch_token_count(records: list[dict[str, Any]]) -> int:
    return sum(_giotto_record_token_count(record) for record in records)


def _giotto_backoff_value(value: int, *, factor: float, minimum: int = 1) -> int:
    current = max(int(minimum), int(value or 0))
    if current <= minimum:
        return current
    reduced = int(math.floor(float(current) * float(factor)))
    if reduced >= current:
        reduced = current - 1
    return max(int(minimum), reduced)


def _next_giotto_generation_batch(
    records: list[dict[str, Any]],
    start: int,
    *,
    eval_batch_size: int,
    use_dynamic_batching: bool,
    max_tokens_per_batch: int,
    dynamic_max_batch_size: int,
) -> list[dict[str, Any]]:
    if start >= len(records):
        return []
    if not use_dynamic_batching:
        fixed_size = max(1, int(eval_batch_size or 1))
        return records[start : start + fixed_size]

    token_budget = max(1, int(max_tokens_per_batch or 1))
    max_prompts = int(dynamic_max_batch_size or 0)
    if max_prompts <= 0:
        max_prompts = max(1, int(eval_batch_size or 1), 64)

    batch: list[dict[str, Any]] = []
    total_tokens = 0
    cursor = start
    while cursor < len(records) and len(batch) < max_prompts:
        record = records[cursor]
        prompt_tokens = _giotto_record_token_count(record)
        if batch and total_tokens + prompt_tokens > token_budget:
            break
        batch.append(record)
        total_tokens += prompt_tokens
        cursor += 1
        if total_tokens >= token_budget:
            break
    return batch or [records[start]]


def _count_giotto_generation_batches(
    records: list[dict[str, Any]],
    start: int,
    *,
    eval_batch_size: int,
    use_dynamic_batching: bool,
    max_tokens_per_batch: int,
    dynamic_max_batch_size: int,
) -> int:
    cursor = start
    count = 0
    while cursor < len(records):
        batch = _next_giotto_generation_batch(
            records,
            cursor,
            eval_batch_size=eval_batch_size,
            use_dynamic_batching=use_dynamic_batching,
            max_tokens_per_batch=max_tokens_per_batch,
            dynamic_max_batch_size=dynamic_max_batch_size,
        )
        cursor += max(1, len(batch))
        count += 1
    return max(1, count)


def _env_bool(name: str, default: bool | None = None) -> bool | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _safe_diagnostics_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in str(value or ""))
    return cleaned.strip("._") or "unknown"


def _latest_run_log_id() -> str | None:
    logs_dir = "run_logs"
    try:
        names = [name for name in os.listdir(logs_dir) if name.endswith(".json")]
    except Exception:
        return None
    candidates: list[tuple[float, str]] = []
    for name in names:
        path = os.path.join(logs_dir, name)
        try:
            candidates.append((os.path.getmtime(path), os.path.splitext(name)[0]))
        except OSError:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _resolve_giotto_diagnostics_dir(settings: GiottoSettings, worker_settings: dict[str, Any]) -> str | None:
    explicit_dir = (
        os.getenv("CODET5_GIOTTO_DIAGNOSTICS_DIR")
        or os.getenv("GIOTTO_DIAGNOSTICS_DIR")
        or str(worker_settings.get("giotto_diagnostics_dir") or "")
        or settings.diagnostics_dir
    )
    explicit_enabled = _env_bool("CODET5_GIOTTO_DIAGNOSTICS_ENABLED", None)
    if explicit_enabled is None:
        explicit_enabled = _env_bool("GIOTTO_DIAGNOSTICS_ENABLED", None)
    enabled = settings.diagnostics_enabled
    if explicit_enabled is not None:
        enabled = explicit_enabled
    if enabled is None:
        enabled = bool(explicit_dir or worker_settings.get("solutions_path"))
    if not enabled:
        return None
    if explicit_dir:
        return explicit_dir
    run_id = (
        str(worker_settings.get("giotto_run_id") or "")
        or os.getenv("ARC_RUN_ID")
        or os.getenv("RUN_ID")
        or _latest_run_log_id()
        or "live"
    )
    return os.path.join("artifacts", "giotto_diagnostics", _safe_diagnostics_name(run_id))


def _jsonable_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except Exception:
        return None
    return numeric if math.isfinite(numeric) else None


def _finite_float_values(values: Any) -> list[float]:
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        values = [values]
    out: list[float] = []
    for value in values:
        numeric = _jsonable_float(value)
        if numeric is not None:
            out.append(numeric)
    return out


def _summary_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "sum": None, "std": None}
    total = sum(values)
    mean = total / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": mean,
        "sum": total,
        "std": math.sqrt(variance),
    }


def _grid_shape_tuple(grid: Any) -> tuple[int, int] | None:
    if not is_grid(grid):
        return None
    return len(grid), len(grid[0]) if grid else 0


def _sorted_grid_colors(grid: Any) -> list[int]:
    if not is_grid(grid):
        return []
    return sorted({int(cell) for row in grid for cell in row})


def _shape_reference(task: dict[str, Any]) -> dict[str, Any]:
    train_output_shapes: list[tuple[int, int]] = []
    train_input_shapes: list[tuple[int, int]] = []
    test_input_shapes: list[tuple[int, int]] = []
    for example in task.get("train") or []:
        input_shape = _grid_shape_tuple(example.get("input")) if isinstance(example, dict) else None
        output_shape = _grid_shape_tuple(example.get("output")) if isinstance(example, dict) else None
        if input_shape is not None:
            train_input_shapes.append(input_shape)
        if output_shape is not None:
            train_output_shapes.append(output_shape)
    for example in task.get("test") or []:
        input_shape = _grid_shape_tuple(example.get("input")) if isinstance(example, dict) else None
        if input_shape is not None:
            test_input_shapes.append(input_shape)
    train_output_counts = Counter(train_output_shapes)
    most_common_train_output_shape = train_output_counts.most_common(1)[0][0] if train_output_counts else None
    return {
        "train_input_shapes": train_input_shapes,
        "train_output_shapes": train_output_shapes,
        "test_input_shapes": test_input_shapes,
        "train_output_shape_counts": train_output_counts,
        "most_common_train_output_shape": most_common_train_output_shape,
    }


def _shape_key(shape: tuple[int, int] | None) -> str | None:
    if shape is None:
        return None
    return f"{shape[0]}x{shape[1]}"


def _shape_context(
    grid: Any,
    *,
    shape_counts: Counter | None = None,
    total_shapes: int = 0,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    shape = _grid_shape_tuple(grid)
    if shape is None:
        return {}
    rows, cols = shape
    shape_count = int(shape_counts.get(shape, 0)) if shape_counts else None
    ref = reference or {}
    train_output_counts = ref.get("train_output_shape_counts")
    if not isinstance(train_output_counts, Counter):
        train_output_counts = Counter()
    train_input_shapes = set(ref.get("train_input_shapes") or [])
    train_output_shapes = set(ref.get("train_output_shapes") or [])
    test_input_shapes = set(ref.get("test_input_shapes") or [])
    most_common_train_output_shape = ref.get("most_common_train_output_shape")
    return {
        "shape": [rows, cols],
        "cell_count": rows * cols,
        "colors": _sorted_grid_colors(grid),
        "color_count": len(_sorted_grid_colors(grid)),
        "shape_occurrence_count": shape_count,
        "shape_occurrence_fraction": (float(shape_count) / float(total_shapes)) if shape_count is not None and total_shapes else None,
        "train_output_shape_count": int(train_output_counts.get(shape, 0)),
        "matches_test_input_shape": shape in test_input_shapes,
        "matches_train_input_shape": shape in train_input_shapes,
        "matches_train_output_shape": shape in train_output_shapes,
        "matches_most_common_train_output_shape": shape == most_common_train_output_shape,
        "most_common_train_output_shape": list(most_common_train_output_shape)
        if isinstance(most_common_train_output_shape, tuple)
        else None,
    }


def _limit_list(items: list[Any], limit: int) -> list[Any]:
    if limit and limit > 0:
        return items[:limit]
    return items


def _candidate_trace(
    candidate: dict[str, Any],
    *,
    rank: int | None = None,
    shape_counts: Counter | None = None,
    total_shapes: int = 0,
    shape_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    beam_values = _finite_float_values(candidate.get("beam_logprobs") or [candidate.get("beam_logprob", 0.0)])
    components = candidate.get("score_components") or []
    component_scores = [
        numeric
        for numeric in (
            _jsonable_float(component.get("loglikelihood")) if isinstance(component, dict) else _jsonable_float(component)
            for component in components
        )
        if numeric is not None
    ]
    trace = {
        "grid": _deep_copy_grid(candidate["grid"]) if is_grid(candidate.get("grid")) else candidate.get("grid"),
        "occurrence_count": int(candidate.get("occurrence_count", 0) or 0),
        "beam_logprob": _jsonable_float(candidate.get("beam_logprob", 0.0)),
        "beam_logprob_stats": _summary_stats(beam_values),
        "score": _jsonable_float(candidate.get("score")),
        "selection_score": _jsonable_float(candidate.get("selection_score", candidate.get("score"))),
        "score_stats": _summary_stats(component_scores),
        "unscored": bool(candidate.get("unscored", False)),
        "source_view_count": int(candidate.get("source_view_count", len(candidate.get("source_views") or [])) or 0),
        "source_views": candidate.get("source_views") or [],
        "rerank_policy": candidate.get("rerank_policy"),
        "selection_reason": candidate.get("selection_reason"),
        "score_per_cell": _jsonable_float(candidate.get("_giotto_score_per_cell")),
        "score_per_cell_rankpct": _jsonable_float(candidate.get("_giotto_score_per_cell_rankpct")),
        "same_shape_top1_similarity": _jsonable_float(candidate.get("_giotto_same_shape_top1_similarity")),
        "occurrence_rankpct": _jsonable_float(candidate.get("_giotto_occurrence_rankpct")),
        "beam_logprob_rankpct": _jsonable_float(candidate.get("_giotto_beam_logprob_rankpct")),
        "is_consensus": bool(candidate.get("is_consensus", False)),
        "consensus_source": candidate.get("consensus_source"),
        "consensus_agreement": _jsonable_float(candidate.get("consensus_agreement")),
        "consensus_group_size": _jsonable_float(candidate.get("consensus_group_size")),
        "consensus_top_k": candidate.get("consensus_top_k"),
        "consensus_weight_mode": candidate.get("consensus_weight_mode"),
        "consensus_matches_existing": candidate.get("consensus_matches_existing"),
    }
    trace.update(
        _shape_context(
            candidate.get("grid"),
            shape_counts=shape_counts,
            total_shapes=total_shapes,
            reference=shape_reference,
        )
    )
    if components:
        trace["score_components"] = [
            {
                "transform": str(component.get("transform", "")),
                "traversal": str(component.get("traversal", "")),
                "loglikelihood": _jsonable_float(component.get("loglikelihood")),
            }
            for component in components
            if isinstance(component, dict)
        ]
    if rank is not None:
        trace["rank"] = int(rank)
    return trace


def _persist_giotto_diagnostics(
    task_key: str,
    state: dict[str, Any],
    settings: GiottoSettings,
    worker_settings: dict[str, Any],
    *,
    raw_candidates: list[dict[str, Any]],
    unique_candidates: list[dict[str, Any]],
    filtered_candidates: list[dict[str, Any]],
    ranked_candidates: list[dict[str, Any]],
    selected_candidates: list[dict[str, Any]],
    candidate_pool: list[dict[str, Any]],
    pool_limit: int,
) -> str | None:
    diagnostics_dir = _resolve_giotto_diagnostics_dir(settings, worker_settings)
    if not diagnostics_dir:
        return None
    os.makedirs(diagnostics_dir, exist_ok=True)
    ranked_rank_by_grid = {
        _grid_key(candidate["grid"]): rank
        for rank, candidate in enumerate(ranked_candidates, start=1)
        if is_grid(candidate.get("grid"))
    }
    ranked_shape_counts = Counter(
        _grid_shape_tuple(candidate.get("grid"))
        for candidate in ranked_candidates
        if _grid_shape_tuple(candidate.get("grid")) is not None
    )
    shape_reference = _shape_reference(state.get("original_task") or {})

    raw_limit = settings.diagnostics_raw_limit
    ranked_limit = settings.diagnostics_ranked_limit
    payload = {
        "schema_version": 2,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_key": task_key,
        "serialization_format": settings.serialization_format,
        "generation": {
            "num_views": settings.generation_num_views,
            "beam_size": settings.generation_beam_size,
            "traversal": settings.generation_traversal,
            "use_dynamic_batching": settings.use_dynamic_batching,
            "max_tokens_per_batch": settings.max_tokens_per_batch,
            "max_batch_size": settings.dynamic_max_batch_size,
            "oom_backoff_factor": settings.dynamic_oom_backoff_factor,
        },
        "scoring": {
            "enabled": settings.scoring_enabled,
            "use_d4": settings.scoring_use_d4,
            "traversals": list(settings.scoring_traversals),
            "candidate_limit": settings.scoring_candidate_limit,
            "batch_size": settings.scoring_batch_size,
            "max_tokens_per_batch": settings.scoring_max_tokens_per_batch,
            "oom_backoff_factor": settings.scoring_oom_backoff_factor,
            "rank_order": ["occurrence_count", "score", "beam_logprob"],
            "rerank_policy": settings.rerank_policy,
            "hybrid_slot2": {
                "ratio_lte": settings.hybrid_slot2_ratio_lte,
                "raw_min_occurrence": settings.hybrid_slot2_raw_min_occurrence,
                "raw_min_score_per_cell_rankpct": settings.hybrid_slot2_raw_min_score_per_cell_rankpct,
                "low_occurrence_override_enabled": settings.hybrid_slot2_low_occurrence_override_enabled,
                "low_occurrence_max_occurrence": settings.hybrid_slot2_low_occurrence_max_occurrence,
                "low_occurrence_max_current_occurrence": (
                    settings.hybrid_slot2_low_occurrence_max_current_occurrence
                ),
                "low_occurrence_min_score_per_cell_rankpct": (
                    settings.hybrid_slot2_low_occurrence_min_score_per_cell_rankpct
                ),
                "low_occurrence_min_score_per_cell_delta": (
                    settings.hybrid_slot2_low_occurrence_min_score_per_cell_delta
                ),
                "low_occurrence_min_score_per_cell_gain_vs_current": (
                    settings.hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current
                ),
                "low_occurrence_min_beam_rankpct": settings.hybrid_slot2_low_occurrence_min_beam_rankpct,
                "near_top1_override_enabled": settings.hybrid_slot2_near_top1_override_enabled,
                "near_top1_min_similarity": settings.hybrid_slot2_near_top1_min_similarity,
                "near_top1_min_similarity_gain_vs_current": (
                    settings.hybrid_slot2_near_top1_min_similarity_gain_vs_current
                ),
                "near_top1_min_occurrence": settings.hybrid_slot2_near_top1_min_occurrence,
                "near_top1_min_beam_rankpct": settings.hybrid_slot2_near_top1_min_beam_rankpct,
                "weak_raw_override_enabled": settings.hybrid_slot2_weak_raw_override_enabled,
                "weak_raw_max_current_occurrence": settings.hybrid_slot2_weak_raw_max_current_occurrence,
                "weak_raw_min_occurrence": settings.hybrid_slot2_weak_raw_min_occurrence,
                "weak_raw_min_occurrence_ratio_vs_current": (
                    settings.hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current
                ),
                "weak_raw_min_score_per_cell_gain_vs_current": (
                    settings.hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current
                ),
                "weak_raw_min_similarity_gain_vs_current": (
                    settings.hybrid_slot2_weak_raw_min_similarity_gain_vs_current
                ),
                "small_consensus_raw_override_enabled": (
                    settings.hybrid_slot2_small_consensus_raw_override_enabled
                ),
                "small_consensus_max_group_size": settings.hybrid_slot2_small_consensus_max_group_size,
                "small_consensus_min_agreement": settings.hybrid_slot2_small_consensus_min_agreement,
                "small_consensus_raw_min_occurrence": (
                    settings.hybrid_slot2_small_consensus_raw_min_occurrence
                ),
                "small_consensus_raw_min_occurrence_rankpct": (
                    settings.hybrid_slot2_small_consensus_raw_min_occurrence_rankpct
                ),
                "small_consensus_raw_min_beam_rankpct": (
                    settings.hybrid_slot2_small_consensus_raw_min_beam_rankpct
                ),
                "small_consensus_raw_max_similarity_to_top1": (
                    settings.hybrid_slot2_small_consensus_raw_max_similarity_to_top1
                ),
                "consensus_min_agreement": settings.hybrid_slot2_consensus_min_agreement,
                "consensus_min_group_size": settings.hybrid_slot2_consensus_min_group_size,
                "consensus_top_k": list(settings.hybrid_slot2_consensus_top_k),
                "consensus_weight_modes": list(settings.hybrid_slot2_consensus_weight_modes),
                "consensus_score_per_cell_weight": settings.hybrid_slot2_consensus_score_per_cell_weight,
                "slot1_swap_enabled": settings.hybrid_slot2_slot1_swap_enabled,
                "slot1_swap_max_occ_ratio": settings.hybrid_slot2_slot1_swap_max_occ_ratio,
                "slot1_swap_min_score_diff": settings.hybrid_slot2_slot1_swap_min_score_diff,
                "slot1_swap_min_pct_diff": settings.hybrid_slot2_slot1_swap_min_pct_diff,
            },
        },
        "counts": {
            "raw": len(raw_candidates),
            "unique": len(unique_candidates),
            "filtered": len(filtered_candidates),
            "ranked": len(ranked_candidates),
            "selected": len(selected_candidates),
            "candidate_pool": len(candidate_pool),
            "candidate_pool_limit": pool_limit,
        },
        "shape_reference": {
            "train_input_shapes": [list(shape) for shape in shape_reference.get("train_input_shapes", [])],
            "train_output_shapes": [list(shape) for shape in shape_reference.get("train_output_shapes", [])],
            "test_input_shapes": [list(shape) for shape in shape_reference.get("test_input_shapes", [])],
            "most_common_train_output_shape": list(shape_reference["most_common_train_output_shape"])
            if isinstance(shape_reference.get("most_common_train_output_shape"), tuple)
            else None,
        },
        "ranked_shape_counts": {
            _shape_key(shape): int(count)
            for shape, count in ranked_shape_counts.items()
            if shape is not None
        },
        "original_task": state.get("original_task") or {},
        "scoring_task": state.get("scoring_task") or state.get("original_task") or {},
        "prompt_preview": state.get("prompt_preview") or "",
        "selected_candidates": [
            _candidate_trace(
                candidate,
                rank=ranked_rank_by_grid.get(_grid_key(candidate["grid"])),
                shape_counts=ranked_shape_counts,
                total_shapes=len(ranked_candidates),
                shape_reference=shape_reference,
            )
            for candidate in selected_candidates
            if is_grid(candidate.get("grid"))
        ],
        "candidate_pool": [
            _candidate_trace(
                candidate,
                rank=ranked_rank_by_grid.get(_grid_key(candidate["grid"])),
                shape_counts=ranked_shape_counts,
                total_shapes=len(ranked_candidates),
                shape_reference=shape_reference,
            )
            for candidate in candidate_pool
            if is_grid(candidate.get("grid"))
        ],
        "ranked_candidates": [
            _candidate_trace(
                candidate,
                rank=rank,
                shape_counts=ranked_shape_counts,
                total_shapes=len(ranked_candidates),
                shape_reference=shape_reference,
            )
            for rank, candidate in enumerate(_limit_list(ranked_candidates, ranked_limit), start=1)
            if is_grid(candidate.get("grid"))
        ],
    }
    if settings.diagnostics_include_raw:
        payload["raw_candidates"] = [
            _candidate_trace(candidate)
            for candidate in _limit_list(raw_candidates, raw_limit)
            if is_grid(candidate.get("grid"))
        ]
    safe_task_key = _safe_diagnostics_name(task_key)
    path = os.path.join(diagnostics_dir, f"{safe_task_key}.json")
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
    os.replace(tmp_path, path)
    return path


def _is_giotto_oom_error(exc: BaseException) -> bool:
    if torch is not None:
        oom_error = getattr(torch, "OutOfMemoryError", None)
        if oom_error is not None and isinstance(exc, oom_error):
            return True
    message = str(exc).lower()
    return "out of memory" in message or "cuda oom" in message or "torch.outofmemoryerror" in message


def _clear_giotto_cuda_cache() -> None:
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_giotto_payloads_inference(
    model,
    tokenizer,
    device,
    payloads_by_key: dict[str, dict[str, Any]],
    worker_settings: dict[str, Any],
) -> dict[str, Any]:
    log_prefix = str(worker_settings.get("giotto_log_prefix") or "")

    def _log(message: str) -> None:
        print(f"{log_prefix}{message}", flush=True)

    settings = GiottoSettings.from_model_settings(
        {
            "general": {
                "max_input_length": worker_settings.get("max_input_length"),
                "max_target_length": worker_settings.get("max_target_length"),
                "max_generation_length": worker_settings.get("max_generation_length"),
            },
            "inference": {
                "max_generation_length": worker_settings.get("max_generation_length"),
                "num_beams": worker_settings.get("num_beams"),
                "use_dynamic_batching": worker_settings.get("use_dynamic_batching"),
                "max_tokens_per_batch": worker_settings.get("max_tokens_per_batch"),
                "dynamic_max_batch_size": worker_settings.get(
                    "dynamic_max_batch_size",
                    worker_settings.get("giotto_max_batch_size"),
                ),
                "oom_backoff_factor": worker_settings.get(
                    "giotto_oom_backoff_factor",
                    worker_settings.get("oom_backoff_factor"),
                ),
                "giotto": worker_settings.get("giotto") or worker_settings.get("giotti"),
            },
        }
    )
    eval_batch_size = _resolve_giotto_eval_batch_size(worker_settings)
    validate_giotto_tokenizer_compatibility(tokenizer, settings.serialization_format)
    eos_token_ids = _giotto_eos_token_ids(tokenizer)

    task_state: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for task_key, payload in payloads_by_key.items():
        if not isinstance(payload, dict):
            continue
        original_task = payload.get("original_task") or {}
        scoring_task = payload.get("scoring_task") or payload.get("full_task") or original_task
        views = payload.get("views") or []
        tasks = payload.get("tasks") or []
        prompt_preview = (
            format_task_prompt(original_task, settings.generation_traversal, settings.serialization_format)
            if original_task
            else ""
        )
        task_state[task_key] = {
            "original_task": original_task,
            "scoring_task": scoring_task,
            "prompt_preview": prompt_preview,
            "raw_candidates": [],
        }
        for task_view, view_meta in zip(tasks, views, strict=False):
            traversal = view_meta.get("traversal", settings.generation_traversal)
            prompt_text = format_task_prompt(task_view, traversal, settings.serialization_format)
            task_state[task_key]["prompt_preview"] = prompt_text
            records.append(
                {
                    "task_key": task_key,
                    "task_view": task_view,
                    "view_meta": view_meta,
                    "prompt_text": prompt_text,
                }
            )

    use_dynamic_batching = bool(settings.use_dynamic_batching and settings.max_tokens_per_batch > 0)
    dynamic_max_batch_size = int(settings.dynamic_max_batch_size or 0)
    if use_dynamic_batching and dynamic_max_batch_size <= 0:
        dynamic_max_batch_size = max(1, eval_batch_size, 64)
    dynamic_token_budget = int(settings.max_tokens_per_batch or 0)
    if use_dynamic_batching:
        for record in records:
            record["prompt_token_count"] = _estimate_giotto_prompt_tokens(
                tokenizer,
                str(record["prompt_text"]),
                settings.max_input_length,
                settings.serialization_format,
            )

    batching_desc = f"eval_batch_size={eval_batch_size}"
    if use_dynamic_batching:
        batching_desc += (
            f", dynamic_tokens={dynamic_token_budget}, "
            f"dynamic_max_batch_size={dynamic_max_batch_size}"
        )
    _log(
        f"[Giotto] Batched generation: {len(records)} view prompt(s) across "
        f"{len(task_state)} task item(s), {batching_desc}",
    )

    start = 0
    completed_batches = 0
    dynamic_oom_count = 0
    initial_dynamic_token_budget = dynamic_token_budget
    initial_dynamic_max_batch_size = dynamic_max_batch_size
    while start < len(records):
        batch_records = _next_giotto_generation_batch(
            records,
            start,
            eval_batch_size=eval_batch_size,
            use_dynamic_batching=use_dynamic_batching,
            max_tokens_per_batch=dynamic_token_budget,
            dynamic_max_batch_size=dynamic_max_batch_size,
        )
        remaining_batches = _count_giotto_generation_batches(
            records,
            start,
            eval_batch_size=eval_batch_size,
            use_dynamic_batching=use_dynamic_batching,
            max_tokens_per_batch=dynamic_token_budget,
            dynamic_max_batch_size=dynamic_max_batch_size,
        )
        total_batches = completed_batches + remaining_batches
        batch_task_keys = sorted({str(record.get("task_key")) for record in batch_records})
        batch_token_count = _giotto_batch_token_count(batch_records) if use_dynamic_batching else None
        token_suffix = (
            f" tokens={batch_token_count}/{dynamic_token_budget}"
            if batch_token_count is not None
            else ""
        )
        _log(
            f"[Giotto] Inference batch {completed_batches + 1}/{total_batches}: "
            f"prompts {start + 1}-{start + len(batch_records)}/{len(records)} "
            f"batch_size={len(batch_records)}{token_suffix} tasks={','.join(batch_task_keys)}",
        )
        prompt_texts = [str(record["prompt_text"]) for record in batch_records]
        model_inputs = None
        generated = None
        try:
            model_inputs = _encode_texts(
                tokenizer,
                prompt_texts,
                settings.max_input_length,
                device,
                settings.serialization_format,
            )
            with torch.no_grad():
                generated = model.generate(
                    **model_inputs,
                    max_new_tokens=settings.max_generation_length,
                    num_beams=settings.generation_beam_size,
                    num_return_sequences=settings.generation_beam_size,
                    early_stopping=True,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                    eos_token_id=eos_token_ids,
                )
        except Exception as exc:
            if use_dynamic_batching and len(batch_records) > 1 and _is_giotto_oom_error(exc):
                previous_budget = dynamic_token_budget
                previous_max_batch_size = dynamic_max_batch_size
                dynamic_token_budget = _giotto_backoff_value(
                    dynamic_token_budget,
                    factor=settings.dynamic_oom_backoff_factor,
                    minimum=1,
                )
                dynamic_max_batch_size = _giotto_backoff_value(
                    dynamic_max_batch_size,
                    factor=settings.dynamic_oom_backoff_factor,
                    minimum=1,
                )
                dynamic_oom_count += 1
                model_inputs = None
                generated = None
                _clear_giotto_cuda_cache()
                _log(
                    f"[Giotto] CUDA OOM during inference batch {completed_batches + 1}; "
                    f"retrying same prompts with dynamic_tokens={dynamic_token_budget} "
                    f"(was {previous_budget}) and dynamic_max_batch_size={dynamic_max_batch_size} "
                    f"(was {previous_max_batch_size}); "
                    f"backoff_factor={settings.dynamic_oom_backoff_factor:.3g}",
                )
                continue
            if eval_batch_size > 1 and _is_giotto_oom_error(exc):
                next_batch_size = max(1, eval_batch_size // 2)
                model_inputs = None
                generated = None
                _clear_giotto_cuda_cache()
                _log(
                    f"[Giotto] CUDA OOM during inference batch {completed_batches + 1}; "
                    f"retrying same prompts with eval_batch_size={next_batch_size}",
                )
                eval_batch_size = next_batch_size
                continue
            raise
        sequences = getattr(generated, "sequences", None)
        if sequences is None:
            model_inputs = None
            generated = None
            _clear_giotto_cuda_cache()
            start += len(batch_records)
            completed_batches += 1
            continue
        sequence_scores = getattr(generated, "sequences_scores", None)
        returns_per_prompt = max(1, len(sequences) // max(1, len(batch_records)))
        for idx, sequence in enumerate(sequences):
            record_idx = min(len(batch_records) - 1, idx // returns_per_prompt)
            record = batch_records[record_idx]
            task_key = str(record["task_key"])
            view_meta = record.get("view_meta") or {}
            tokens = sequence.tolist() if hasattr(sequence, "tolist") else list(sequence)
            parsed = parse_candidate_token_ids(
                tokenizer,
                tokens,
                view_meta.get("traversal", settings.generation_traversal),
                settings.serialization_format,
            )
            if not is_grid(parsed):
                continue
            original_grid = invert_view_on_output(parsed, view_meta)
            beam_logprob = float(sequence_scores[idx].item()) if sequence_scores is not None else 0.0
            source_view = dict(view_meta)
            source_view["beam_logprob"] = beam_logprob
            source_view["beam_rank"] = int(idx % returns_per_prompt)
            task_state.setdefault(task_key, {}).setdefault("raw_candidates", []).append(
                {
                    "grid": original_grid,
                    "occurrence_count": 1,
                    "beam_logprob": beam_logprob,
                    "beam_logprobs": [beam_logprob],
                    "source_views": [source_view],
                }
            )
        sequence_scores = None
        sequences = None
        model_inputs = None
        generated = None
        _clear_giotto_cuda_cache()
        start += len(batch_records)
        completed_batches += 1

    results: dict[str, Any] = {}
    for task_key, state in task_state.items():
        original_task = state.get("original_task") or {}
        scoring_task = state.get("scoring_task") or original_task
        raw_candidates = state.get("raw_candidates") or []
        candidates = deduplicate_candidates(raw_candidates)
        filtered = filter_candidates(scoring_task, candidates) if settings.filtering_enabled else list(candidates)
        ranked_pool = filtered if (filtered or not settings.filtering_fallback_enabled) else candidates
        if settings.scoring_enabled and ranked_pool:
            ranked = score_candidates(scoring_task, ranked_pool, model, tokenizer, device, settings)
        else:
            ranked = sorted(
                ranked_pool,
                key=lambda item: (
                    int(item.get("occurrence_count", 0)),
                    float(item.get("beam_logprob", 0.0)),
                ),
                reverse=True,
            )
        pool_limit = _giotto_candidate_pool_limit(settings)
        selected = select_giotto_candidates(ranked, settings)
        candidate_pool = select_top_candidates(selected + select_top_candidates(ranked, pool_limit), pool_limit)
        selected_grids = [_deep_copy_grid(candidate["grid"]) for candidate in selected if is_grid(candidate.get("grid"))]
        pool_grids = [_deep_copy_grid(candidate["grid"]) for candidate in candidate_pool if is_grid(candidate.get("grid"))]
        diagnostics_path = None
        try:
            diagnostics_path = _persist_giotto_diagnostics(
                task_key,
                state,
                settings,
                worker_settings,
                raw_candidates=raw_candidates,
                unique_candidates=candidates,
                filtered_candidates=filtered,
                ranked_candidates=ranked,
                selected_candidates=selected,
                candidate_pool=candidate_pool,
                pool_limit=pool_limit,
            )
        except Exception as exc:
            _log(f"[Giotto] Warning: failed to write diagnostics for {task_key}: {exc}")
        if diagnostics_path:
            _log(f"[Giotto] Diagnostics {task_key}: {diagnostics_path}")
        texts = [grid_to_legacy_output_text(grid) for grid in selected_grids]
        if not texts:
            texts = [""]
        candidate_metadata: list[dict[str, Any]] = []
        dynamic_batching_metadata: dict[str, Any] | None = None
        if use_dynamic_batching:
            dynamic_batching_metadata = {
                "enabled": True,
                "initial_max_tokens_per_batch": initial_dynamic_token_budget,
                "effective_max_tokens_per_batch": dynamic_token_budget,
                "initial_max_batch_size": initial_dynamic_max_batch_size,
                "effective_max_batch_size": dynamic_max_batch_size,
                "oom_backoff_factor": settings.dynamic_oom_backoff_factor,
                "oom_count": dynamic_oom_count,
            }
        for rank, candidate in enumerate(selected, start=1):
            candidate.setdefault("rerank_policy", settings.rerank_policy)
            metadata = _giotto_candidate_metadata(
                candidate,
                rank=rank,
                algorithm="giotto_teacher_forced_rerank" if settings.scoring_enabled else "giotto_generation_rank",
            )
            if dynamic_batching_metadata is not None:
                metadata["giotto_dynamic_batching"] = dict(dynamic_batching_metadata)
            metadata["candidate_pool_grids"] = [_deep_copy_grid(grid) for grid in pool_grids]
            metadata["candidate_pool_size"] = len(pool_grids)
            metadata["candidate_pool_limit"] = pool_limit
            if diagnostics_path:
                metadata["giotto_diagnostics_path"] = diagnostics_path
            candidate_metadata.append(metadata)
        _log(
            f"[Giotto] Candidates {task_key}: raw={len(raw_candidates)} unique={len(candidates)} "
            f"filtered={len(filtered)} ranked={len(ranked)} selected={len(selected_grids)} "
            f"pool={len(pool_grids)}",
        )
        results[task_key] = {
            "prompt": state.get("prompt_preview") or "",
            "texts": texts,
            "predecoded_grids": selected_grids,
            "predecoded_candidate_metadata": candidate_metadata,
            "giotto_dynamic_batching": dynamic_batching_metadata,
            "decoder": {"geom_name": "identity", "colmap_inv": {}},
            "giotto_ranked_candidates": ranked[:pool_limit],
        }
    return results


def run_giotto_batch_inference(
    model,
    tokenizer,
    device,
    payloads_by_key: dict[str, dict[str, Any]],
    worker_settings: dict[str, Any],
) -> dict[str, Any]:
    return _run_giotto_payloads_inference(model, tokenizer, device, payloads_by_key, worker_settings)


def run_giotto_task_inference(
    model,
    tokenizer,
    device,
    task_key: str,
    payload: dict[str, Any],
    worker_settings: dict[str, Any],
) -> dict[str, Any]:
    return _run_giotto_payloads_inference(
        model,
        tokenizer,
        device,
        {task_key: payload if isinstance(payload, dict) else {}},
        worker_settings,
    ).get(task_key, {"prompt": "", "texts": [""], "decoder": {"geom_name": "identity", "colmap_inv": {}}})


# Backward-compatible aliases for the earlier misspelling.
GiottiSettings = GiottoSettings
is_giotti_enabled = is_giotto_enabled
build_giotti_inference_payload = build_giotto_inference_payload
build_giotti_ttt_items = build_giotto_ttt_items
run_giotti_task_inference = run_giotto_task_inference
run_giotti_batch_inference = run_giotto_batch_inference
