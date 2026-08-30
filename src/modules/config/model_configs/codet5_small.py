from __future__ import annotations

import json
import os
from typing import Any

from .. import env as env_mod
from ..model_common import (
    MIN_VOTES_AMBIGUOUS,
    MIN_VOTES_SINGLE_PRED,
    Z_SCORE_THRESHOLD,
    apply_unsloth_config_defaults,
)

def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    if raw is None:
        return default
    text = str(raw).strip()
    return text or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    try:
        return int(raw)
    except Exception:
        return default


def _env_optional_positive_int(name: str) -> int | None:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    try:
        parsed = int(raw)
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    try:
        return float(raw)
    except Exception:
        return default


def _env_json_dict(name: str) -> dict[str, Any] | None:
    raw = os.environ.get(name, getattr(env_mod, "_ENV", {}).get(name))
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(str(raw))
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


_CODET5_TRM_ENABLED = _env_bool("ARC_CODET5_TRM_ENABLED", False)
_CODET5_REFINE_MODE = _env_str(
    "ARC_CODET5_REFINE_MODE",
    "latent" if _CODET5_TRM_ENABLED else "none",
)
_CODET5_MAX_SUPPORT_PAIRS = _env_optional_positive_int("CODET5_MAX_SUPPORT_PAIRS")
_CODET5_SINGLE_CHAR_OUTPUT = _env_bool("CODET5_SINGLE_CHAR_OUTPUT", False)
_SIDECARRANK_AIRV_ENABLED = _env_bool("SIDECARRANK_AIRV_ENABLED", False)
_CODET5_LBR_ENABLED = _env_bool("CODET5_LBR_ENABLED", False)


MODEL_PATH = _env_str("CODET5_SMALL_MODEL_PATH", "/kaggle/input/codet5_small") #"model_fine_tuned"
DEFAULT_ACTIVE = True

MODEL_CONFIG: dict[str, Any] = {
    "general": {
        "model_type": "seq2seq",
        "airv_enabled": True,
        "ttt_enabled": True,
        "prompt_format": _env_str("CODET5_PROMPT_FORMAT", "legacy"),
        "use_notebook_runner": _env_bool("CODET5_USE_NOTEBOOK_RUNNER", False),
        "max_input_length": _env_int("CODET5_MAX_INPUT_LENGTH", 3200),
        "max_target_length": 800,
        "max_generation_length": 800,
        "tie_word_embeddings": False,
        "enable_token_filtering": True,  # Enable token filtering completely for this model
        "tokenizer_dropout": {
            # Pair train/inference rates for implicit grid sweep
            # "_grid_zip_groups": [["train.rate", "inference.rate"]],
            "train": {
                "enabled": True,
                "rate": 0.1,
                "apply_to_labels": False,  # If True, labels are tokenized with same dropout as inputs
            },
            "inference": {
                "enabled": True,
                "rate": 0.05,
            },
        },
    },
    "training": {
        "deduplicate_ttt_keys": [True, False],
        "self_ensemble_count": env_mod.SE,
        "task_group_size": env_mod.GROUP_SIZE,
        "group_itemized_test_items": _env_bool(
            "CODET5_GROUP_ITEMIZED_TEST_ITEMS", False
        ),
        "model_averaging": False,  # Disabled because TTT is disabled (nothing to average)
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "num_train_epochs": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": False,
        "use_bf16": True,
        "use_fp16": False,
        "train_batch_size": 3 if not env_mod.USE_FLAX else 12,  # 5 for lora 3 for full fine-tuning
        "seed": _env_optional_positive_int("CODET5_TRAINING_SEED"),
        # "_grid_zip_groups": [
        #     [
        #         "focal_gamma_start",
        #         "focal_gamma_end",
        #     ]
        # ],
        # "mini_lr_grid": {
        #     "enabled": True,
        #     "metric": ["loss_train_min", "loss_train_final"],
        #     "num_trials": 5,
        #     "min": 2e-6,
        #     "max": 1e-4,
        #     "spacing": "log",
        #     "ttt_items": 512,
        #     "max_steps": 10,
        #     "interpolation": None,
        #     "interpolation_verify": True,
        #     "interpolation_min_rel_distance": 0.05,
        # },
        "trainable_layer_patterns": None,
        "lora": {
            # '_grid_zip_groups': [['r', 'alpha']],
            "enabled": False,
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "bias": "none",
            "task_type": "seq2seq_lm",
            "target_modules": ["q", "v"],
            "modules_to_save": ["lm_head"],
        },
        "target_total_ttt_items": env_mod.TEST_MODE_TTT_ITEMS if env_mod.TEST_MODE else env_mod.GLOBAL_TTT_SAMPLES,
        "max_support_pairs": _env_optional_positive_int("CODET5_TTT_MAX_SUPPORT_PAIRS")
        or _CODET5_MAX_SUPPORT_PAIRS,
        "force_single_char_targets": _env_bool("CODET5_FORCE_SINGLE_CHAR_TARGETS", _CODET5_SINGLE_CHAR_OUTPUT),
        "logging_steps": 10,
        "warmup_ratio": 0.1,
        "dataloader_num_workers": 0,
        "group_by_length": _env_bool("CODET5_GROUP_BY_LENGTH", False),
        "use_torch_compile": False,
        # Loss settings
        # Available loss_variant options: "standard", "focal", "poly_focal"
        "label_smoothing": 0.0,
        "loss_variant": "focal",
        # Focal loss parameters
        "focal_gamma": 1.0,
        "focal_alpha": 0.2,
        # Dice coupling: adds overlap penalty on top of focal/poly_focal loss
        "focal_dice_weight": 0.0,
        # PolyLoss extension params (used when loss_variant='poly_focal')
        "poly_epsilon": 0,  # Weight for polynomial terms; 0 disables
        "poly_degree": 1,  # Number of polynomial terms (1=linear, 2=quadratic, etc.)
        # Token weighting
        "eos_weight": 1.2,
        "position_weight_scheme": "exp",  # 'none' | 'linear' | 'exp'
        "position_weight_max": 1.0,
        "focal_gamma_scaling_enabled": True,
        "focal_gamma_start": 1,
        "focal_gamma_end": 10,
        # Pretraining controls:
        # - Use single file or a directory (directory takes precedence if set)
        # - Optionally cap steps via pretraining_steps (HF max_steps)
        "pretrain_file": None,  # Example: './data/pretrain_smoke.csv'
        "pretrain_dir": os.environ.get("PRETRAINING_DATA_DIR"),
        "pretraining_examples": env_mod.PRETRAINING_EXAMPLES_OVERRIDE,
        "pretraining_steps": env_mod.PRETRAINING_STEPS_OVERRIDE,
        "rearc_pretraining": {
            "enabled": False,
            "exclude": ["ARC-2 eval"],
            "shuffle": True,
            "use_generators": True,
            "augment": True,
            "seed": None,
        },
        "power_sampling": {
            "enabled": False,  # True, True, True]
            "targets": ["ttt", "inference"],
            "power": 1.1,
            "burn_in": 32,
            "seed": None,
            "min_weight": 1e-4,  # [1e-2, 1e-3, 1e-4]
        },
        "add_gradient_noise": False,
        "gradient_noise_scale": 0.00001,
        # Latent mixup blends encoder hidden states across examples, then mixes losses for paired labels.
        "latent_mixup": {
            "enabled": False,  # Enable latent-space mixup during training.
            # Pair alpha/prob list values so implicit grid search stays small.
            # "_grid_zip_groups": [["alpha", "prob"]],
            "alpha": 0.05,  # Beta(alpha, alpha) for mixup interpolation weights.
            "prob": 0.05,  # Probability of applying mixup per batch.
            "min_lambda": 0.0,  # Clamp lower bound for mixup lambda.
            "max_lambda": 0.05,  # Clamp upper bound for mixup lambda.
        },
        "nextlat": {
            "enabled": _env_bool("CODET5_NEXTLAT_ENABLED", _env_bool("NEXTLAT_ENABLED", False)),
            "horizon": _env_int("CODET5_NEXTLAT_HORIZON", _env_int("NEXTLAT_HORIZON", 1)),
            "lambda_h": _env_float("CODET5_NEXTLAT_LAMBDA_H", _env_float("NEXTLAT_LAMBDA_H", 0.25)),
            "use_kl": _env_bool("CODET5_NEXTLAT_USE_KL", _env_bool("NEXTLAT_USE_KL", False)),
            "lambda_kl": _env_float("CODET5_NEXTLAT_LAMBDA_KL", _env_float("NEXTLAT_LAMBDA_KL", 0.0)),
            "kl_temperature": _env_float(
                "CODET5_NEXTLAT_KL_TEMPERATURE",
                _env_float("NEXTLAT_KL_TEMPERATURE", 1.0),
            ),
            "mlp_hidden_mult": _env_float(
                "CODET5_NEXTLAT_MLP_HIDDEN_MULT",
                _env_float("NEXTLAT_MLP_HIDDEN_MULT", 2.0),
            ),
            "dropout": _env_float("CODET5_NEXTLAT_DROPOUT", _env_float("NEXTLAT_DROPOUT", 0.0)),
        },
        "difference_map": {
            "enabled": _env_bool("CODET5_DIFFERENCE_MAP_ENABLED", False),
            "loss_weight": _env_float("CODET5_DIFFERENCE_MAP_LOSS_WEIGHT", 0.2),
            "positive_weight": _env_float("CODET5_DIFFERENCE_MAP_POSITIVE_WEIGHT", 1.0),
            "head_dim": _env_int("CODET5_DIFFERENCE_MAP_HEAD_DIM", 128),
            "dropout": _env_float("CODET5_DIFFERENCE_MAP_DROPOUT", 0.0),
            "weight_sharing": False,
        },
        "grid_features": {
            "enabled": _env_bool("CODET5_GRID_FEATURES_ENABLED", False),
            "loss_weight": _env_float("CODET5_GRID_FEATURES_LOSS_WEIGHT", 0.2),
            "head_dim": _env_int("CODET5_GRID_FEATURES_HEAD_DIM", 256),
            "dropout": _env_float("CODET5_GRID_FEATURES_DROPOUT", 0.0),
            "weight_sharing": False,
        },
        "lbr": {
            "enabled": _CODET5_LBR_ENABLED,
            "depth": _env_int("CODET5_LBR_DEPTH", 1),
            "width": _env_int("CODET5_LBR_WIDTH", 3),
            "router_dim": _env_int("CODET5_LBR_ROUTER_DIM", 128),
            "router_heads": _env_int("CODET5_LBR_ROUTER_HEADS", 4),
            "router_temperature": _env_float("CODET5_LBR_ROUTER_TEMPERATURE", 1.0),
            "sampling_temperature": _env_float("CODET5_LBR_SAMPLING_TEMPERATURE", 1.0),
            "top_k": _env_int("CODET5_LBR_TOP_K", 0),
            "top_p": _env_float("CODET5_LBR_TOP_P", 1.0),
            "router_policy": _env_str("CODET5_LBR_ROUTER_POLICY", "learned"),
            "route_strategy": _env_str("CODET5_LBR_ROUTE_STRATEGY", "argmax"),
            "sample_with_replacement": _env_bool("CODET5_LBR_SAMPLE_WITH_REPLACEMENT", False),
            "router_lr": _env_float("CODET5_LBR_ROUTER_LR", 1e-4),
            "router_loss_weight": _env_float("CODET5_LBR_ROUTER_LOSS_WEIGHT", 1.0),
            "training_positions": _env_int("CODET5_LBR_TRAINING_POSITIONS", 1),
            "force_gold_root": _env_bool("CODET5_LBR_FORCE_GOLD_ROOT", True),
            "seed": _env_optional_positive_int("CODET5_LBR_SEED"),
        },
        "use_swp": False,
        "swp_scale": 0.1,
        "swp_step_interval": 30,
        "swp_apply_at_start": True,
        # "use_swp": [True, False],
        # "swp_scale": [0.1, 0.5, 1.0],
        # "swp_step_interval": [1,5, 10],
        # Refine training configuration
        "refine": {
            "enabled": False,
            "mode": "span_corruption",
            "train_prob": 0.20,  # fraction of TTT rows converted to refine pairs
            "iterative_steps": 8,
            "mask_frac_start": 0.60,
            "mask_frac_end": 0.60,
            "mean_span_len": 1,
            "retry_p_factor": 0.5,
            "retry_p_floor": 0.08,
            "protect_header": True,
            "answer_only": True,
            "place_tag_after_prefix": True,
            "use_time_tag": True,
        },
        # TRM (Tiny Recursive Model) training (deep supervision; trains encoder + TRM module)
        "trm": {
            "enabled": _CODET5_TRM_ENABLED,
            "n_sup": 16,  # Training outer steps (deep supervision; analogous to inference max_steps).
            "n_latent": 2,  # Inner TRM updates per supervision step.
            "num_heads": 8,
            "ff_mult": 4,
            "dropout": 0.0,
            "update_scale": 1.0,
            "max_target_length": 800,
            "label_smoothing": 0.0,
            # New decoder module settings
            "use_decoder_module": False,  # Use simple GRU decoder instead of attention-based TRM
            "freeze_encoder": True,  # Freeze encoder weights (only train TRM decoder)
            "joint_training": True,  # Also train the standard decoder alongside TRM.
            "joint_trm_weight": 0.5,  # TRM loss weight when joint_training is enabled.
            "lr_mult": 100,  # Multiplier on base learning rate for TRM parameters.
            "seed_from_decoder": True,  # Seed TRM latent from decoder hidden states (teacher-forced labels).
            "seed_from_decoder_blend": 1.0,  # Blend decoder seed with TRM init (1.0 = full seed).
        },
        "early_stopping": {
            "enabled": False,
            "accuracy_pct_target": 99.0,
        },
        # Self-TTT: generate labels on held-out augmented TTT prompts, then run a light
        # pseudo-label fine-tuning stage either before or after the normal TTFT stage.
        # label_source="target" is the random-extra-TTT control: randomly select the
        # same configured self-TTT items, skip generation, and train on known labels.
        "self_ttt": {
            "enabled": _env_bool("CODET5_SELF_TTT_ENABLED", True),
            "label_source": _env_str("CODET5_SELF_TTT_LABEL_SOURCE", "target"),
            "position": _env_str("CODET5_SELF_TTT_POSITION", "after"),
            "target_total_items": _env_int("CODET5_SELF_TTT_ITEMS", 200 if env_mod.TEST_MODE else 200),
            "items_per_task": _env_int("CODET5_SELF_TTT_ITEMS_PER_TASK", 2),
            "allow_incorrect_answers": _env_bool("CODET5_SELF_TTT_ALLOW_INCORRECT", False),
            "learning_rate": 4e-6,
            "num_train_epochs": 1,
        },
        # TTRL (after-vote preference fine-tuning) using DPO.
        # Builds (prompt, chosen, rejected) pairs from per-prompt beam sets using vote outcomes:
        #  - chosen: candidate whose decoded grid has the highest vote count (top-1 mode)
        #  - rejected: any invalid candidate (format/invalid grid), else lowest-vote candidate
        # Skips beam sets with <= 1 candidate.
        "ttrl": {
            "enabled": False,
            "priority": 0,  # highest priority wins when multiple models enable TTRL
            "record_candidates": True,  # store raw generations for later pair construction
            "train_on_active_only": True,
            "rerun_inference": True,  # re-run inference on active tasks after DPO
            "max_pairs": 30,  # [20, 100, 256]
            # Optional: override inference items on the *pre-TTRL* pass used to collect candidates.
            # This keeps the initial run fast while allowing the post-TTRL rerun to use the normal inference target.
            # - Set either an absolute total (e.g. 200) or a per-task multiplier (e.g. 2.0).
            "collect_target_total_inference_items": None,  # e.g. 200
            "collect_inference_items_per_task": 1.0,  # e.g. 2.0
            # Optional: filter pairs by top-1 vote count (higher = more likely correct).
            # Use *_exclude_*_pct to keep a "central difficulty" band, e.g.:
            #   exclude top 10% + bottom 20%: (0.10, 0.20) or (10, 20)
            "top1_vote_count_min": None,  # e.g. 2
            "top1_vote_count_max": None,  # e.g. 4
            "top1_vote_count_exclude_top_pct": 0.10,
            "top1_vote_count_exclude_bottom_pct": 0.20,
            "beta": 0.1,  # DPO beta/temperature
            # Training knobs (overrides when set; otherwise inherits standard training settings)
            "learning_rate": 8e-6,
            "weight_decay": 0.0,
            "train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "max_steps": 30,
            "num_train_epochs": 1,
            "logging_steps": 10,
            "seed": None,
            "output_path": None,  # default: f\"{RELOAD_PATH}_ttrl\"
        },
    },
    "inference": {
        "target_total_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS
        if env_mod.TEST_MODE
        else env_mod.GLOBAL_INF_SAMPLES,
        "target_inference_items_per_test_item": _env_optional_positive_int(
            "CODET5_INFERENCE_ITEMS_PER_TEST_ITEM"
        ),
        "max_support_pairs": _env_optional_positive_int("CODET5_INFERENCE_MAX_SUPPORT_PAIRS")
        or _CODET5_MAX_SUPPORT_PAIRS,
        "eval_batch_size": _env_int("CODET5_EVAL_BATCH_SIZE", 100), # 25 if not using TRM  -> can do higher with unsloth
        # zip groups
        # "_grid_zip_groups": [["num_beams", "num_return_sequences"]],
        "num_beams": 4,
        "num_return_sequences": 4,
        "top_k": 50,
        "top_p": 0.95,
        "temperature": 0.0,
        # each generation added to the candidate pool
        "mc_dropout": {
            "enabled": False,
            "passes": 2,
            "seed": None,
        },
        # Generation modes:
        # - standard: normal HF generate; beams/sampling/top-k/top-p as configured.
        # - dfs: depth-first search decoder (uses dfs_* thresholds; falls back to standard if it prunes everything).
        # - diffusion: CoDA-style diffusion decoding (uses diffusion_*/coda_quality_*; falls back if missing).
        # - nvarc_notebook_dfs: local NVARC-style constrained DFS + kgmon rerank.
        "generation_mode": _env_str("CODET5_GENERATION_MODE", "lbr" if _CODET5_LBR_ENABLED else "standard"),
        "lbr": {
            "enabled": _CODET5_LBR_ENABLED,
            "depth": _env_int("CODET5_LBR_DEPTH", 1),
            "width": _env_int("CODET5_LBR_WIDTH", 3),
            "router_dim": _env_int("CODET5_LBR_ROUTER_DIM", 128),
            "router_heads": _env_int("CODET5_LBR_ROUTER_HEADS", 4),
            "router_temperature": _env_float("CODET5_LBR_ROUTER_TEMPERATURE", 1.0),
            "sampling_temperature": _env_float("CODET5_LBR_INFERENCE_TEMPERATURE", _env_float("CODET5_LBR_SAMPLING_TEMPERATURE", 0.0)),
            "top_k": _env_int("CODET5_LBR_TOP_K", 0),
            "top_p": _env_float("CODET5_LBR_TOP_P", 0.95),
            "router_policy": _env_str("CODET5_LBR_ROUTER_POLICY", "learned"),
            "route_strategy": _env_str("CODET5_LBR_ROUTE_STRATEGY", "argmax"),
            "sample_with_replacement": _env_bool("CODET5_LBR_SAMPLE_WITH_REPLACEMENT", False),
            "seed": _env_optional_positive_int("CODET5_LBR_SEED"),
        },
        "force_single_char_decoding": _env_bool("CODET5_FORCE_SINGLE_CHAR_DECODING", _CODET5_SINGLE_CHAR_OUTPUT),
        "single_char_allowed_chars": _env_str("CODET5_SINGLE_CHAR_ALLOWED_CHARS", "0123456789 .\\n"),
        "single_char_min_new_tokens": _env_int("CODET5_SINGLE_CHAR_MIN_NEW_TOKENS", 4),
        "nvarc_notebook_dfs_fallback_mode": _env_str(
            "CODET5_NVARC_NOTEBOOK_DFS_FALLBACK_MODE",
            "standard",
        ).strip().lower(),
        # Refinement mode: "none", "span", "latent", "both"
        # - none: no refinement
        # - span: only span corruption refinement
        # - latent: TRM inference pass (x/y/z recursion)
        # - both: TRM pass THEN span refinement (two-stage)
        "refine_mode": _CODET5_REFINE_MODE,
        # TRM (Tiny Recursive Model) inference
        "trm": {
            "enabled": _CODET5_TRM_ENABLED,
            "max_steps": 4,
            "n_latent": 2,
            "use_halt": False,
            "halt_threshold": 0.99,
            "use_decoder_module": False,  # Use simple GRU decoder instead of attention-based TRM
            "trm_only": False,  # Skip baseline decoder and use TRM-only inference.
            "seed_from_decoder": True,  # Initialize TRM latent from baseline decoder hidden states.
            "seed_from_decoder_blend": 1.0,  # Blend baseline seed with TRM init (1.0 = full seed).
        },
        "grid_features": {
            "enabled": _env_bool("CODET5_GRID_FEATURES_ENABLED", False),
            "rerank_enabled": _env_bool("CODET5_GRID_FEATURE_RERANK_ENABLED", False),
            "dimension_mass": _env_float("CODET5_GRID_FEATURE_DIMENSION_MASS", 0.995),
            "hard_dimensions": _env_bool("CODET5_GRID_FEATURE_HARD_DIMENSIONS", True),
        },
        # Preserve the redundant legacy target prefix (serialized size, H, W,
        # first-seen colors) beside every candidate.  Capture is enabled by
        # default; reranking/filtering remains opt-in so policies can be
        # selected from held-out post-hoc sweeps.
        "legacy_output_metadata": {
            "enabled": _env_bool("CODET5_LEGACY_METADATA_ENABLED", True),
            "capture_token_confidence": _env_bool(
                "CODET5_LEGACY_METADATA_CAPTURE_TOKEN_CONFIDENCE",
                False,
            ),
            "rerank_enabled": _env_bool("CODET5_LEGACY_METADATA_RERANK_ENABLED", False),
            "hard_filter": _env_bool("CODET5_LEGACY_METADATA_HARD_FILTER", False),
            "weights": _env_json_dict("CODET5_LEGACY_METADATA_WEIGHTS"),
        },
        "dfs_min_prob": 0.17,
        "dfs_min_prob_greedy": 0.10,
        "dfs_max_expansions": 50,
        "dfs_suppress_tokens": [],
        "nvarc_notebook_rerank_enabled": _env_bool("CODET5_NVARC_NOTEBOOK_RERANK_ENABLED", False),
        "nvarc_notebook_rerank_candidates": _env_int("CODET5_NVARC_NOTEBOOK_RERANK_CANDIDATES", 4),
        "nvarc_notebook_num_guesses": _env_int("CODET5_NVARC_NOTEBOOK_NUM_GUESSES", 2),
        "nvarc_notebook_rerank_emit_candidates": _env_int(
            "CODET5_NVARC_NOTEBOOK_RERANK_EMIT_CANDIDATES",
            _env_int("CODET5_NVARC_NOTEBOOK_NUM_GUESSES", 2),
        ),
        "nvarc_notebook_selection_algorithm": _env_str(
            "CODET5_NVARC_NOTEBOOK_SELECTION_ALGORITHM",
            "score_kgmon",
        ).strip().lower(),
        "nvarc_notebook_rerank_score_mode": _env_str(
            "CODET5_NVARC_NOTEBOOK_RERANK_SCORE_MODE",
            "full",
        ).strip().lower(),
        "symbolic_filters": {
            "enabled": _env_bool("CODET5_SYMBOLIC_FILTERS_ENABLED", False),
            "fallback_enabled": _env_bool("CODET5_SYMBOLIC_FILTERS_FALLBACK_ENABLED", False),
            "rules": _env_str("CODET5_SYMBOLIC_FILTER_RULES", "zero_violation"),
        },
        "z_score_filtering_threshold": 99999, #Z_SCORE_THRESHOLD,
        "min_votes_for_single_pred_filter": MIN_VOTES_SINGLE_PRED,
        "min_votes_for_ambiguous_filter": MIN_VOTES_AMBIGUOUS,
        "use_mixed_precision_inference": _env_bool("CODET5_USE_MIXED_PRECISION_INFERENCE", True),
        "preview_interval_batches": _env_int("CODET5_PREVIEW_INTERVAL_BATCHES", 1),
        "preview_max_samples": _env_int("CODET5_PREVIEW_MAX_SAMPLES", 2),
        "preview_show_terminal_grid": _env_bool("CODET5_PREVIEW_SHOW_TERMINAL_GRID", True),
        "preview_snippet_chars": _env_int("CODET5_PREVIEW_SNIPPET_CHARS", 160),
        # Diverse beam search settings
        "use_diverse_beam_search": False,  # Disabled for this model (num_beams=1)
        "diverse_num_groups": 2,
        "diverse_penalty": 0.6,
        # GPU OOM handling settings
        "oom_reduction_factor": 0.2,  # Factor to reduce batch size by on OOM
        "min_batch_size": 1,  # Minimum batch size before giving up
        "max_oom_retries": 5,  # Maximum number of OOM retry attempts
        # Post-vote pixel refinement (attempt_2 diversification)
        "vote_refinement": {
            "enabled": False,  # global toggle for emitting a refined attempt_2
            "strategy": "heuristic",  # "heuristic" or "model"
            "heuristic": {
                "max_swap_ratio": 0.03,  # cap swaps at ~3% of pixels
                "high_risk_margin": 0.04,
                "high_risk_share": 0.42,
                "close_runner_margin": 0.03,
                "close_runner_second_share": 0.40,
            },
            "model": {
                "enabled": False,  # set True to use model-based risk instead of heuristic
                "path": "reports/pixel_vote_refinement/model_gb.pkl",
                "threshold": 0.60,  # high threshold to avoid degrading exact-match
                "max_swap_ratio": 0.02,  # keep caps low for safety
                "min_second_share": 0.25,
            },
        },
        "consensus_synthesis": {
            "enabled": _env_bool("CODET5_CONSENSUS_SYNTHESIS_ENABLED", _SIDECARRANK_AIRV_ENABLED),
            "policy": _env_str(
                "CODET5_CONSENSUS_POLICY",
                _env_str("SIDECARRANK_POLICY", "sidecarrank_airv" if _SIDECARRANK_AIRV_ENABLED else "agreement_gate"),
            ).strip().lower(),
            "primary_source": _env_str("CODET5_CONSENSUS_PRIMARY_SOURCE", "codet5").strip().lower(),
            "qwen_top_k": _env_int("CODET5_CONSENSUS_QWEN_TOP_K", 4),
            "codet5_top_k": _env_int("CODET5_CONSENSUS_CODET5_TOP_K", 16),
            "qwen_weight_mode": "rank",
            "codet5_weight_mode": "votes",
            "codet5_min_agreement": _env_float("CODET5_CONSENSUS_CODET5_MIN_AGREEMENT", 0.90),
            "codet5_margin": _env_float("CODET5_CONSENSUS_CODET5_MARGIN", -0.05),
            "min_group_size": _env_int("CODET5_CONSENSUS_MIN_GROUP_SIZE", 2),
            "sidecarrank_filter": _env_str("SIDECARRANK_FILTER", "symbolic"),
            "sidecarrank_mode": _env_str("SIDECARRANK_MODE", "symbolic_vote"),
            "sidecarrank_weights": _env_json_dict("SIDECARRANK_WEIGHTS")
            or _env_json_dict("CODET5_SIDECARRANK_WEIGHTS"),
            "sidecarrank_top_similarity_k": _env_int("SIDECARRANK_TOP_SIMILARITY_K", 16),
            "sidecarrank_feature_limit": _env_int("SIDECARRANK_FEATURE_LIMIT", 0),
            "verbose": _env_bool("CODET5_CONSENSUS_VERBOSE", True),
            "log_task_limit": _env_int("CODET5_CONSENSUS_LOG_TASK_LIMIT", 40),
            "score_if_solutions_available": _env_bool("CODET5_CONSENSUS_SCORE_IF_SOLUTIONS", True),
        },
        "refine": {
            "during": {
                "enabled": False,  # allow inference-time refine (overrides training.refine if desired)
                "iterative_steps": 1,
                "mask_frac_start": 0.60,
                "mask_frac_end": 0.60,
                "mean_span_len": 1,
                "retry_p_factor": 0.5,
                "retry_p_floor": 0.08,
                "top_k": 1,
                "batch_size": 8,
                "debug": True,
            },
            "after_vote": {
                "enabled": False,
                "model_path": None,  # override refine model; defaults to first in MODEL_PATHS or RELOAD_PATH
                "top_k": 2,  # number of top-voted unique predictions to refine per task
                "iterative_steps": 8,
                "mask_frac_start": 0.60,
                "mask_frac_end": 0.40,
                "mean_span_len": 1,
                "retry_p_factor": 0.5,
                "retry_p_floor": 0.08,
                "batch_size": 16,
                "temperature": 0.0,
                "num_beams": 1,
                "top_p": None,
                "replace_original": True,
                "debug": True,
            },
        },
    },
    "ensembling": {
        "enable_self_ensemble": True,
        "enable_model_ensemble": True,
        "enable_run_tracking": True,
        "iterative_ensemble_mode": False,  # False: all at once; True: iterative until convergence
        "reuse_finetuned_base_between_groups": _env_bool(
            "CODET5_REUSE_FINETUNED_BETWEEN_GROUPS",
            True,
        ),
        "airv_last_cycle_only": False,
        # Distinct-data mode: pre-generate enough TTT + inference items once,
        # then split without replacement across ensemble runs.
        # Tested via implicit-grid with [False, True] sweep.
        "use_distinct_ensemble_items": False,
        # Over-generate multiplier to keep enough unique items after dedupe/filtering.
        "ensemble_item_pool_overage": 2.0,
    },
    "scaling": {
        "enabled_default": False,
        "phase_order": ["pretrain", "zero_shot", "airv_only", "ttft_only", "ttft_airv"],
        "phases": {
            "pretrain": {"ttt_enabled": False, "airv_enabled": False},
            "zero_shot": {"ttt_enabled": False, "airv_enabled": False},
            "airv_only": {"ttt_enabled": False, "airv_enabled": True},
            "ttft_only": {"ttt_enabled": True, "airv_enabled": False},
            "ttft_airv": {"ttt_enabled": True, "airv_enabled": True},
        },
        "ood_panel": {
            "enabled": False,
            "resource": "data/ood_panel",
            "target_inference": 20,
        },
    },
}

apply_unsloth_config_defaults(MODEL_CONFIG, env_mod)
