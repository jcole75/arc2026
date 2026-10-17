# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for the normalized latent recurrent Dory architecture."""

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig


@strict
class DoryConfig(PreTrainedConfig):
    model_type = "dory"
    default_theta = 10_000.0

    vocab_size: int = 131072
    hidden_size: int = 2560
    num_hidden_layers: int = 72
    intermediate_size: int = 7168
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"
    # Also normalizes the learned nGPT scales at inference time.
    initializer_range: float = 0.02
    sliding_window: int | None = 1024
    rope_parameters: dict | None = None
    layer_types: list[str] | None = None
    ngpt_alpha_init: float = 0.05
    attention_output_gate_logit_scale_init: float | None = None
    mlp_bias: bool = False
    attention_bias: bool = False
    n_input_layers: int = 0
    n_recurrent_layers: int | None = None
    n_output_layers: int = 0
    n_recurrent_loops: int = 1
    # "last_loop" reuses one cache, overwritten by each recurrent loop.
    recurrent_kv_cache_mode: str = "per_loop"

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = [
                "mlp"
                if i % 2
                else "full_attention"
                if i % 8 == 6
                else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.rope_parameters is None:
            # ARC-2 overlay (10-17): transformers' to_diff_dict() instantiates a default DoryConfig(); it must pass
            # validate_rope, so defaults carry Dory1.0's thetas (1e4 sliding, 1e7 full).
            self.rope_parameters = {
                kind: {
                    "rope_type": "default",
                    "rope_theta": 10000 if kind == "sliding_attention" else 10000000,
                    "partial_rotary_factor": 1.0,
                }
                for kind in ("sliding_attention", "full_attention")
                if kind in self.layer_types
            }
        # ARC-2 overlay (10-17): transformers 5.17 standardizes rope params for EVERY layer type, including "mlp".
        if isinstance(self.rope_parameters, dict) and any(k in self.rope_parameters for k in ("sliding_attention", "full_attention")):
            template = next(v for k, v in self.rope_parameters.items() if k in ("sliding_attention", "full_attention"))
            for kind in set(self.layer_types):
                self.rope_parameters.setdefault(kind, dict(template))
            # transformers 5.17 later hoists rope_theta to the top level and nulls the per-type values on a second
            # standardization pass; keep the originals so attention layers get their own theta (1e4 sliding, 1e7 full).
            object.__setattr__(self, "_arc2_rope_theta", {k: v.get("rope_theta") for k, v in self.rope_parameters.items()
                                                          if isinstance(v, dict) and v.get("rope_theta")})
        if self.n_recurrent_layers is None:
            self.n_recurrent_layers = (
                self.num_hidden_layers - self.n_input_layers - self.n_output_layers
            )
        super().__post_init__(**kwargs)

    def standardize_rope_params(self):
        # ARC-2 overlay (10-17): transformers 5.17's standardization hoists rope_theta to the top level and nulls the
        # per-layer-type values on re-instantiation, losing full_attention's 1e7 theta. Keep the per-type dicts as given.
        if isinstance(self.rope_parameters, dict):
            for v in self.rope_parameters.values():
                if isinstance(v, dict):
                    v.setdefault("rope_type", "default")
            # vLLM 0.30's max-length check reads the top level as a flat rope config (rp["rope_type"]).
            self.rope_parameters.setdefault("rope_type", "default")
            full = self.rope_parameters.get("full_attention") or self.rope_parameters.get("sliding_attention") or {}
            if isinstance(full, dict) and full.get("rope_theta"):
                self.rope_parameters.setdefault("rope_theta", full["rope_theta"])

    def validate_layer_type(self):
        # Each physical block is attention-only or MLP-only.
        valid_types = {"sliding_attention", "full_attention", "mlp"}
        if self.layer_types is None or any(
            kind not in valid_types for kind in self.layer_types
        ):
            raise ValueError(
                "layer_types must be a list of sliding_attention, "
                "full_attention, or mlp"
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")

    def validate_architecture(self):
        if self.layer_types is None or self.n_recurrent_layers is None:
            raise ValueError("Dory layer layout must be initialized")
        partitions = (
            self.n_input_layers,
            self.n_recurrent_layers,
            self.n_output_layers,
        )
        if any(n < 0 for n in partitions) or sum(partitions) != self.num_hidden_layers:
            raise ValueError(
                "Dory input, recurrent, and output layers must sum to num_hidden_layers"
            )
        if self.n_recurrent_loops < 1:
            raise ValueError("n_recurrent_loops must be a positive integer")
        if self.recurrent_kv_cache_mode not in ("per_loop", "last_loop"):
            raise ValueError("recurrent_kv_cache_mode must be per_loop or last_loop")
        if any(
            n <= 0
            for n in (self.head_dim, self.num_attention_heads, self.num_key_value_heads)
        ):
            raise ValueError("Attention dimensions must be positive integers")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.initializer_range <= 0:
            raise ValueError("initializer_range must be positive")
        if "sliding_attention" in self.layer_types and (
            self.sliding_window is None or self.sliding_window <= 0
        ):
            raise ValueError("sliding_window must be a positive integer")
        if self.attention_bias or self.mlp_bias:
            raise ValueError("Dory requires bias-free projections")
        if self.hidden_act != "silu" or self.tie_word_embeddings:
            raise ValueError("Dory requires SiLU and untied embeddings")

    def validate_rope(self):
        if self.layer_types is None:
            raise ValueError("Dory layer layout must be initialized")
        attention_types = set(self.layer_types) - {"mlp"}
        # ARC-2 overlay (10-17): transformers 5.17 adds scalar keys (rope_theta) and we add an "mlp" placeholder;
        # validate only the per-layer-type dict entries.
        per_type = {k: v for k, v in (self.rope_parameters or {}).items() if isinstance(v, dict)}
        if self.rope_parameters is None or (
            set(per_type) - {"sliding_attention", "full_attention", "mlp"}
            or attention_types - per_type.keys()
        ):
            raise ValueError("rope_parameters must define each attention block type")
        saved = getattr(self, "_arc2_rope_theta", {})
        for kind, rope in per_type.items():
            if kind == "mlp":
                continue
            if rope.get("rope_theta") is None and saved.get(kind):
                rope["rope_theta"] = saved[kind]  # restore after transformers' hoisting pass
            if (
                not isinstance(rope, dict)
                or rope.get("rope_type") != "default"
                or rope.get("rope_theta", 0) <= 0
            ):
                raise ValueError(
                    "Dory requires default RoPE with a positive rope_theta"
                )
            fraction = rope.get("partial_rotary_factor", 1.0)
            rotary_dim = int(self.head_dim * fraction)
            if not 0 < fraction <= 1 or rotary_dim <= 0 or rotary_dim % 2:
                raise ValueError(
                    "Rotary dimensions must be positive, even, and <= head_dim"
                )
