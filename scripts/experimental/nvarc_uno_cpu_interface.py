"""CPU-only interface prototype for a Qwen3 proposal block.

This module intentionally does not import the pinned Uno implementation.  It
models only the dependency contract visible in ``TwoPassDecoder.draft_stage``:

    draft input = [seed, noise_1, ..., noise_(L-1)]

The clean stream is a normal causal sequence.  The proposal stream is allowed
to attend to the committed clean prefix and to its own causal prefix, but not
to future clean target tokens.  A row-gated LoRA wrapper reproduces the pinned
runtime rule that the seed row is base-model-only and later draft rows may use
the adapter.

This is a shape/attention/gradient prototype.  It is not a replacement for
the SDAR training interface and does not claim Uno compatibility.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM


VOCAB_SIZE = 16
NOISE_LOW = 1
NOISE_HIGH_EXCLUSIVE = 13
MASK_TOKEN_ID = 13
LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class ProposalLayout:
    """One concatenated clean/proposal input and its explicit dependencies."""

    input_ids: Tensor
    position_ids: Tensor
    attention_mask: Tensor
    lora_mask: Tensor
    clean_length: int
    draft_length: int
    context_length: int

    @property
    def clean_slice(self) -> slice:
        return slice(0, self.clean_length)

    @property
    def draft_slice(self) -> slice:
        return slice(self.clean_length, self.clean_length + self.draft_length)


def _causal_allowed(length: int, *, device: torch.device) -> Tensor:
    """Return a boolean lower-triangular dependency matrix."""

    return torch.ones((length, length), dtype=torch.bool, device=device).tril()


def build_proposal_layout(
    clean_ids: Tensor,
    draft_ids: Tensor,
    *,
    context_length: int,
) -> ProposalLayout:
    """Build a clean stream plus a proposal stream with explicit dependencies.

    ``clean_ids`` is the full committed-prefix-plus-target sequence with shape
    ``[batch, clean_length]``. ``draft_ids`` has shape ``[batch, block_length]``
    and must begin with ``clean_ids[:, context_length]``.  That first draft
    token is the pinned decoder's causal seed; later entries are noise/draft
    inputs.

    The returned additive mask uses zero for an allowed edge and ``-inf`` for a
    forbidden edge.  Clean rows have ordinary causal attention over the clean
    stream.  Draft row ``q`` can see clean columns ``[:context_length]`` and
    draft columns ``[:q + 1]`` only.  Thus a proposal row cannot read a future
    clean target, even though the clean teacher stream is present in the same
    transformer call.
    """

    if clean_ids.ndim != 2 or draft_ids.ndim != 2:
        raise ValueError("clean_ids and draft_ids must both have shape [batch, seq]")
    if clean_ids.size(0) != draft_ids.size(0):
        raise ValueError("clean_ids and draft_ids must have the same batch size")
    batch_size, clean_length = clean_ids.shape
    draft_length = draft_ids.size(1)
    context_length = int(context_length)
    if not 0 <= context_length < clean_length:
        raise ValueError("context_length must be in [0, clean_length)")
    if draft_length < 1:
        raise ValueError("draft_ids must contain the causal seed row")
    if draft_ids.dtype != torch.long or clean_ids.dtype != torch.long:
        raise ValueError("token IDs must use torch.long")
    if not torch.equal(draft_ids[:, 0], clean_ids[:, context_length]):
        raise ValueError(
            "draft_ids[:, 0] must equal the first clean token after the context; "
            "the pinned proposal path starts with that causal seed"
        )

    total_length = clean_length + draft_length
    device = clean_ids.device
    input_ids = torch.cat((clean_ids, draft_ids), dim=1)
    clean_positions = torch.arange(clean_length, device=device, dtype=torch.long)
    draft_positions = torch.arange(
        context_length,
        context_length + draft_length,
        device=device,
        dtype=torch.long,
    )
    position_ids = torch.cat(
        (
            clean_positions.unsqueeze(0).expand(batch_size, -1),
            draft_positions.unsqueeze(0).expand(batch_size, -1),
        ),
        dim=1,
    )

    allowed = torch.zeros(
        (batch_size, total_length, total_length),
        dtype=torch.bool,
        device=device,
    )
    clean_causal = _causal_allowed(clean_length, device=device)
    allowed[:, :clean_length, :clean_length] = clean_causal
    # The clean prefix is the committed KV frontier visible to every draft row.
    if context_length:
        allowed[:, clean_length:, :context_length] = True
    draft_causal = _causal_allowed(draft_length, device=device)
    allowed[:, clean_length:, clean_length:] = draft_causal

    attention_mask = torch.zeros(
        (batch_size, 1, total_length, total_length),
        dtype=torch.float32,
        device=device,
    )
    attention_mask.masked_fill_(~allowed.unsqueeze(1), float("-inf"))

    # Match TwoPassDecoder.draft_stage: seed is base-only; noise rows use LoRA.
    lora_mask = torch.zeros(
        (batch_size, total_length), dtype=torch.float32, device=device
    )
    if draft_length > 1:
        lora_mask[:, clean_length + 1 :] = 1.0

    return ProposalLayout(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        lora_mask=lora_mask,
        clean_length=clean_length,
        draft_length=draft_length,
        context_length=context_length,
    )


class GatedLoRALinear(nn.Module):
    """A tiny row-gated LoRA wrapper for CPU interface tests.

    The wrapped base linear is unchanged.  ``row_mask`` has the input's leading
    dimensions and gates only the LoRA delta, which is the behavior needed to
    verify that clean/seed rows cannot train the adapter.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 2,
        alpha: float = 2.0,
        zero_b: bool = False,
    ):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.empty(base.out_features, self.rank))
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        if zero_b:
            nn.init.zeros_(self.lora_B)
        else:
            nn.init.normal_(self.lora_B, mean=0.0, std=0.02)
        self._row_mask: Tensor | None = None

    def set_row_mask(self, row_mask: Tensor | None) -> None:
        self._row_mask = row_mask

    def forward(self, hidden_states: Tensor) -> Tensor:
        base_output = self.base(hidden_states)
        if self._row_mask is None:
            raise RuntimeError("GatedLoRALinear requires an explicit row mask")
        expected = hidden_states.shape[:-1]
        if tuple(self._row_mask.shape) != tuple(expected):
            raise ValueError(
                f"row mask shape {tuple(self._row_mask.shape)} does not match "
                f"hidden input {tuple(expected)}"
            )
        # The canary keeps LoRA weights in FP32 while the frozen base runs in
        # BF16.  Do the low-rank path in its parameter dtype, then return the
        # delta to the base output dtype for the residual addition.
        lora_input = hidden_states.to(dtype=self.lora_A.dtype)
        lora_hidden = F.linear(lora_input, self.lora_A)
        lora_delta = F.linear(lora_hidden, self.lora_B).to(dtype=base_output.dtype)
        gate = self._row_mask.to(device=hidden_states.device, dtype=base_output.dtype)
        return base_output + lora_delta * gate.unsqueeze(-1) * self.scale


def _projection_parent(model: nn.Module, layer_index: int, target: str) -> nn.Module:
    layer = model.model.layers[layer_index]
    if target in {"q_proj", "k_proj", "v_proj", "o_proj"}:
        return layer.self_attn
    if target in {"gate_proj", "up_proj", "down_proj"}:
        return layer.mlp
    raise ValueError(f"unsupported Qwen projection target: {target}")


def attach_projection_lora(
    model: Qwen3ForCausalLM,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    targets: Iterable[str] = LORA_TARGETS,
    parameter_dtype: torch.dtype = torch.float32,
    zero_b: bool = False,
) -> list[GatedLoRALinear]:
    """Freeze Qwen3 and attach row-gated LoRA to every requested projection.

    The default target set is exactly the seven suffixes understood by the
    pinned Nano-VLLM loader.  LoRA parameters default to FP32 for optimizer
    stability while the frozen base may be BF16; ``forward`` performs the
    necessary casts explicitly.
    """

    targets = tuple(str(target) for target in targets)
    unsupported = sorted(set(targets).difference(LORA_TARGETS))
    if unsupported:
        raise ValueError(f"unsupported Qwen projection targets: {unsupported}")
    if len(set(targets)) != len(targets):
        raise ValueError("projection target list contains duplicates")
    if not targets:
        raise ValueError("at least one projection target is required")
    if rank < 1 or alpha <= 0:
        raise ValueError("rank must be positive and alpha must be positive")

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    wrappers: list[GatedLoRALinear] = []
    for layer_index in range(int(model.config.num_hidden_layers)):
        parent_targets = {
            target: _projection_parent(model, layer_index, target) for target in targets
        }
        for target, parent in parent_targets.items():
            base = getattr(parent, target)
            if not isinstance(base, nn.Linear):
                raise TypeError(
                    f"expected HF nn.Linear for model.layers.{layer_index}.{target}, "
                    f"got {type(base).__name__}"
                )
            gated = GatedLoRALinear(base, rank=rank, alpha=alpha, zero_b=zero_b)
            with torch.no_grad():
                gated.lora_A.data = gated.lora_A.data.to(
                    device=base.weight.device, dtype=parameter_dtype
                )
                gated.lora_B.data = gated.lora_B.data.to(
                    device=base.weight.device, dtype=parameter_dtype
                )
            setattr(parent, target, gated)
            wrappers.append(gated)
    return wrappers


def make_tiny_qwen3(*, seed: int = 0) -> Qwen3ForCausalLM:
    """Create a deterministic, randomly initialized CPU-only Qwen3 test model."""

    torch.manual_seed(int(seed))
    config = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rope_theta=10_000.0,
        use_cache=False,
    )
    # Force the reference implementation so the test remains CPU-only and
    # accepts the explicit 4-D additive mask.
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config)
    return model.eval()


def attach_noise_only_lora(
    model: Qwen3ForCausalLM, *, rank: int = 2, alpha: float = 2.0
) -> GatedLoRALinear:
    """Freeze the tiny model and gate one q-projection LoRA by input row.

    This deliberately small helper backs the original gradient-isolation unit
    test.  The real canary uses :func:`attach_projection_lora`, which wraps
    every requested projection in every decoder layer and receives the full
    wrapper sequence in ``forward_layout``.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parent = model.model.layers[0].self_attn
    base = parent.q_proj
    if not isinstance(base, nn.Linear):
        raise TypeError(f"expected q_proj nn.Linear, got {type(base).__name__}")
    gated = GatedLoRALinear(base, rank=rank, alpha=alpha)
    parent.q_proj = gated
    return gated


def _as_lora_sequence(
    lora: GatedLoRALinear | Sequence[GatedLoRALinear] | None,
) -> tuple[GatedLoRALinear, ...]:
    if lora is None:
        return ()
    if isinstance(lora, GatedLoRALinear):
        return (lora,)
    return tuple(lora)


def forward_layout(
    model: Qwen3ForCausalLM,
    layout: ProposalLayout,
    *,
    lora: GatedLoRALinear | Sequence[GatedLoRALinear] | None = None,
) -> Tensor:
    """Run one explicit-mask forward and return logits for all layout rows."""

    for module in _as_lora_sequence(lora):
        module.set_row_mask(layout.lora_mask)
    parameter = next(model.parameters())
    outputs = model(
        input_ids=layout.input_ids,
        # SDPA requires an additive mask to be bool or to match the query
        # dtype.  Keeping the layout on CPU as fp32 is convenient for tests;
        # cast only at the model boundary for BF16 GPU training.
        attention_mask=layout.attention_mask.to(
            device=parameter.device, dtype=parameter.dtype
        ),
        position_ids=layout.position_ids,
        use_cache=False,
    )
    return outputs.logits


def runtime_lora_state_dict(
    model: Qwen3ForCausalLM,
    *,
    expected_targets: Iterable[str] = LORA_TARGETS,
) -> dict[str, Tensor]:
    """Return exact adapter keys consumed by ``nano_vllm_uno.utils.lora``."""

    expected = set(str(target) for target in expected_targets)
    exported: dict[str, Tensor] = {}
    seen: set[str] = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, GatedLoRALinear):
            continue
        if not module_name.startswith("model.layers."):
            raise ValueError(f"unexpected LoRA module path: {module_name}")
        target = module_name.rsplit(".", 1)[-1]
        if target not in expected:
            raise ValueError(f"unexpected exported LoRA target: {target}")
        if target in seen:
            # Duplicate suffixes are expected across layers; retain a separate
            # key per full prefix and only track suffix validity below.
            pass
        seen.add(target)
        prefix = module_name
        exported[f"{prefix}.lora_A.weight"] = module.lora_A.detach().cpu().float().contiguous()
        exported[f"{prefix}.lora_B.weight"] = module.lora_B.detach().cpu().float().contiguous()

    if not exported:
        raise ValueError("model has no GatedLoRALinear modules to export")
    exported_targets = {key.split(".")[-3] for key in exported if key.endswith("lora_A.weight")}
    if exported_targets != expected:
        raise ValueError(
            f"exported target suffixes {sorted(exported_targets)} do not match "
            f"expected {sorted(expected)}"
        )
    return exported


def save_runtime_lora_adapter(
    model: Qwen3ForCausalLM,
    output_dir: str | Path,
    *,
    base_model_name_or_path: str,
    rank: int,
    alpha: float,
    expected_targets: Iterable[str] = LORA_TARGETS,
) -> dict[str, object]:
    """Save adapter tensors/config without embedding or LM-head weights."""

    from safetensors.torch import save_file

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors = runtime_lora_state_dict(model, expected_targets=expected_targets)
    weights_path = output_dir / "adapter_model.safetensors"
    save_file(tensors, str(weights_path), metadata={"format": "pt"})
    targets = sorted(set(str(target) for target in expected_targets))
    config = {
        "base_model_name_or_path": str(base_model_name_or_path),
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": False,
        "init_lora_weights": True,
        "lora_alpha": float(alpha),
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": int(rank),
        "target_modules": targets,
        "task_type": "CAUSAL_LM",
    }
    (output_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "adapter_dir": str(output_dir),
        "weights": str(weights_path),
        "tensor_count": len(tensors),
        "target_modules": targets,
        "rank": int(rank),
        "alpha": float(alpha),
    }


def validate_runtime_lora_adapter(
    adapter_dir: str | Path,
    *,
    expected_layer_count: int,
    expected_targets: Iterable[str] = LORA_TARGETS,
) -> dict[str, object]:
    """Validate names/shapes/config locally; this is not an engine load test."""

    from safetensors import safe_open

    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    expected = set(str(target) for target in expected_targets)
    if set(config.get("target_modules") or []) != expected:
        raise ValueError("adapter_config target_modules mismatch")
    weights = adapter_dir / "adapter_model.safetensors"
    keys: list[str] = []
    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        keys = sorted(handle.keys())
        for key in keys:
            if not (key.endswith(".lora_A.weight") or key.endswith(".lora_B.weight")):
                raise ValueError(f"unsupported adapter tensor key: {key}")
            if ".embed_tokens." in key or ".lm_head." in key:
                raise ValueError(f"embedding/head adapter is forbidden: {key}")
    expected_count = int(expected_layer_count) * len(expected) * 2
    if len(keys) != expected_count:
        raise ValueError(f"expected {expected_count} adapter tensors, got {len(keys)}")
    return {
        "tensor_count": len(keys),
        "target_modules": sorted(expected),
        "runtime_loader_name_check": True,
        "engine_load_test": False,
    }


def denoising_cross_entropy(
    draft_logits: Tensor,
    clean_ids: Tensor,
    *,
    context_length: int,
) -> Tensor:
    """Compute the finite next-token loss for proposal rows with known targets."""

    if draft_logits.ndim != 3 or clean_ids.ndim != 2:
        raise ValueError("draft_logits must be [batch, block, vocab], clean_ids [batch, seq]")
    block_length = draft_logits.size(1)
    start = int(context_length)
    stop = start + block_length
    if clean_ids.size(1) <= stop:
        raise ValueError("clean_ids must include one next-token target per draft row")
    # The last proposal row is allowed to predict the lookahead target; callers
    # provide that target in clean_ids even when the runtime later verifies it.
    targets = clean_ids[:, start + 1 : stop + 1]
    return F.cross_entropy(
        draft_logits.reshape(-1, draft_logits.size(-1)),
        targets.reshape(-1),
    )


__all__ = [
    "LORA_TARGETS",
    "MASK_TOKEN_ID",
    "NOISE_HIGH_EXCLUSIVE",
    "NOISE_LOW",
    "VOCAB_SIZE",
    "GatedLoRALinear",
    "ProposalLayout",
    "attach_noise_only_lora",
    "attach_projection_lora",
    "build_proposal_layout",
    "denoising_cross_entropy",
    "forward_layout",
    "make_tiny_qwen3",
    "runtime_lora_state_dict",
    "save_runtime_lora_adapter",
    "validate_runtime_lora_adapter",
]
