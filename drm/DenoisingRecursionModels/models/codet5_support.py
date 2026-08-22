"""Frozen pretrained-text support encoder and query-blind ARC serialization.

The pretrained model's original vocabulary is confined to the
support/query-input side of the hybrid. DRM labels and predictions continue to
use the compact ARC grid vocabulary defined by the dataset metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from types import MethodType

import numpy as np
import torch
from torch import nn


def _install_xformers_t5_attention(encoder: nn.Module) -> int:
    """Patch frozen T5 self-attention with a relative-bias-aware fused kernel."""

    import xformers.ops as xops
    from transformers.models.t5.modeling_t5 import T5Attention

    def forward(
        self,
        hidden_states,
        mask=None,
        key_value_states=None,
        position_bias=None,
        past_key_values=None,
        output_attentions=False,
        **kwargs,
    ):
        if key_value_states is not None or past_key_values is not None:
            raise RuntimeError("fused support attention is encoder-only")
        if output_attentions:
            raise RuntimeError("fused support attention does not return attention maps")
        batch_size, sequence_length = hidden_states.shape[:2]
        shape = (batch_size, sequence_length, -1, self.key_value_proj_dim)
        query = self.q(hidden_states).view(*shape)
        key = self.k(hidden_states).view(*shape)
        value = self.v(hidden_states).view(*shape)
        if position_bias is None:
            if self.has_relative_attention_bias:
                position_bias = self.compute_bias(
                    sequence_length,
                    sequence_length,
                    device=hidden_states.device,
                )
            else:
                position_bias = torch.zeros(
                    (1, query.shape[2], sequence_length, sequence_length),
                    dtype=query.dtype,
                    device=query.device,
                )
            if mask is not None:
                position_bias = position_bias + mask[:, :, :, :sequence_length]
        bias = position_bias.to(query.dtype).expand(batch_size, -1, -1, -1)
        aligned_key_length = (sequence_length + 7) // 8 * 8
        if aligned_key_length == sequence_length:
            bias = bias.contiguous()
        else:
            aligned_bias = torch.empty(
                (batch_size, bias.shape[1], sequence_length, aligned_key_length),
                dtype=bias.dtype,
                device=bias.device,
            )
            aligned_bias[..., :sequence_length].copy_(bias)
            bias = aligned_bias[..., :sequence_length]
        attended = xops.memory_efficient_attention(
            query,
            key,
            value,
            attn_bias=bias,
            p=0.0,
            scale=1.0,
        )
        attended = attended.reshape(batch_size, sequence_length, -1)
        return self.o(attended), position_bias

    count = 0
    for module in encoder.modules():
        if isinstance(module, T5Attention):
            module.forward = MethodType(forward, module)
            count += 1
    return count


ARC_GRID_SIZE = 30
ARC_COLOR_TOKEN_MIN = 2
ARC_COLOR_TOKEN_MAX = 11
GIOTTO_START_EXAMPLE = "<|start_example|>"
GIOTTO_END_EXAMPLE = "<|end_example|>"
GIOTTO_START_INPUT = "<|start_input|>"
GIOTTO_END_INPUT = "<|end_input|>"
GIOTTO_START_OUTPUT = "<|start_output|>"
GIOTTO_END_OUTPUT = "<|end_output|>"
GIOTTO_START_ROW = "<|start_row|>"
GIOTTO_END_ROW = "<|end_row|>"
GIOTTO_TRAVERSAL = "<|row_by_row|>"


def drm_arc_sequence_to_grid(sequence: np.ndarray | torch.Tensor) -> list[list[int]]:
    """Decode one padded DRM ARC sequence without accepting MASK as a color."""

    values = np.asarray(sequence, dtype=np.int64).reshape(
        ARC_GRID_SIZE, ARC_GRID_SIZE
    )
    valid = (values >= ARC_COLOR_TOKEN_MIN) & (values <= ARC_COLOR_TOKEN_MAX)
    if not valid.any():
        raise ValueError("ARC sequence contains no color cells")
    rows, columns = np.where(valid)
    row_start, row_end = int(rows.min()), int(rows.max()) + 1
    column_start, column_end = int(columns.min()), int(columns.max()) + 1
    cropped = values[row_start:row_end, column_start:column_end]
    if not np.all(
        (cropped >= ARC_COLOR_TOKEN_MIN)
        & (cropped <= ARC_COLOR_TOKEN_MAX)
    ):
        raise ValueError("ARC sequence has a non-rectangular color region")
    return (cropped - ARC_COLOR_TOKEN_MIN).astype(int).tolist()


def _grid_to_string(grid: Sequence[Sequence[int]]) -> str:
    return " ".join("".join(str(int(cell)) for cell in row) for row in grid)


def _output_prefix(grid: Sequence[Sequence[int]]) -> str:
    unique: list[int] = []
    for row in grid:
        for cell in row:
            value = int(cell)
            if value not in unique:
                unique.append(value)
    height = len(grid)
    width = len(grid[0])
    serialized_size = width * height + height - 1
    return (
        f"{serialized_size} {height} {width} "
        + "".join(str(value) for value in unique)
        + " "
    )


def build_codet5_legacy_support_prompt(
    support_inputs: np.ndarray | torch.Tensor,
    support_labels: np.ndarray | torch.Tensor,
    support_mask: np.ndarray | torch.Tensor,
    query_input: np.ndarray | torch.Tensor,
) -> str:
    """Build the repository's legacy CodeT5 prompt with no query output.

    Only demonstrations selected by ``support_mask`` are serialized.  The
    current row contributes its input after ``tinput1`` and has no API slot for
    a query label, which makes accidental target leakage structurally harder.
    """

    support_inputs_array = np.asarray(support_inputs)
    support_labels_array = np.asarray(support_labels)
    support_mask_array = np.asarray(support_mask, dtype=np.bool_).reshape(-1)
    if support_inputs_array.shape != support_labels_array.shape:
        raise ValueError("support input and label arrays must match")
    if support_inputs_array.ndim != 2:
        raise ValueError("support arrays must have shape [supports, cells]")
    if support_mask_array.shape[0] != support_inputs_array.shape[0]:
        raise ValueError("support mask length does not match support rows")

    prompt = "solve: train"
    valid_count = 0
    for support_index in np.flatnonzero(support_mask_array):
        input_grid = drm_arc_sequence_to_grid(
            support_inputs_array[int(support_index)]
        )
        output_grid = drm_arc_sequence_to_grid(
            support_labels_array[int(support_index)]
        )
        valid_count += 1
        prompt += f" input{valid_count} {_grid_to_string(input_grid)}"
        prompt += (
            f" output{valid_count} {_output_prefix(output_grid)}"
            f"{_grid_to_string(output_grid)}."
        )
    if valid_count == 0:
        prompt += " [no_valid_train_examples]"

    query_grid = drm_arc_sequence_to_grid(query_input)
    prompt += f" test tinput1 {_grid_to_string(query_grid)} toutput1 "
    return prompt


def _digits_grid(grid: Sequence[Sequence[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def _giotto_grid(grid: Sequence[Sequence[int]]) -> str:
    return "".join(
        GIOTTO_START_ROW
        + "".join(f"<|color_{int(cell)}|>" for cell in row)
        + GIOTTO_END_ROW
        for row in grid
    )


def build_original_encoder_support_prompt(
    support_inputs: np.ndarray | torch.Tensor,
    support_labels: np.ndarray | torch.Tensor,
    support_mask: np.ndarray | torch.Tensor,
    query_input: np.ndarray | torch.Tensor,
    *,
    prompt_format: str = "legacy",
) -> str:
    """Serialize support/query input in the pretrained encoder's native format."""

    normalized = str(prompt_format or "legacy").strip().lower().replace("-", "_")
    if normalized in {"legacy", "codet5", "codet5_legacy"}:
        return build_codet5_legacy_support_prompt(
            support_inputs, support_labels, support_mask, query_input
        )

    support_inputs_array = np.asarray(support_inputs)
    support_labels_array = np.asarray(support_labels)
    support_mask_array = np.asarray(support_mask, dtype=np.bool_).reshape(-1)
    if support_inputs_array.shape != support_labels_array.shape:
        raise ValueError("support input and label arrays must match")
    if support_inputs_array.ndim != 2:
        raise ValueError("support arrays must have shape [supports, cells]")
    if support_mask_array.shape[0] != support_inputs_array.shape[0]:
        raise ValueError("support mask length does not match support rows")

    pairs = [
        (
            drm_arc_sequence_to_grid(support_inputs_array[int(index)]),
            drm_arc_sequence_to_grid(support_labels_array[int(index)]),
        )
        for index in np.flatnonzero(support_mask_array)
    ]
    query_grid = drm_arc_sequence_to_grid(query_input)
    if normalized in {"digits", "digits_holdout", "numericchars", "t5gemma"}:
        pieces = [f"{_digits_grid(inp)}={_digits_grid(out)}" for inp, out in pairs]
        pieces.append(f"{_digits_grid(query_grid)}=")
        return ";".join(pieces)
    if normalized in {"nvarc", "nvarc_chat", "qwen", "qwen_chat"}:
        pieces = []
        for inp, out in pairs:
            pieces.append(
                "<|im_start|>user\n"
                + _digits_grid(inp)
                + "<|im_end|><|im_start|>assistant\n"
                + _digits_grid(out)
                + "<|im_end|>"
            )
        pieces.append(
            "<|im_start|>user\n"
            + _digits_grid(query_grid)
            + "<|im_end|><|im_start|>assistant\n"
        )
        return "".join(pieces)
    if normalized in {"giotto", "giotto_tokens", "longt5_giotto"}:
        pieces = [GIOTTO_TRAVERSAL]
        for inp, out in pairs:
            pieces.append(
                GIOTTO_START_EXAMPLE
                + GIOTTO_START_INPUT
                + _giotto_grid(inp)
                + GIOTTO_END_INPUT
                + GIOTTO_START_OUTPUT
                + _giotto_grid(out)
                + GIOTTO_END_OUTPUT
                + GIOTTO_END_EXAMPLE
            )
        pieces.append(
            GIOTTO_START_EXAMPLE
            + GIOTTO_START_INPUT
            + _giotto_grid(query_grid)
            + GIOTTO_END_INPUT
        )
        return "".join(pieces)
    raise ValueError(f"Unsupported support encoder prompt format: {prompt_format!r}")


def tokenize_codet5_support_prompts(
    prompts: Sequence[str],
    *,
    model_path: str,
    max_length: int,
    prompt_format: str = "legacy",
    truncation_side: str = "right",
    tokenizer=None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Tokenize a fixed-shape CodeT5 batch in the dataloader process."""

    if max_length <= 0:
        raise ValueError("CodeT5 maximum input length must be positive")
    if tokenizer is None:
        tokenizer = load_original_support_tokenizer(model_path)
    normalized = str(prompt_format or "legacy").strip().lower().replace("-", "_")
    payload = (
        [(prompt, "") for prompt in prompts]
        if normalized in {"giotto", "giotto_tokens", "longt5_giotto"}
        else list(prompts)
    )
    normalized_truncation_side = str(truncation_side).strip().lower()
    if normalized_truncation_side not in {"left", "right"}:
        raise ValueError("support-text truncation side must be 'left' or 'right'")
    had_truncation_side = hasattr(tokenizer, "truncation_side")
    previous_truncation_side = getattr(tokenizer, "truncation_side", None)
    tokenizer.truncation_side = normalized_truncation_side
    try:
        encoded = tokenizer(
            payload,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="np",
        )
    finally:
        if had_truncation_side:
            tokenizer.truncation_side = previous_truncation_side
        else:
            delattr(tokenizer, "truncation_side")
    input_ids = np.asarray(encoded["input_ids"], dtype=np.int32)
    attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int32)
    if input_ids.shape != attention_mask.shape:
        raise RuntimeError("CodeT5 token ids and attention mask shapes differ")
    pad_token_id = int(tokenizer.pad_token_id)
    return input_ids, attention_mask, pad_token_id


def load_original_support_tokenizer(model_path: str):
    """Load the checkpoint tokenizer, including local fast-tokenizer fallback."""

    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    local = Path(model_path)
    try:
        return AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=local.exists(),
            use_fast=True,
            trust_remote_code=True,
        )
    except Exception:
        tokenizer_file = local / "tokenizer.json"
        tokenizer_config = local / "tokenizer_config.json"
        if not tokenizer_file.is_file():
            raise
        settings = {}
        if tokenizer_config.is_file():
            payload = json.loads(tokenizer_config.read_text(encoding="utf-8"))
            for key in (
                "pad_token",
                "eos_token",
                "unk_token",
                "bos_token",
                "additional_special_tokens",
            ):
                if payload.get(key) is not None:
                    settings[key] = payload[key]
        return PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_file),
            **settings,
        )


class CodeT5SupportEncoder(nn.Module):
    """Pool a frozen native-text transformer into one DRM task vector.

    The historical name is retained for checkpoint compatibility.  T5-family
    encoders use mask-aware mean pooling.  Decoder-only causal checkpoints,
    such as the project-trained NVARC Qwen, use the last non-padding state
    because that state has attended to the complete support/query transcript.
    """

    def __init__(  # noqa: PLR0912, PLR0913, PLR0915
        self,
        model_path: str,
        hidden_size: int,
        *,
        freeze: bool = True,
        encoder_dtype: str = "bfloat16",
        zero_init_output: bool = False,
        pooling: str = "auto",
        encoder_microbatch_size: int = 0,
        sort_by_length: bool = False,
        encoder_layer_limit: int = 0,
        encoder_layer_indices: tuple[int, ...] | list[int] = (),
        attention_backend: str = "eager",
        projection_autocast: bool = False,
        encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not model_path:
            raise ValueError("pretrained-text support encoder requires a model path")
        if encoder is None:
            from transformers import (
                AutoConfig,
                AutoModelForCausalLM,
                AutoModelForSeq2SeqLM,
                LongT5EncoderModel,
                T5EncoderModel,
            )

            local_only = Path(model_path).exists()
            dtype = getattr(torch, encoder_dtype)
            source_config = AutoConfig.from_pretrained(
                model_path, local_files_only=local_only, trust_remote_code=True
            )
            model_type = str(getattr(source_config, "model_type", "") or "").lower()
            architectures = {
                str(name).lower()
                for name in (getattr(source_config, "architectures", None) or [])
            }
            is_causal = model_type.startswith("qwen") or any(
                name.endswith("forcausallm") for name in architectures
            )
            loader_kwargs = {
                "local_files_only": local_only,
                "torch_dtype": dtype,
                "trust_remote_code": True,
            }
            if is_causal:
                full_model = AutoModelForCausalLM.from_pretrained(
                    model_path, **loader_kwargs
                )
                encoder = getattr(full_model, "model", None)
                if encoder is None:
                    raise ValueError(
                        "causal support model does not expose its transformer body"
                    )
            elif model_type == "t5":
                encoder = T5EncoderModel.from_pretrained(model_path, **loader_kwargs)
            elif model_type == "longt5":
                encoder = LongT5EncoderModel.from_pretrained(model_path, **loader_kwargs)
            else:
                full_model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_path, **loader_kwargs
                )
                encoder = full_model.get_encoder()
                # Text-only T5Gemma2 checkpoints intentionally omit the vision
                # tower.  Transformers still constructs that tower with random
                # weights when the multimodal wrapper is loaded.  The ARC
                # support path is text-only, so retain just the checkpoint's
                # original text encoder and let the unused wrapper be released.
                text_encoder = getattr(encoder, "text_model", None)
                if text_encoder is not None:
                    encoder = text_encoder
        if encoder_layer_limit < 0:
            raise ValueError("support encoder layer limit must be nonnegative")
        self.encoder_layer_limit = int(encoder_layer_limit)
        requested_indices = tuple(int(index) for index in encoder_layer_indices)
        if self.encoder_layer_limit and requested_indices:
            raise ValueError(
                "support encoder layer limit and explicit indices are mutually exclusive"
            )
        self.encoder_layer_indices: tuple[int, ...] = ()
        if self.encoder_layer_limit or requested_indices:
            stack = getattr(encoder, "encoder", encoder)
            blocks = getattr(stack, "block", None)
            if blocks is None:
                raise ValueError(
                    "support encoder layer selection requires a T5-style block stack"
                )
            if self.encoder_layer_limit:
                if self.encoder_layer_limit > len(blocks):
                    raise ValueError(
                        "support encoder layer limit exceeds the checkpoint depth"
                    )
                normalized_indices = tuple(range(self.encoder_layer_limit))
            else:
                normalized_indices = tuple(
                    index if index >= 0 else len(blocks) + index
                    for index in requested_indices
                )
                if any(index < 0 or index >= len(blocks) for index in normalized_indices):
                    raise ValueError(
                        "support encoder layer index is outside the checkpoint depth"
                    )
                if tuple(sorted(set(normalized_indices))) != normalized_indices:
                    raise ValueError(
                        "support encoder layer indices must be unique and depth-ordered"
                    )
            self.encoder_layer_indices = normalized_indices
            stack.block = nn.ModuleList([blocks[index] for index in normalized_indices])

        config = getattr(encoder, "config", SimpleNamespace(d_model=None))
        model_type = str(getattr(config, "model_type", "") or "").lower()
        if model_type in {"t5", "longt5"}:
            shared = getattr(encoder, "shared", None)
            stack = getattr(encoder, "encoder", None)
            if shared is not None and stack is not None and hasattr(stack, "embed_tokens"):
                # Keep one authoritative inherited embedding. In particular,
                # Transformers 5.x can otherwise leave LongT5EncoderModel's
                # encoder embedding as a separately initialized parameter.
                stack.embed_tokens = shared
        self.is_causal = model_type.startswith("qwen") or bool(
            getattr(config, "is_decoder", False)
        )
        normalized_pooling = str(pooling or "auto").strip().lower()
        if normalized_pooling == "auto":
            normalized_pooling = "last" if self.is_causal else "mean"
        if normalized_pooling not in {"mean", "last"}:
            raise ValueError("support text pooling must be 'auto', 'mean', or 'last'")
        self.pooling = normalized_pooling
        if encoder_microbatch_size < 0:
            raise ValueError("support encoder microbatch size must be nonnegative")
        self.encoder_microbatch_size = int(encoder_microbatch_size)
        self.sort_by_length = bool(sort_by_length)
        embedding = (
            encoder.get_input_embeddings()
            if hasattr(encoder, "get_input_embeddings")
            else None
        )
        embedding_weight = getattr(embedding, "weight", None)
        encoder_width = int(
            getattr(config, "d_model", 0)
            or getattr(config, "hidden_size", 0)
            or (embedding_weight.shape[-1] if embedding_weight is not None else 0)
            or 0
        )
        if encoder_width <= 0:
            raise ValueError("CodeT5 encoder config has no positive d_model")

        self.model_path = model_path
        self.encoder_width = encoder_width
        self.hidden_size = int(hidden_size)
        self.freeze = bool(freeze)
        self.encoder = encoder
        if self.freeze:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        normalized_attention_backend = str(attention_backend).strip().lower()
        if normalized_attention_backend not in {"eager", "xformers"}:
            raise ValueError("support attention backend must be 'eager' or 'xformers'")
        if normalized_attention_backend != "eager" and not self.freeze:
            raise ValueError("fused support attention requires a frozen encoder")
        self.attention_backend = normalized_attention_backend
        self.projection_autocast = bool(projection_autocast)
        self.fused_attention_layer_count = 0
        if self.attention_backend == "xformers":
            self.fused_attention_layer_count = _install_xformers_t5_attention(
                self.encoder
            )
            if self.fused_attention_layer_count == 0:
                raise ValueError("xFormers support attention requires a T5 encoder")
        self.project = nn.Sequential(
            nn.LayerNorm(encoder_width),
            nn.Linear(encoder_width, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        if zero_init_output:
            nn.init.zeros_(self.project[-1].weight)
            nn.init.zeros_(self.project[-1].bias)
        self.no_support = nn.Parameter(torch.zeros(hidden_size))
        self.output_scale = hidden_size ** -0.5

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        has_support: torch.Tensor,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("support-text inputs must have matching [batch, tokens] shapes")
        has_support = has_support.to(torch.bool).reshape(-1)
        if has_support.shape[0] != input_ids.shape[0]:
            raise ValueError("support-text presence mask has the wrong batch size")

        valid = attention_mask.to(torch.bool)
        valid_rows = valid.any(dim=1)
        if bool((has_support & ~valid_rows).any()):
            raise ValueError("support text rows marked present must contain at least one token")
        supported_indices = torch.nonzero(has_support, as_tuple=False).reshape(-1)
        if supported_indices.numel() == 0:
            return self.no_support.unsqueeze(0).expand(input_ids.shape[0], -1)
        if self.sort_by_length and supported_indices.numel() > 1:
            supported_lengths = valid.index_select(0, supported_indices).sum(dim=1)
            length_order = torch.argsort(
                supported_lengths, descending=True, stable=True
            )
            supported_indices = supported_indices.index_select(0, length_order)

        gradient_context = torch.no_grad() if self.freeze else nullcontext()
        chunk_size = self.encoder_microbatch_size or int(supported_indices.numel())
        pooled_chunks: list[torch.Tensor] = []
        with gradient_context:
            for offset in range(0, int(supported_indices.numel()), chunk_size):
                chunk_indices = supported_indices[offset : offset + chunk_size]
                chunk_valid = valid.index_select(0, chunk_indices)
                # Tokenizers right-pad these prompts. Removing only the common
                # trailing pad suffix lowers frozen-encoder work without
                # changing any valid token positions (including causal RoPE).
                positions = torch.arange(
                    chunk_valid.shape[1],
                    device=chunk_valid.device,
                    dtype=torch.long,
                ).unsqueeze(0)
                last_indices = torch.where(chunk_valid, positions, -1).amax(dim=1)
                token_stop = int(last_indices.max().item()) + 1
                chunk_valid = chunk_valid[:, :token_stop]
                encoder_kwargs = dict(
                    input_ids=input_ids.index_select(0, chunk_indices)[
                        :, :token_stop
                    ].to(torch.long),
                    attention_mask=attention_mask.index_select(0, chunk_indices)[
                        :, :token_stop
                    ].to(torch.long),
                    return_dict=True,
                )
                if self.is_causal:
                    encoder_kwargs["use_cache"] = False
                encoded = self.encoder(**encoder_kwargs).last_hidden_state
                if self.pooling == "last":
                    pooled_chunk = encoded[
                        torch.arange(encoded.shape[0], device=encoded.device),
                        last_indices,
                    ]
                else:
                    weights = chunk_valid.to(encoded.dtype).unsqueeze(-1)
                    pooled_chunk = (encoded * weights).sum(dim=1) / weights.sum(
                        dim=1
                    ).clamp_min(1)
                pooled_chunks.append(pooled_chunk)
        pooled = torch.cat(pooled_chunks, dim=0)
        project_dtype = next(self.project.parameters()).dtype
        project_context = (
            torch.autocast(device_type="cuda", dtype=pooled.dtype)
            if self.projection_autocast and pooled.is_cuda
            else nullcontext()
        )
        with project_context:
            task_vector = self.project(pooled.to(project_dtype)) * self.output_scale
        task_vector = task_vector.to(project_dtype)
        output = self.no_support.unsqueeze(0).expand(input_ids.shape[0], -1).clone()
        return output.index_copy(0, supported_indices, task_vector)
