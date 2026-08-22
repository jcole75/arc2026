#!/usr/bin/env python3
"""Benchmark frozen CodeT5 support encoding on audited pretraining lengths.

The synthetic token values are deterministic, while sequence lengths are a
stratified approximation of the 8,192-prompt pretraining audit. Transformer
encoder cost depends on those lengths rather than the particular vocabulary
ids, so this avoids copying training labels or materializing a data pool.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from transformers import T5EncoderModel


AUDIT_QUANTILES = {
    # Existing mixture weights: NVARC 72%, ARC Mega 13.5%, ARCGen 4.5%, Forge 10%.
    "nvarc": {
        "weight": 0.72,
        "q": [0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0],
        "length": [85, 1267, 2285.9, 2600.65, 3392.18, 4410.924, 5086],
    },
    "arc_mega": {
        "weight": 0.135,
        "q": [0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0],
        "length": [49, 745, 2042.9, 2521.3, 3601.12, 4363.916, 4867],
    },
    "arc_gen": {
        "weight": 0.045,
        "q": [0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0],
        "length": [49, 499, 1319, 1635.65, 2375.06, 2941.308, 3147],
    },
    "forge": {
        "weight": 0.10,
        "q": [0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0],
        "length": [115, 781, 1563.6, 2053.3, 2857.12, 3004.341, 3031],
    },
}


@dataclass(frozen=True)
class Variant:
    name: str
    layers: int
    cap: int
    sort_by_length: bool


def install_xformers_t5_attention(model: T5EncoderModel) -> int:
    """Use memory-efficient attention for frozen encoder-only T5 inference."""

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
            raise RuntimeError("benchmark xFormers path supports encoder self-attention only")
        if output_attentions:
            raise RuntimeError("benchmark xFormers path does not materialize attention weights")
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
                    past_seen_tokens=0,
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
        # CUTLASS requires a materialized, aligned bias tensor. Production T5
        # eager attention already materializes this batch/head broadcast when
        # it adds the padding mask to the relative-position bias.
        aligned_key_length = (sequence_length + 7) // 8 * 8
        if aligned_key_length == sequence_length:
            bias = bias.contiguous()
        else:
            aligned_bias = torch.empty(
                (
                    batch_size,
                    bias.shape[1],
                    sequence_length,
                    aligned_key_length,
                ),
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
    for module in model.modules():
        if isinstance(module, T5Attention):
            module.forward = MethodType(forward, module)
            count += 1
    return count


def install_sdpa_t5_attention(model: T5EncoderModel) -> int:
    """Use PyTorch SDPA with T5's unscaled relative-position logits."""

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
            raise RuntimeError("benchmark SDPA path supports encoder self-attention only")
        if output_attentions:
            raise RuntimeError("benchmark SDPA path does not materialize attention weights")
        batch_size, sequence_length = hidden_states.shape[:2]
        shape = (batch_size, sequence_length, -1, self.key_value_proj_dim)
        query = self.q(hidden_states).view(*shape).transpose(1, 2)
        key = self.k(hidden_states).view(*shape).transpose(1, 2)
        value = self.v(hidden_states).view(*shape).transpose(1, 2)
        if position_bias is None:
            if self.has_relative_attention_bias:
                position_bias = self.compute_bias(
                    sequence_length,
                    sequence_length,
                    device=hidden_states.device,
                    past_seen_tokens=0,
                )
            else:
                position_bias = torch.zeros(
                    (1, query.shape[1], sequence_length, sequence_length),
                    dtype=query.dtype,
                    device=query.device,
                )
            if mask is not None:
                position_bias = position_bias + mask[:, :, :, :sequence_length]
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=position_bias.to(query.dtype),
            dropout_p=0.0,
            scale=1.0,
        )
        attended = attended.transpose(1, 2).contiguous().reshape(
            batch_size, sequence_length, -1
        )
        return self.o(attended), position_bias

    count = 0
    for module in model.modules():
        if isinstance(module, T5Attention):
            module.forward = MethodType(forward, module)
            count += 1
    return count


def _allocate_counts(batch_size: int) -> dict[str, int]:
    raw = {name: row["weight"] * batch_size for name, row in AUDIT_QUANTILES.items()}
    counts = {name: int(value) for name, value in raw.items()}
    missing = batch_size - sum(counts.values())
    order = sorted(raw, key=lambda name: raw[name] - counts[name], reverse=True)
    for name in order[:missing]:
        counts[name] += 1
    return counts


def audited_lengths(batch_size: int, seed: int) -> list[int]:
    lengths: list[int] = []
    for name, count in _allocate_counts(batch_size).items():
        row = AUDIT_QUANTILES[name]
        quantiles = (np.arange(count, dtype=np.float64) + 0.5) / count
        values = np.interp(quantiles, row["q"], row["length"])
        lengths.extend(int(round(value)) for value in values)
    rng = np.random.default_rng(seed)
    rng.shuffle(lengths)
    return lengths


def parse_variants(value: str) -> list[Variant]:
    variants: list[Variant] = []
    for item in value.split(","):
        # name:layers:cap:sort (sort is 0 or 1)
        name, layers, cap, sort = item.split(":")
        variants.append(Variant(name, int(layers), int(cap), bool(int(sort))))
    return variants


def encode(
    model: T5EncoderModel,
    input_ids: torch.Tensor,
    lengths: torch.Tensor,
    *,
    microbatch: int,
    cap: int,
    sort_by_length: bool,
) -> torch.Tensor:
    capped = lengths.clamp_max(cap)
    order = (
        torch.argsort(capped, descending=True, stable=True)
        if sort_by_length
        else torch.arange(capped.numel(), device=capped.device)
    )
    pooled: list[torch.Tensor] = []
    ordered_indices: list[torch.Tensor] = []
    for offset in range(0, order.numel(), microbatch):
        indices = order[offset : offset + microbatch]
        chunk_lengths = capped.index_select(0, indices)
        token_stop = int(chunk_lengths.max().item())
        ids = input_ids.index_select(0, indices)[:, -token_stop:]
        positions = torch.arange(token_stop, device=input_ids.device)
        # Left truncation retains the query suffix. The synthetic rows are
        # right-aligned so the valid-token mask remains equivalent.
        mask = positions.unsqueeze(0) >= (token_stop - chunk_lengths).unsqueeze(1)
        encoded = model(
            input_ids=ids,
            attention_mask=mask.to(torch.long),
            return_dict=True,
        ).last_hidden_state
        weights = mask.to(encoded.dtype).unsqueeze(-1)
        pooled.append((encoded * weights).sum(1) / weights.sum(1).clamp_min(1))
        ordered_indices.append(indices)
    ordered = torch.cat(pooled, dim=0)
    source_indices = torch.cat(ordered_indices, dim=0)
    output = torch.empty_like(ordered)
    output.index_copy_(0, source_indices, ordered)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/kaggle/input/codet5-large")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument(
        "--variants",
        default=(
            "baseline:24:4096:0,sorted:24:4096:1,"
            "cap2100:24:2100:1,layers12:12:2100:1,"
            "layers6:6:2100:1,layers4:4:2100:1"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--attention-backend",
        choices=("eager", "sdpa", "xformers"),
        default="eager",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.microbatch <= 0 or args.batch_size <= 0:
        raise SystemExit("batch and microbatch must be positive")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = T5EncoderModel.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.requires_grad_(False).eval()
    patched_attention_layers = 0
    if args.attention_backend == "xformers":
        patched_attention_layers = install_xformers_t5_attention(model)
    elif args.attention_backend == "sdpa":
        patched_attention_layers = install_sdpa_t5_attention(model)
    original_blocks = list(model.encoder.block)
    lengths_list = audited_lengths(args.batch_size, args.seed)
    maximum_width = min(max(lengths_list), max(v.cap for v in parse_variants(args.variants)))
    # Right-align tokens so slicing the suffix implements the production
    # left-truncation contract.
    input_ids = torch.zeros((args.batch_size, maximum_width), dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for row, length in enumerate(lengths_list):
        width = min(length, maximum_width)
        input_ids[row, -width:] = torch.randint(
            2, model.config.vocab_size, (width,), generator=generator, device=device
        )
    lengths = torch.tensor(lengths_list, dtype=torch.long, device=device)

    baseline_output: torch.Tensor | None = None
    rows: list[dict[str, object]] = []
    for variant in parse_variants(args.variants):
        if variant.layers <= 0 or variant.layers > len(original_blocks):
            raise ValueError(f"invalid layer count for {variant.name}: {variant.layers}")
        model.encoder.block = torch.nn.ModuleList(original_blocks[: variant.layers])
        for _ in range(args.warmup):
            with torch.inference_mode():
                encode(
                    model,
                    input_ids,
                    lengths,
                    microbatch=args.microbatch,
                    cap=variant.cap,
                    sort_by_length=variant.sort_by_length,
                )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        durations: list[float] = []
        output = None
        for _ in range(args.repeats):
            started = time.perf_counter()
            with torch.inference_mode():
                output = encode(
                    model,
                    input_ids,
                    lengths,
                    microbatch=args.microbatch,
                    cap=variant.cap,
                    sort_by_length=variant.sort_by_length,
                )
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - started)
        assert output is not None
        if baseline_output is None:
            baseline_output = output.detach().float()
        current = output.detach().float()
        cosine = float(
            F.cosine_similarity(
                baseline_output.reshape(args.batch_size, -1),
                current.reshape(args.batch_size, -1),
                dim=1,
            ).mean()
        )
        median_seconds = statistics.median(durations)
        rows.append(
            {
                **asdict(variant),
                "seconds": median_seconds,
                "examples_per_second": args.batch_size / median_seconds,
                "speedup_vs_baseline": rows[0]["seconds"] / median_seconds if rows else 1.0,
                "mean_cosine_vs_baseline": cosine,
                "max_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
        )
        print(json.dumps(rows[-1], sort_keys=True), flush=True)

    payload = {
        "format_version": 1,
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "attention_backend": args.attention_backend,
        "patched_attention_layers": patched_attention_layers,
        "model": str(Path(args.model).resolve()),
        "batch_size": args.batch_size,
        "microbatch": args.microbatch,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "audited_lengths": {
            "minimum": min(lengths_list),
            "median": statistics.median(lengths_list),
            "mean": statistics.mean(lengths_list),
            "maximum": max(lengths_list),
        },
        "rows": rows,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
