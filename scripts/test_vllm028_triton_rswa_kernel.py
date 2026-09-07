#!/usr/bin/env python3
"""Numerically validate vLLM 0.28 Triton R-SWA on the local CUDA GPU.

This is deliberately a kernel-only test. It compares paged Triton attention
against an explicit PyTorch implementation of Prefix Sliding / R-SWA and also
checks that changing evicted middle-token values cannot change decode output.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode


@dataclass(frozen=True)
class Case:
    name: str
    query_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    prefix_lens: tuple[int, ...]
    window: int


CASES = (
    Case("decode_mixed", (1, 1, 1), (80, 37, 17), (16, 0, 17), 8),
    Case("prefill_partial", (7, 5), (41, 29), (13, 16), 11),
    Case("prefix_window_overlap", (9, 3), (19, 11), (14, 8), 12),
    Case("block_aligned", (4, 1), (52, 64), (16, 32), 16),
)


def reference_rswa(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: tuple[int, ...],
    kv_lens: tuple[int, ...],
    prefix_lens: tuple[int, ...],
    window: int,
    block_tables: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    _, block_size, num_kv_heads, head_size = key_cache.shape
    outputs: list[torch.Tensor] = []
    start = 0
    for seq_idx, (query_len, kv_len, prefix_len) in enumerate(
        zip(query_lens, kv_lens, prefix_lens, strict=True)
    ):
        q = query[start : start + query_len] * scale
        num_blocks = math.ceil(kv_len / block_size)
        physical = block_tables[seq_idx, :num_blocks].long()
        k = key_cache[physical].reshape(-1, num_kv_heads, head_size)[:kv_len]
        v = value_cache[physical].reshape(-1, num_kv_heads, head_size)[:kv_len]
        if q.shape[1] != k.shape[1]:
            repeat = q.shape[1] // k.shape[1]
            k = torch.repeat_interleave(k, repeat, dim=1)
            v = torch.repeat_interleave(v, repeat, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q, k).float()
        query_abs = torch.arange(
            kv_len - query_len, kv_len, device=query.device
        ).view(query_len, 1)
        key_pos = torch.arange(kv_len, device=query.device).view(1, kv_len)
        allowed = (key_pos <= query_abs) & (
            (key_pos < prefix_len) | ((query_abs - key_pos) < window)
        )
        scores.masked_fill_(~allowed.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        outputs.append(torch.einsum("hqk,khd->qhd", probs, v))
        start += query_len
    return torch.cat(outputs, dim=0)


def run_kernel(
    case: Case,
    dtype: torch.dtype,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
) -> torch.Tensor:
    query_lens = torch.tensor(case.query_lens, device="cuda", dtype=torch.int32)
    cu_query_lens = torch.cat(
        (
            torch.zeros(1, device="cuda", dtype=torch.int32),
            query_lens.cumsum(0, dtype=torch.int32),
        )
    )
    kv_lens = torch.tensor(case.kv_lens, device="cuda", dtype=torch.int32)
    prefix_lens = torch.tensor(case.prefix_lens, device="cuda", dtype=torch.int32)
    output = torch.empty_like(query, dtype=dtype)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        max_seqlen_q=max(case.query_lens),
        seqused_k=kv_lens,
        max_seqlen_k=max(case.kv_lens),
        softmax_scale=query.shape[-1] ** -0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        rswa_prefix_lens=prefix_lens,
        rswa_window=case.window,
        kv_quant_mode=KVQuantMode.NONE,
    )
    torch.cuda.synchronize()
    return output


def make_inputs(case: Case, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    block_size = 16
    num_query_heads = 4
    num_kv_heads = 2
    head_size = 128
    max_blocks_per_seq = math.ceil(max(case.kv_lens) / block_size)
    num_blocks = len(case.kv_lens) * max_blocks_per_seq + 8
    generator = torch.Generator(device="cuda").manual_seed(20260831)
    query = torch.randn(
        sum(case.query_lens),
        num_query_heads,
        head_size,
        dtype=dtype,
        device="cuda",
        generator=generator,
    )
    key_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=dtype,
        device="cuda",
        generator=generator,
    )
    value_cache = torch.randn(
        key_cache.shape,
        dtype=dtype,
        device="cuda",
        generator=generator,
    )
    rows = []
    for seq_idx in range(len(case.kv_lens)):
        first = seq_idx * max_blocks_per_seq
        rows.append(torch.arange(first, first + max_blocks_per_seq, device="cuda"))
    block_tables = torch.stack(rows).to(torch.int32)
    return query, key_cache, value_cache, block_tables


def evicted_middle_sentinel(dtype: torch.dtype) -> float:
    case = Case("evicted_middle_sentinel", (1,), (80,), (16,), 8)
    query, key_cache, value_cache, block_tables = make_inputs(case, dtype)
    baseline = run_kernel(case, dtype, query, key_cache, value_cache, block_tables)
    poisoned = value_cache.clone()
    for logical_token in range(16, 72):
        physical_block = int(block_tables[0, logical_token // 16].item())
        poisoned[physical_block, logical_token % 16].fill_(2000.0)
    changed = run_kernel(case, dtype, query, key_cache, poisoned, block_tables)
    return float((baseline - changed).abs().max().item())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    started = time.time()
    rows: list[dict[str, object]] = []
    for dtype in (torch.float16, torch.bfloat16):
        for case in CASES:
            query, key_cache, value_cache, block_tables = make_inputs(case, dtype)
            actual = run_kernel(
                case, dtype, query, key_cache, value_cache, block_tables
            )
            expected = reference_rswa(
                query,
                key_cache,
                value_cache,
                case.query_lens,
                case.kv_lens,
                case.prefix_lens,
                case.window,
                block_tables,
                query.shape[-1] ** -0.5,
            )
            max_abs = float((actual - expected).abs().max().item())
            torch.testing.assert_close(actual, expected, atol=2.0e-2, rtol=1.5e-2)
            rows.append(
                {
                    "case": asdict(case),
                    "dtype": str(dtype),
                    "max_abs_error": max_abs,
                    "status": "pass",
                }
            )

        sentinel_delta = evicted_middle_sentinel(dtype)
        if sentinel_delta != 0.0:
            raise AssertionError(
                f"evicted middle tokens changed output for {dtype}: {sentinel_delta}"
            )
        rows.append(
            {
                "case": "evicted_middle_sentinel",
                "dtype": str(dtype),
                "max_abs_delta": sentinel_delta,
                "status": "pass",
            }
        )

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    receipt = {
        "schema": "arc.vllm028_triton_rswa_kernel_test.v1",
        "status": "pass",
        "script_sha256": script_sha,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "python": platform.python_version(),
        "wall_seconds": time.time() - started,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
