#!/usr/bin/env python3
"""Bounded agreement/speed probe for Qwen's isolated DeltaNet kernels."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from causal_conv1d import causal_conv1d_fn
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from transformers.models.qwen3_next.modeling_qwen3_next import torch_chunk_gated_delta_rule


def timed(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def errors(a, b):
    a, b = a.detach().float(), b.detach().float()
    delta = (a - b).abs()
    return {
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "rms": delta.square().mean().sqrt().item(),
        "scale_rms": a.square().mean().sqrt().item(),
    }


def delta_probe(seq, heads, dim, repeats):
    torch.manual_seed(20260928)
    shape = (1, seq, heads, dim)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    g = -F.softplus(torch.randn((1, seq, heads), device="cuda", dtype=torch.float32))
    beta = torch.rand((1, seq, heads), device="cuda", dtype=torch.bfloat16)
    kwargs = dict(g=g, beta=beta, initial_state=None, output_final_state=True,
                  use_qk_l2norm_in_kernel=True)
    def run(fn):
        q0, k0, v0 = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
        (out, state), seconds = timed(lambda: fn(q0, k0, v0, **kwargs))
        _, backward = timed(lambda: out.float().square().mean().backward())
        return out, state, (q0.grad, k0.grad, v0.grad), seconds, backward
    slow = run(torch_chunk_gated_delta_rule)
    fast = run(chunk_gated_delta_rule)
    # First calls include Triton compilation; subsequent calls measure steady state.
    slow_times, fast_times = [], []
    for _ in range(repeats):
        _, t = timed(lambda: torch_chunk_gated_delta_rule(q, k, v, **kwargs))
        slow_times.append(t)
        _, t = timed(lambda: chunk_gated_delta_rule(q, k, v, **kwargs))
        fast_times.append(t)
    return {
        "shape": list(shape), "output": errors(slow[0], fast[0]),
        "final_state": errors(slow[1], fast[1]),
        "grads": [errors(x, y) for x, y in zip(slow[2], fast[2])],
        "first_forward_s": {"fallback": slow[3], "fla": fast[3]},
        "backward_s": {"fallback": slow[4], "fla": fast[4]},
        "steady_forward_s": {"fallback": statistics.median(slow_times),
                              "fla": statistics.median(fast_times)},
    }


def conv_probe(seq, channels, repeats):
    torch.manual_seed(20260928)
    x = torch.randn((1, channels, seq), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16) * 0.1
    b = torch.randn(channels, device="cuda", dtype=torch.bfloat16) * 0.1
    def slow_fn(x0, w0, b0):
        return F.silu(F.conv1d(x0, w0.unsqueeze(1), b0, padding=3,
                                 groups=channels)[..., :seq])
    def fast_fn(x0, w0, b0):
        return causal_conv1d_fn(x=x0, weight=w0, bias=b0,
                                activation="silu", seq_idx=None)
    def run(fn):
        x0, w0, b0 = (z.detach().clone().requires_grad_(True) for z in (x, w, b))
        out, forward = timed(lambda: fn(x0, w0, b0))
        _, backward = timed(lambda: out.float().square().mean().backward())
        return out, (x0.grad, w0.grad, b0.grad), forward, backward
    slow = run(slow_fn)
    fast = run(fast_fn)
    slow_times, fast_times = [], []
    for _ in range(repeats):
        _, t = timed(lambda: slow_fn(x, w, b))
        slow_times.append(t)
        _, t = timed(lambda: fast_fn(x, w, b))
        fast_times.append(t)
    return {
        "shape": list(x.shape), "output": errors(slow[0], fast[0]),
        "grads": [errors(a, c) for a, c in zip(slow[1], fast[1])],
        "first_forward_s": {"fallback": slow[2], "causal_conv1d": fast[2]},
        "backward_s": {"fallback": slow[3], "causal_conv1d": fast[3]},
        "steady_forward_s": {"fallback": statistics.median(slow_times),
                              "causal_conv1d": statistics.median(fast_times)},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--channels", type=int, default=384)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    print("delta starting", flush=True)
    delta = delta_probe(a.seq, a.heads, a.dim, a.repeats)
    print("conv starting", flush=True)
    conv = conv_probe(a.seq, a.channels, a.repeats)
    result = {"cuda_device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "delta": delta, "conv": conv,
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
