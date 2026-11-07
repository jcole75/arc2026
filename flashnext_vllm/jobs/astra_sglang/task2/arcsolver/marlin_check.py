"""GPU numerical regression for the pinned GPTQ Marlin EP-mask correction.

Run with the patched Pennyroyal Python environment on a CUDA GPU. This uses
small random weights, never model weights or ARC answers. It compares the sum
of four expert shards with a dense reference using the same quantized weights.
The production GPTQ apply method and Marlin runner are both exercised.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from sgl_kernel.scalar_type import scalar_types
# Initialize the public quantization registry first, as the server does. Direct
# import of the hardware adapter otherwise creates a package import cycle.
import sglang.srt.layers.quantization
from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import GPTQMarlinMoEKernel
from sglang.srt.layers.moe.moe_runner.marlin import fused_experts_none_to_marlin
from sglang.test.test_marlin_utils import marlin_quantize


def weights(experts, output, hidden, group_size=128):
    fields = [[] for _ in range(5)]
    for _ in range(experts):
        weight = torch.randn(hidden, output, device='cuda', dtype=torch.bfloat16) / 20
        ref, packed, scale, indices, permutation, _ = marlin_quantize(
            weight, scalar_types.uint4b8, group_size, False)
        for values, value in zip(fields, (ref, packed, scale, indices, permutation)):
            values.append(value)
    return tuple(torch.stack(values).contiguous() for values in fields)


def main(compressed_draft=False):
    torch.cuda.set_per_process_memory_fraction(0.125)
    torch.manual_seed(1701)
    experts, hidden, intermediate, topk = 16, 2560, 640, 10
    group_size = 32 if compressed_draft else 128
    ref1, q1, s1, gi1, pi1 = weights(experts, 2*intermediate, hidden, group_size)
    ref2, q2, s2, gi2, pi2 = weights(experts, hidden, intermediate, group_size)
    config = SimpleNamespace(is_gated=True, activation='silu', routed_scaling_factor=None,
                             gemm1_clamp_limit=None, gemm1_alpha=None, swiglu_limit=None,
                             num_experts=experts)

    class Runner:
        def run(self, dispatch, quant_info):
            return fused_experts_none_to_marlin(dispatch, quant_info, config)

    kernel = GPTQMarlinMoEKernel(SimpleNamespace(weight_bits=4))
    kernel.is_k_full = True
    kernel.runner = Runner()
    if compressed_draft:
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import CompressedTensorsWNA16MoE
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        # Exercise the exact post-load apply_weights route used by the draft.
        scheme = CompressedTensorsWNA16MoE.__new__(CompressedTensorsWNA16MoE)
        scheme.num_bits = 4; scheme.sym = True; scheme.is_k_full = True
        scheme.moe_runner_config = config
    results = []
    for batch, all_masked in ((1, False), (12, False), (64, False), (12, True)):
        x = torch.randn(batch, hidden, device='cuda', dtype=torch.bfloat16)
        logits = torch.randn(batch, experts, device='cuda', dtype=torch.float32)
        probabilities, ids = torch.softmax(logits, -1).topk(topk, -1)
        ids = ids.to(torch.int32)
        reference = torch.zeros_like(x, dtype=torch.float32)
        if not all_masked:
            for token in range(batch):
                for route in range(topk):
                    expert = int(ids[token, route])
                    pair = x[token] @ ref1[expert]
                    gate, up = pair.chunk(2)
                    # The fused activation multiplies in float before the bf16 cast.
                    activation = (torch.nn.functional.silu(gate.float())*up.float()).to(x.dtype)
                    reference[token] += (activation @ ref2[expert]).float()*probabilities[token, route]
        actual = torch.zeros_like(reference)
        for rank in range(4):
            start, end = rank*4, (rank+1)*4
            mapping = torch.full((experts,), -1, device='cuda', dtype=torch.int32)
            if not all_masked:
                mapping[start:end] = torch.arange(4, device='cuda', dtype=torch.int32)
            layer = SimpleNamespace(
                w13_qweight=q1[start:end], w2_qweight=q2[start:end],
                w13_scales=s1[start:end], w2_scales=s2[start:end],
                w13_g_idx=gi1[start:end], w2_g_idx=gi2[start:end],
                w13_g_idx_sort_indices=pi1[start:end], w2_g_idx_sort_indices=pi2[start:end],
                dispatcher=SimpleNamespace(local_expert_mapping=mapping))
            top = SimpleNamespace(topk_ids=mapping[ids.long()], topk_weights=probabilities,
                                  router_logits=logits)
            dispatch = SimpleNamespace(hidden_states=x, topk_output=top)
            if compressed_draft:
                layer.w13_weight_packed=layer.w13_qweight;layer.w2_weight_packed=layer.w2_qweight
                layer.w13_weight_scale=layer.w13_scales;layer.w2_weight_scale=layer.w2_scales
                layer.w13_weight_g_idx=layer.w13_g_idx;layer.w2_weight_g_idx=layer.w2_g_idx
                layer.workspace=marlin_make_workspace(x.device,4)
                dispatch.topk_output=StandardTopKOutput(topk_weights=probabilities,
                    topk_ids=top.topk_ids,router_logits=logits)
                answer=scheme.apply_weights(layer,dispatch)
            else:answer=kernel.apply(layer, dispatch)
            actual += answer.hidden_states.float()
        torch.cuda.synchronize()
        assert torch.isfinite(actual).all()
        if all_masked:
            assert torch.count_nonzero(actual).item() == 0
        else:
            torch.testing.assert_close(actual, reference, rtol=0.05, atol=0.25)
        row = dict(batch=batch, all_masked=all_masked, group_size=group_size,
                   max_absolute_error=float((actual-reference).abs().max()), passed=True)
        results.append(row)
        print(json.dumps(row), flush=True)
    destination = 'marlin-draft-check.json' if compressed_draft else 'marlin-ep-check.json'
    Path(destination).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    import sys
    main('--compressed-draft' in sys.argv)
