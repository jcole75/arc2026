"""Paged sparse decode on Ada using the pinned QSA Triton attention kernel.

Installed into SGLang's qsa package by serving_patches.py. The kernel already
converts cached keys and values to the query dtype, so FP8 KV and BF16 queries
work together without the FA4 fallback's equal-dtype/architecture restriction.
"""
from functools import lru_cache
import json
from pathlib import Path

import torch
import triton
from sglang.srt.layers.attention.qsa.sparse_attn import _sparse_gqa_chunk_prefill


@lru_cache(maxsize=32)
def row_offsets(rows, device):
    # Treat each decode query as a one-token sequence. Physical cache indices
    # address the shared pool directly, so every virtual sequence starts at 0.
    return (torch.arange(rows+1, dtype=torch.int32, device=device),
            torch.zeros(rows+1, dtype=torch.int32, device=device))


def physical_slots(indices, req_to_token, row_requests, lengths):
    """Resolve the live request table, including captured decode graphs.

    QSA's graph metadata deliberately carries a one-column dummy token table.
    The stable request-to-token pool and refreshed row request IDs are the
    authoritative addressing inputs used by SGLang's own paged decode path.
    """
    valid = (indices >= 0) & (indices < lengths[:, None])
    safe = indices.clamp(min=0, max=req_to_token.shape[1]-1).long()
    slots = req_to_token[row_requests.long()[:, None], safe]
    return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)


def serial_sparse_decode(q, k, v, slots, lengths, scale):
    rows, heads, dim = q.shape
    if rows == 0:
        return torch.empty_like(q)
    assert k.shape == v.shape and k.shape[-1] == dim
    assert heads % k.shape[1] == 0
    assert slots.shape[0] == rows and lengths.numel() == rows
    cu_q, cu_k = row_offsets(rows, q.device)
    group = heads // k.shape[1]
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(1, rows*k.shape[1])](
        q, k, v, out, slots, cu_q, cu_k, lengths, scale, slots.shape[-1],
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        slots.stride(0), 0, slots.stride(1),
        NUM_KV_HEADS=k.shape[1], GROUP_SIZE=group,
        BLOCK_M=max(16, triton.next_power_of_2(group)), BLOCK_N=32,
        HEAD_DIM=dim, num_warps=8, num_stages=2)
    # Empty graph-padding rows must emit zero rather than the kernel's 0/0.
    present = (slots >= 0).any(dim=1)
    return torch.where(present[:, None, None], out, torch.zeros_like(out))


def sparse_decode(q, k, v, slots, lengths, scale):
    from sglang.srt.layers.attention.qsa.arc_l4_split import sparse_decode as split_decode
    return split_decode(q, k, v, slots, lengths, scale)


def self_test(destination, kv_dtype=None):
    """Compare sparse FP8 decode and graph replay with a float32 reference."""
    # This check runs in its own process before model workers are started.
    torch.cuda.set_per_process_memory_fraction(0.125)
    torch.manual_seed(1701)
    torch.backends.cuda.matmul.allow_tf32 = False
    kv_dtype = kv_dtype or torch.float8_e4m3fn
    results = []
    for rows, selected, kv_heads, holes in ((1, 128, 1, False), (12, 512, 1, False),
                                           (12, 8195, 1, False), (6, 1025, 2, True)):
        capacity, heads, dim = max(selected*2, 1024), 6*kv_heads, 256
        q = torch.randn(rows, heads, dim*(2 if holes else 1),
                        device='cuda', dtype=torch.bfloat16)*0.5
        if holes:q=q[..., ::2]
        k = (torch.randn(capacity, kv_heads, dim, device='cuda')*0.5).to(kv_dtype)
        v = torch.randn(capacity, kv_heads, dim, device='cuda').to(kv_dtype)
        slots = torch.full((rows, selected), -1, device='cuda', dtype=torch.int32)
        lengths = torch.tensor([min(selected, n) for n in
                                ([17] if rows == 1 else [0, 1, 17, 31, 63, 127, 255, 511,
                                                        1023, 2048, 4096, selected])],
                               dtype=torch.int32, device='cuda')
        if holes:lengths=torch.tensor([0]+[selected]*(rows-1),dtype=torch.int32,device='cuda')
        for row, count in enumerate(lengths.tolist()):
            slots[row, :count] = torch.randperm(capacity, device='cuda')[:count].to(torch.int32)
        if holes:
            slots[:, :33]=-1;slots[:, 40::7]=-1
        # Test the production logical-to-physical mapping, not only the math
        # after mapping. Include non-identity request IDs and move them on replay.
        request_table = torch.zeros(rows*2, selected, device='cuda', dtype=torch.int32)
        row_requests = torch.arange(rows, device='cuda', dtype=torch.int32)*2+1
        logical = torch.arange(selected, device='cuda', dtype=torch.int32)[None, :].expand(rows, -1).clone()
        logical = torch.where((logical < lengths[:, None]) & (slots >= 0), logical, -1)
        request_table[row_requests.long()] = slots.clamp_min(0)
        def mapped_decode():
            mapped = physical_slots(logical, request_table, row_requests, lengths)
            return sparse_decode(q, k, v, mapped, lengths, scale)
        scale = dim**-0.5
        def reference():
            answer = torch.zeros_like(q, dtype=torch.float32)
            for row in range(rows):
                indices = slots[row][slots[row] >= 0].long()
                if indices.numel():
                    for group in range(kv_heads):
                        part=slice(group*6,(group+1)*6)
                        kf,vf=k[:,group].float(),v[:,group].float()
                        probability = torch.softmax((q[row,part].float() @ kf[indices].T)*scale, dim=-1)
                        answer[row,part] = probability @ vf[indices]
            return answer
        actual = mapped_decode()
        torch.cuda.synchronize()
        expected = reference()
        torch.testing.assert_close(actual.float(), expected, rtol=0.03, atol=0.02)
        # Capture on a non-default stream, then change the inputs and replay.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                mapped_decode()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replayed = mapped_decode()
        q.copy_(torch.randn_like(q)*0.5)
        row_requests.sub_(1)
        for row, count in enumerate(lengths.tolist()):
            slots[row, :count] = torch.randperm(capacity, device='cuda')[:count].to(torch.int32)
        if holes:
            slots[:, :33]=-1;slots[:, 40::7]=-1
        request_table[row_requests.long()] = slots.clamp_min(0)
        graph.replay()
        torch.cuda.synchronize()
        expected = reference()
        torch.testing.assert_close(replayed.float(), expected, rtol=0.03, atol=0.02)
        assert torch.isfinite(replayed).all()
        result = dict(rows=rows, selected_slots=selected, kv_dtype=str(kv_dtype),
                      kv_heads=kv_heads, noncontiguous_query_and_selection_holes=holes,
                      gpu=torch.cuda.get_device_name(), eager_passed=True,
                      graph_replay_passed=True,
                      live_request_mapping_replay_passed=True,
                      max_absolute_error=float((replayed.float()-expected).abs().max()))
        results.append(result)
        print(json.dumps(result), flush=True)
    Path(destination).write_text(json.dumps(results, indent=2))
