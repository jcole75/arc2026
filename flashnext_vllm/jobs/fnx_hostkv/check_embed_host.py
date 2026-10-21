#!/usr/bin/env python3
"""GPU check of ARC2_FNX_EMBED_HOST before any server: lookups that read a UVA view of pinned host memory return
bitwise the rows a GPU-resident table returns (vLLM's fused vocab-parallel gather and F.embedding, eager and inside
a CUDA graph), arc2_fnx_plugins.embed_host.offload() frees the table and keeps the same Parameter, and a tied table
stays on the GPU. Also times the gather (decode-sized and prefill-chunk-sized) from GPU vs host memory.
Usage (vLLM venv, one GPU): check_embed_host.py OUT.json
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

VOCAB, HIDDEN, TP = 248320, 2560, 4  # Qwen4Exp embed_tokens, BF16 rows of 5 KB


def timed(fn, iters=20):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return round(a.elapsed_time(b) / iters * 1000, 1)  # us per call


def main():
    out_path = sys.argv[1]
    res = {"t0": time.time()}
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    from arc2_fnx_plugins.embed_host import offload

    shard = VOCAB // TP
    start, end = shard, 2 * shard  # TP rank 1's rows
    w = torch.randn(shard, HIDDEN, dtype=torch.bfloat16, device=dev)
    host = torch.empty(shard, HIDDEN, dtype=torch.bfloat16, pin_memory=True)
    host.copy_(w)
    uva = get_accelerator_view_from_cpu_tensor(host)
    res["uva_device"], res["uva_shape"] = str(uva.device), list(uva.shape)

    def fused(ids, table):
        return ops.vocab_parallel_embedding(ids, table, start, end, 0, VOCAB, VOCAB)  # no added vocab

    ok = True
    cases = {}
    for n in (1, 7, 64, 513, 4096, 8192):
        ids = torch.randint(0, VOCAB, (n,), device=dev, dtype=torch.int32)
        ids[0] = start
        ids[-1] = end - 1
        local = (ids.long() - start).clamp(0, shard - 1)
        c = {"owned": int(((ids >= start) & (ids < end)).sum()),
             "fused_equal": torch.equal(fused(ids, w), fused(ids, uva)),
             "fused_int64_equal": torch.equal(fused(ids.long(), w), fused(ids.long(), uva)),
             "embedding_equal": torch.equal(F.embedding(local, w), F.embedding(local, uva))}
        ok &= c["fused_equal"] and c["fused_int64_equal"] and c["embedding_equal"]
        cases[n] = c
    res["eager"] = cases

    # CUDA graph: capture both lookups on static buffers, replay with fresh ids, compare to the GPU table eagerly
    n = 64
    ids_s = torch.randint(0, VOCAB, (n,), device=dev, dtype=torch.int32)
    loc_s = torch.zeros(n, device=dev, dtype=torch.long)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fused(ids_s, uva)
            F.embedding(loc_s, uva)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o_fused = fused(ids_s, uva)
        o_emb = F.embedding(loc_s, uva)
    graph_ok = True
    for _ in range(8):
        ids_s.copy_(torch.randint(0, VOCAB, (n,), device=dev, dtype=torch.int32))
        loc_s.copy_((ids_s.long() - start).clamp(0, shard - 1))
        g.replay()
        torch.cuda.synchronize()
        graph_ok &= torch.equal(o_fused, fused(ids_s, w)) and torch.equal(o_emb, F.embedding(loc_s, w))
    res["cuda_graph_equal"] = bool(graph_ok)
    ok &= graph_ok

    # timings: decode-sized and prefill-chunk-sized gathers
    tim = {}
    for n in (32, 8192):
        ids = torch.randint(0, VOCAB, (n,), device=dev, dtype=torch.int32)
        tim[f"fused_{n}_gpu_us"] = timed(lambda: fused(ids, w))
        tim[f"fused_{n}_host_us"] = timed(lambda: fused(ids, uva))
        loc = (ids.long() - start).clamp(0, shard - 1)
        tim[f"embedding_{n}_gpu_us"] = timed(lambda: F.embedding(loc, w))
        tim[f"embedding_{n}_host_us"] = timed(lambda: F.embedding(loc, uva))
    res["timings"] = tim
    del uva, host

    # offload() on a module tree shaped like the model: frees embed_tokens, keeps the Parameter, leaves lm_head alone
    def layer(cls, weight):
        m = cls.__new__(cls)
        torch.nn.Module.__init__(m)
        m.weight = torch.nn.Parameter(weight, requires_grad=False)
        return m

    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.embed_tokens = layer(VocabParallelEmbedding, w.clone())
    root.lm_head = layer(ParallelLMHead, torch.randn(shard, HIDDEN, dtype=torch.bfloat16, device=dev))
    param = root.model.embed_tokens.weight
    ref = param.detach().clone()
    lm_ptr = root.lm_head.weight.data_ptr()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(dev)
    freed = offload(root)
    after = torch.cuda.memory_allocated(dev)
    off = {"freed_bytes": freed, "allocated_drop": before - after, "table_bytes": shard * HIDDEN * 2,
           "same_parameter": root.model.embed_tokens.weight is param, "is_cuda": param.is_cuda,
           "bitwise_after": torch.equal(param, ref), "lm_head_untouched": root.lm_head.weight.data_ptr() == lm_ptr,
           "second_call_freed": offload(root)}
    off["ok"] = (off["freed_bytes"] == off["table_bytes"] and off["allocated_drop"] >= off["table_bytes"]
                 and off["same_parameter"] and off["is_cuda"] and off["bitwise_after"] and off["lm_head_untouched"]
                 and off["second_call_freed"] == 0)
    tied = torch.nn.Module()
    tied.model = torch.nn.Module()
    tied.model.embed_tokens = layer(VocabParallelEmbedding, torch.randn(1024, HIDDEN, dtype=torch.bfloat16, device=dev))
    tied.lm_head = layer(ParallelLMHead, torch.empty(0, device=dev))
    tied.lm_head.weight = tied.model.embed_tokens.weight
    ptr = tied.model.embed_tokens.weight.data_ptr()
    off["tied_freed"] = offload(tied)
    off["tied_kept"] = off["tied_freed"] == 0 and tied.model.embed_tokens.weight.data_ptr() == ptr
    off["ok"] = off["ok"] and off["tied_kept"]
    res["offload"] = off
    ok &= off["ok"]
    res["ok"] = bool(ok)
    res["seconds"] = round(time.time() - res.pop("t0"), 1)
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
    print("SUMMARY", json.dumps({"ok": res["ok"], "cuda_graph_equal": res["cuda_graph_equal"],
                                 "offload_ok": off["ok"], "timings": tim}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
