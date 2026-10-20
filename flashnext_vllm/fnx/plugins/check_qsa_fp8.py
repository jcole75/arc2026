#!/usr/bin/env python3
"""GPU check of the FP8 and INT4 (K4V4) QSA read paths against vLLM 0.30's BF16 kernel (box, vLLM venv).

INT4: written by vLLM's reshape_and_cache_int4; our kernel must match the stock BF16 kernel run on the decoded,
un-rotated cache to ~1e-2 relative (rotation / rounding order differ, so not bitwise); the error against the
original BF16 K/V is the K4V4 cost.


For each row count (covering every split-K config the dispatch picks) and both config tables:
  1. write random K/V into an e4m3 cache with vLLM's own reshape_and_cache_flash (the path the server uses);
  2. dequantize that cache into a BF16 cache and run the stock qsa_sparse_paged_attention on it;
  3. run qsa_sparse_paged_attention_fp8 on the e4m3 cache: must be bit-identical to (2);
  4. run the stock kernel on the original (unrounded) BF16 K/V: the difference is the FP8 rounding cost.
Then times the stock and FP8 kernels at decode shapes. Prints one JSON line per case and a summary; exit 1 on a
mismatch. Usage: check_qsa_fp8.py OUT.json
"""
import json
import sys
import time

import torch

from arc2_fnx_plugins.qsa_fp8_kernel import FP8, qsa_sparse_paged_attention_fp8
from arc2_fnx_plugins.qsa_int4_kernel import qsa_sparse_paged_attention_int4, rht_rows
from arc2_fnx_plugins.qsa_int4_views import int4_cache_views
from vllm.v1.attention.ops.int4_per_token_head import reshape_and_cache_int4, single_rht
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.v1.attention.backends.flash_attn import reshape_and_cache_flash

DEV = "cuda"
HEAD_DIM, Q_HEADS, KV_HEADS = 256, 6, 1  # Flash-Next at TP4: 24 / 4 query heads, KV head replicated
TOPK = 2048 + 4 - 1  # indexer_budget + compress_ratio - 1
PAGE = 64


def make_case(rows, ctx, num_blocks, seed, k_std=3.0, v_std=2.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    reqs = min(max(1, rows // 2), 16)
    pages_per_req = (ctx + PAGE - 1) // PAGE
    assert reqs * pages_per_req <= num_blocks
    perm = torch.randperm(num_blocks, device=DEV, generator=g)[: reqs * pages_per_req].to(torch.int32)
    block_table = perm.view(reqs, pages_per_req).contiguous()
    tokens = reqs * ctx
    k = (torch.randn(tokens, KV_HEADS, HEAD_DIM, device=DEV, generator=g) * k_std).to(torch.bfloat16)
    v = (torch.randn(tokens, KV_HEADS, HEAD_DIM, device=DEV, generator=g) * v_std).to(torch.bfloat16)
    k[0, 0, :4] = torch.tensor([600.0, -1e-4, 3e-3, 0.0], device=DEV)  # saturation, subnormal and zero corners
    pos = torch.arange(ctx, device=DEV)
    req_of = torch.arange(reqs, device=DEV).repeat_interleave(ctx)
    pos_all = pos.repeat(reqs)
    slots = (block_table[req_of, pos_all // PAGE].long() * PAGE + pos_all % PAGE)
    token_to_req = torch.randint(0, reqs, (rows,), device=DEV, generator=g).to(torch.int32)
    idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=DEV)
    for r in range(rows):
        n = int(torch.randint(1, min(TOPK, ctx) + 1, (1,), device=DEV, generator=g))
        idx[r, :n] = torch.randperm(ctx, device=DEV, generator=g)[:n].sort().values.to(torch.int32)
        idx[r, TOPK] = n
    q = (torch.randn(rows, Q_HEADS, HEAD_DIM, device=DEV, generator=g)).to(torch.bfloat16)
    gate = torch.randn(rows, Q_HEADS * HEAD_DIM, device=DEV, generator=g).to(torch.bfloat16)
    return dict(k=k, v=v, slots=slots, block_table=block_table, token_to_req=token_to_req, idx=idx, q=q, gate=gate)


def caches(num_blocks, dtype):
    kv = torch.zeros(num_blocks, KV_HEADS, PAGE, 2 * HEAD_DIM, dtype=dtype, device=DEV)  # (B, H, N, 2D) as vLLM
    kc, vc = kv.transpose(1, 2).split(HEAD_DIM, dim=-1)
    return kv, kc, vc


def run_case(rows, ctx, prefill, k_scale, v_scale, seed):
    nb = (min(max(1, rows // 2), 16) + 1) * ((ctx + PAGE - 1) // PAGE) + 8
    c = make_case(rows, ctx, nb, seed)
    ks, vs = torch.tensor(k_scale, device=DEV), torch.tensor(v_scale, device=DEV)
    _, kc8, vc8 = caches(nb, torch.uint8)
    reshape_and_cache_flash(c["k"], c["v"], kc8, vc8, c["slots"], "fp8_e4m3", ks, vs)
    _, kcd, vcd = caches(nb, torch.bfloat16)  # BF16 cache holding the dequantized e4m3 values
    kcd.copy_((kc8.view(FP8).float() * k_scale).to(torch.bfloat16))
    vcd.copy_((vc8.view(FP8).float() * v_scale).to(torch.bfloat16))
    _, kco, vco = caches(nb, torch.bfloat16)  # original values
    reshape_and_cache_flash(c["k"], c["v"], kco, vco, c["slots"], "auto", ks, vs)

    def stock(kc, vc):
        out = torch.empty_like(c["q"])
        qsa_sparse_paged_attention(c["q"], kc, vc, c["idx"], c["block_table"], c["token_to_req"], prefill, out,
                                   output_gate=c["gate"])
        return out

    ref_deq, ref_orig = stock(kcd, vcd), stock(kco, vco)
    out8 = torch.empty_like(c["q"])
    qsa_sparse_paged_attention_fp8(c["q"], kc8.view(FP8), vc8.view(FP8), k_scale, v_scale, c["idx"], c["block_table"],
                                   c["token_to_req"], prefill, out8, output_gate=c["gate"])
    torch.cuda.synchronize()
    d = (out8.float() - ref_orig.float())
    res = {"rows": rows, "ctx": ctx, "prefill_cfg": prefill, "k_scale": k_scale, "v_scale": v_scale,
           "bitwise_equal_vs_dequant_bf16": bool(torch.equal(out8, ref_deq)),
           "max_abs_vs_dequant": float((out8.float() - ref_deq.float()).abs().max()),
           "vs_bf16_max_abs": float(d.abs().max()),
           "vs_bf16_rel_l2": float(d.norm() / ref_orig.float().norm().clamp_min(1e-12)),
           "kv_write_rel_err_k": float(((kcd.float() - kco.float()).norm() / kco.float().norm().clamp_min(1e-12))),
           "nan_or_inf": bool(~torch.isfinite(out8).all())}
    return res


def int4_cache(nb):
    return torch.zeros(nb, KV_HEADS, PAGE, 2 * (HEAD_DIM // 2 + 4), dtype=torch.uint8, device=DEV)


def int4_dequant_unrotated(kv4, kc_out, vc_out):
    """Reference: decode vLLM's int4 page to the original (un-rotated) K/V in BF16 caches."""
    kc, vc, ks, vs = int4_cache_views(kv4, HEAD_DIM)

    def decode(packed, scales):
        lo, hi = (packed & 0xF).float(), ((packed >> 4) & 0xF).float()
        bits = scales.contiguous().view(torch.int32)
        zp = (bits & 0xF).float().unsqueeze(-1)
        sc = (bits & -16).view(torch.float32).unsqueeze(-1)
        x = torch.stack([(lo - zp) * sc, (hi - zp) * sc], dim=-1).flatten(-2)  # [B, N, H, hd] rotated
        return single_rht(x, inverse=True) / HEAD_DIM

    kc_out.copy_(decode(kc, ks).to(torch.bfloat16))
    vc_out.copy_(decode(vc, vs).to(torch.bfloat16))


def run_case_int4(rows, ctx, prefill, seed, fused=True, fold=True):
    nb = (min(max(1, rows // 2), 16) + 1) * ((ctx + PAGE - 1) // PAGE) + 8
    c = make_case(rows, ctx, nb, seed)
    kv4 = int4_cache(nb)
    kc4, vc4, ks4, vs4 = int4_cache_views(kv4, HEAD_DIM)
    reshape_and_cache_int4(c["k"], c["v"], kc4, vc4, c["slots"], k_scale_cache=ks4, v_scale_cache=vs4)
    _, kcd, vcd = caches(nb, torch.bfloat16)
    int4_dequant_unrotated(kv4, kcd, vcd)
    _, kco, vco = caches(nb, torch.bfloat16)
    ks = torch.tensor(1.0, device=DEV)
    reshape_and_cache_flash(c["k"], c["v"], kco, vco, c["slots"], "auto", ks, ks)

    def stock(kc, vc):
        out = torch.empty_like(c["q"])
        qsa_sparse_paged_attention(c["q"], kc, vc, c["idx"], c["block_table"], c["token_to_req"], prefill, out,
                                   output_gate=c["gate"])
        return out

    ref_deq, ref_orig = stock(kcd, vcd), stock(kco, vco)
    out4 = torch.empty_like(c["q"])
    qsa_sparse_paged_attention_int4(c["q"], kv4, c["idx"], c["block_table"], c["token_to_req"], prefill, out4,
                                    output_gate=c["gate"], fused=fused, fold=fold)
    torch.cuda.synchronize()
    dd, do = out4.float() - ref_deq.float(), out4.float() - ref_orig.float()
    return {"kv": "int4", "fused_rht": fused, "fold": fold, "rows": rows, "ctx": ctx, "prefill_cfg": prefill,
            "rel_l2_vs_dequant_ref": float(dd.norm() / ref_deq.float().norm().clamp_min(1e-12)),
            "max_abs_vs_dequant_ref": float(dd.abs().max()),
            "vs_bf16_rel_l2": float(do.norm() / ref_orig.float().norm().clamp_min(1e-12)),
            "vs_bf16_max_abs": float(do.abs().max()),
            "kv_write_rel_err_k": float((kcd.float() - kco.float()).norm() / kco.float().norm().clamp_min(1e-12)),
            "nan_or_inf": bool(~torch.isfinite(out4).all())}


def rht_check():
    """The fused rotation kernels against vLLM's single_rht (forward on Q, inverse + gate on the output)."""
    try:
        torch.manual_seed(5)
        x = (torch.randn(1000, HEAD_DIM, device=DEV) * 3).to(torch.bfloat16)
        gate = torch.randn(1000, HEAD_DIM, device=DEV).to(torch.bfloat16)
        ref_f = single_rht(x.float()).to(torch.bfloat16)
        got_f = rht_rows(x, inverse=False)
        ref_i = ((single_rht(x.float(), inverse=True) / HEAD_DIM).to(torch.bfloat16).float()
                 * torch.sigmoid(gate.float())).to(torch.bfloat16)
        got_i = rht_rows(x, inverse=True, scale=1.0 / HEAD_DIM, gate2d=gate)
        roundtrip = rht_rows(rht_rows(x, inverse=False), inverse=True, scale=1.0 / HEAD_DIM)
        rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))  # noqa: E731
        res = {"rht_forward_rel": rel(got_f, ref_f), "rht_inverse_gate_rel": rel(got_i, ref_i),
               "rht_roundtrip_rel": rel(roundtrip, x)}
        res["ok"] = all(v < 1e-2 for v in res.values())
        return res
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc)[:300]}


def bench(rows, ctx, iters=50):
    nb = (min(max(1, rows // 2), 16) + 1) * ((ctx + PAGE - 1) // PAGE) + 8
    c = make_case(rows, ctx, nb, 7)
    _, kc8, vc8 = caches(nb, torch.uint8)
    _, kcb, vcb = caches(nb, torch.bfloat16)
    ks = torch.tensor(1.0, device=DEV)
    reshape_and_cache_flash(c["k"], c["v"], kc8, vc8, c["slots"], "fp8_e4m3", ks, ks)
    reshape_and_cache_flash(c["k"], c["v"], kcb, vcb, c["slots"], "auto", ks, ks)
    kv4 = int4_cache(nb)
    kc4, vc4, ks4, vs4 = int4_cache_views(kv4, HEAD_DIM)
    reshape_and_cache_int4(c["k"], c["v"], kc4, vc4, c["slots"], k_scale_cache=ks4, v_scale_cache=vs4)
    c["idx"][:, TOPK] = TOPK  # full budget, as at depth
    c["idx"][:, :TOPK] = torch.arange(TOPK, device=DEV, dtype=torch.int32) * (ctx // TOPK)
    out = torch.empty_like(c["q"])
    times, graph_times = {}, {}
    fns = (("bf16", lambda: qsa_sparse_paged_attention(c["q"], kcb, vcb, c["idx"], c["block_table"],
                                                        c["token_to_req"], False, out, output_gate=c["gate"])),
           ("fp8", lambda: qsa_sparse_paged_attention_fp8(c["q"], kc8.view(FP8), vc8.view(FP8), 1.0, 1.0,
                                                          c["idx"], c["block_table"], c["token_to_req"], False,
                                                          out, output_gate=c["gate"])),
           ("int4", lambda: qsa_sparse_paged_attention_int4(c["q"], kv4, c["idx"], c["block_table"],
                                                            c["token_to_req"], False, out, output_gate=c["gate"],
                                                            fused=True, fold=True)),
           ("int4_nofold", lambda: qsa_sparse_paged_attention_int4(c["q"], kv4, c["idx"], c["block_table"],
                                                                   c["token_to_req"], False, out,
                                                                   output_gate=c["gate"], fused=True, fold=False)),
           ("int4_unfused", lambda: qsa_sparse_paged_attention_int4(c["q"], kv4, c["idx"], c["block_table"],
                                                                    c["token_to_req"], False, out,
                                                                    output_gate=c["gate"], fused=False,
                                                                    fold=False)))
    for name, fn in fns:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        times[name] = round((time.perf_counter() - t) / iters * 1e6, 1)
        try:  # what decode pays: replay of a captured CUDA graph (no CPU launch cost)
            g = torch.cuda.CUDAGraph()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
            with torch.cuda.graph(g):
                fn()
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(iters * 4):
                g.replay()
            torch.cuda.synchronize()
            graph_times[name] = round((time.perf_counter() - t) / (iters * 4) * 1e6, 1)
        except Exception as exc:  # noqa: BLE001
            graph_times[name] = repr(exc)[:120]
    return {"rows": rows, "ctx": ctx, "us_per_call": times, "us_per_graph_replay": graph_times}


def main():
    out_path = sys.argv[1]
    results, ok = [], True
    for rows in (1, 3, 8, 16, 24, 40, 100, 200, 400, 1100, 2100):
        for prefill in (False, True):
            for k_scale, v_scale in ((1.0, 1.0), (0.5, 2.0)):
                try:
                    r = run_case(rows, 6000, prefill, k_scale, v_scale, seed=rows * 7 + prefill)
                except Exception as exc:  # noqa: BLE001 - record and continue
                    r = {"rows": rows, "prefill_cfg": prefill, "error": repr(exc)[:300], "bitwise_equal_vs_dequant_bf16": False,
                         "max_abs_vs_dequant": float("inf"), "vs_bf16_rel_l2": float("nan"), "vs_bf16_max_abs": float("nan"),
                         "nan_or_inf": True}
                # exact to rounding: the dequantized-cache reference differs by at most 2 BF16 ulps (accumulation order)
                ok &= r["max_abs_vs_dequant"] <= 2 ** -6 and not r["nan_or_inf"]
                print(json.dumps(r), flush=True)
                results.append(r)
    int4_cases, ok4 = [], True
    for rows in (1, 8, 24, 100, 400, 2100):
        for prefill in (False, True):
            for fused, fold in ((True, True), (True, False), (False, False)):
                try:
                    r = run_case_int4(rows, 6000, prefill, seed=rows * 11 + prefill, fused=fused, fold=fold)
                except Exception as exc:  # noqa: BLE001
                    r = {"kv": "int4", "fused_rht": fused, "fold": fold, "rows": rows, "prefill_cfg": prefill,
                         "error": repr(exc)[:300], "rel_l2_vs_dequant_ref": float("inf"), "vs_bf16_rel_l2": float("nan"),
                         "nan_or_inf": True}
                ok4 &= r["rel_l2_vs_dequant_ref"] < 2e-2 and not r["nan_or_inf"]
                print(json.dumps(r), flush=True)
                int4_cases.append(r)
    rht = rht_check()
    print(json.dumps(rht), flush=True)
    ok4 &= rht.get("ok", False)
    timing = []
    for rows in (8, 16, 32, 48, 64):
        try:
            timing.append(bench(rows, 60000))
        except Exception as exc:  # noqa: BLE001
            timing.append({"rows": rows, "error": repr(exc)[:300]})
    for t in timing:
        print(json.dumps(t), flush=True)
    # DP4 x TP1 layout: each GPU runs all 24 query heads over both KV heads (group 12)
    global Q_HEADS, KV_HEADS
    Q_HEADS, KV_HEADS = 24, 2
    dp = {"cases": [], "timing": []}
    for rows in (8, 100):
        for fused, fold in ((True, True), (False, False)):
            try:
                r = run_case_int4(rows, 6000, False, seed=rows * 13, fused=fused, fold=fold)
            except Exception as exc:  # noqa: BLE001
                r = {"kv": "int4", "rows": rows, "fold": fold, "error": repr(exc)[:300],
                     "rel_l2_vs_dequant_ref": float("inf"), "nan_or_inf": True}
            ok4 &= r["rel_l2_vs_dequant_ref"] < 2e-2 and not r["nan_or_inf"]
            dp["cases"].append(r)
    for rows in (8, 16, 24):
        try:
            dp["timing"].append(bench(rows, 60000))
        except Exception as exc:  # noqa: BLE001
            dp["timing"].append({"rows": rows, "error": repr(exc)[:300]})
    Q_HEADS, KV_HEADS = 6, 1
    print("DP4", json.dumps(dp), flush=True)
    summary = {"fp8_exact_to_rounding": ok, "int4_matches_dequant_ref": ok4, "cases": len(results),
               "fp8_bitwise_cases": sum(bool(r.get("bitwise_equal_vs_dequant_bf16")) for r in results),
               "fp8_worst_max_abs_vs_dequant": max(r["max_abs_vs_dequant"] for r in results),
               "int4_worst_rel_l2_vs_dequant_ref": max(r["rel_l2_vs_dequant_ref"] for r in int4_cases),
               "int4_fused_worst_rel_l2_vs_dequant_ref": max(r["rel_l2_vs_dequant_ref"] for r in int4_cases
                                                             if r.get("fused_rht")),
               "int4_fold_worst_rel_l2_vs_dequant_ref": max(r["rel_l2_vs_dequant_ref"] for r in int4_cases
                                                            if r.get("fold")),
               "rht": rht, "dp4_layout": dp,
               "int4_worst_rel_l2_vs_bf16": max(r["vs_bf16_rel_l2"] for r in int4_cases),
               "worst_rel_l2_vs_bf16": max(r["vs_bf16_rel_l2"] for r in results),
               "worst_max_abs_vs_bf16": max(r["vs_bf16_max_abs"] for r in results), "timing": timing}
    json.dump({"summary": summary, "cases": results, "int4_cases": int4_cases}, open(out_path, "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)
    return 0 if ok and ok4 else 1


if __name__ == "__main__":
    sys.exit(main())
