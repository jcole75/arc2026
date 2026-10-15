#!/usr/bin/env python3
"""C23c source-only TP4+EP4 FP8-KV arithmetic (2026-10-15); standard library only.

Reuses the ledger/formulas in c23_flashnext_budget.py without importing or editing
that concurrently owned file. Reference SHA256 at inspection:
2b17922b10bceb2a1586e01254f968c637035987aaceb291e5664d08bfb6e3a7.
Its vLLM HC padding is retained as a conservative cross-engine allowance, NOT an
assertion that stock SGLang allocates identical dense tensors or workspaces.

MTP3 = one unpruned albucino INT4-g32 draft layer, three draft steps, four verify
tokens, full-context draft QSA, shared target embedding/head, no FR-Spec. State
allowances cover radix-disabled serving. Extra-buffer radix and compact replay
are separate runtime qualification questions; neither is silently assumed here.
"""

import argparse
import json
import math

GIB = 2**30
MIB = 2**20
TP = EP = 4
VISIBLE = 23034 * MIB
UTILIZATION = 0.97
BF16 = dict(replicated=1512353048, tp=8320129792, kv_tp2=62914560)
HC_PADDING = 96 * 12 * 10240 * 2
A_LOG_PROMOTION = 864
C23_MTP_BF16 = 1339485696
PAGE = 64
CONTEXT = 59000
MAIN_FP8 = 12 * 1 * 256 * 2
INDEX_BF16 = 12 * 128 * 2 // 4  # ratio=4 compression, NOT TP sharding
DRAFT_FP8_INDEX = (MAIN_FP8 + INDEX_BF16) // 12
STATE_ALLOWANCE = 32 * MIB
VERIFY_TOKENS = 4
GDN_TEMPORAL = 36 * 12 * 128 * 128 * 2
GDN_CONV = 36 * (10240 // TP) * 3 * 2
PLE_STATE = 9 * 10240 * 2
# Stock memory_pool.py: four temporal snapshots + deduplicated conv window
# (D + K - 2 = 6 columns); PLE short-conv snapshots conservatively charged dense.
MTP_EXTRA_STATE = (
    VERIFY_TOKENS * GDN_TEMPORAL
    + 36 * (10240 // TP) * (VERIFY_TOKENS + 4 - 2) * 2
    + VERIFY_TOKENS * PLE_STATE
)


def routed_parameters(experts, layers=48):
    return layers * experts * 3 * 2560 * 640 // EP


def expert_bytes(experts, scheme):
    params = routed_parameters(experts)
    if scheme == "nvfp4":
        return params * 9 // 16 + 48 * experts * 3 * 8 // EP
    if scheme == "int4_g128":
        # Packed INT4 + FP16 scales; GPTQMarlinMoEScheme also retains allocated
        # qzeros (params_dtype, 1/8 the scale elements), although sym kernels
        # don't consume them. g_idx arrays become empty with desc_act=False.
        return params // 2 + params * 2 // 128 + params // (4 * 128)
    raise ValueError(scheme)


def nonexpert_bytes(experts):
    return (
        BF16["replicated"] + BF16["tp"] // TP + BF16["kv_tp2"] // 2
        + HC_PADDING + A_LOG_PROMOTION
        - 48 * (512 - experts) * 2560 * 2
    )


def draft_bytes():
    # C15 BF16 MTP ledger has no separate embedding/head. Replace its routed
    # BF16 payload with 512 experts of INT4 plus BF16 group32 scales. Shape
    # metadata and small runner buffers belong to the runtime allowance.
    params = routed_parameters(512, layers=1)
    return C23_MTP_BF16 - params * 2 + params * 9 // 16


def bandwidth_model(experts, batch, scheme, depth=CONTEXT, packed_scratch=False):
    """Optimistic C23 traffic model, changed to FP8 sparse KV reads.

    Perfect step-local expert reuse, uniform independent top10 routing, 300 GB/s
    per rank. The default omits dequant/gather scratch, collectives, dispatch,
    launches and speculative verification. packed_scratch adds the BF16 pack
    writes and FA2 reads as an alternative traffic estimate (no L2 credit).
    It is neither a measurement nor a strict bound
    for correlated routing. INT4 unused qzeros are not read by the kernel.
    """
    if not batch:
        return 0.0
    params = routed_parameters(experts)
    read_experts = (params * 9 // 16 if scheme == "nvfp4"
                    else params // 2 + params * 2 // 128)
    dense = nonexpert_bytes(experts) - 1271398400 // TP
    touched = 1 - (1 - 10 / experts)**batch
    sparse_kv_read = 12 * 2048 * 256 * 2  # 1 byte/storage element
    scratch_rw = 4 * sparse_kv_read if packed_scratch else 0
    traffic = dense + read_experts * touched + batch * (
        sparse_kv_read + scratch_rw + depth * INDEX_BF16 + 2 * GDN_TEMPORAL
    )
    return batch * 300e9 / traffic


def calculate(reserve_gib=2.75, mtp_extra_gib=0.25, context=CONTEXT, radix_slots=1):
    if reserve_gib < 0 or mtp_extra_gib < 0 or context <= 0 or radix_slots < 1:
        raise ValueError("reserves must be nonnegative; context must be positive")
    target = VISIBLE * UTILIZATION
    padded_context = math.ceil(context / PAGE) * PAGE
    # C23's 32 MiB remains the floor. Stock extra_buffer with default overlap
    # reserves five state slots/request; FP8 KV does not compress these states.
    base_state = max(STATE_ALLOWANCE, radix_slots * (
        GDN_TEMPORAL + GDN_CONV + PLE_STATE + 12 * 4 * (128 * 2 + 3 * 8)
    ))
    result = []
    for scheme in ("nvfp4", "int4_g128"):
        for experts in (448, 384, 320, 256):
            weights = nonexpert_bytes(experts) + expert_bytes(experts, scheme)
            for steps in (0, 3):
                drafter = draft_bytes() if steps else 0
                extra_runtime = mtp_extra_gib * GIB if steps else 0
                # One additional verify padding slot; the baseline 32 MiB/stream
                # allowance already covers the ordinary main-state padding.
                fixed = MTP_EXTRA_STATE if steps else 0
                pool = target - weights - drafter - reserve_gib * GIB - extra_runtime - fixed
                slope = MAIN_FP8 + INDEX_BF16 + (DRAFT_FP8_INDEX if steps else 0)
                state = base_state + (MTP_EXTRA_STATE if steps else 0)
                stream = padded_context * slope + state
                resident = max(0, math.floor(pool / stream))
                need10 = weights + drafter + extra_runtime + fixed + 10 * stream
                result.append(dict(
                    scheme=scheme, pruned_percent=(512-experts)/512*100,
                    experts=experts, experts_per_rank=experts//EP, mtp_steps=steps,
                    target_payload_gib=weights/GIB, drafter_payload_gib=drafter/GIB,
                    runtime_reserve_gib=reserve_gib,
                    extra_mtp_runtime_reserve_gib=extra_runtime/GIB,
                    extra_verify_padding_gib=fixed/GIB,
                    cache_and_state_gib=max(0, pool)/GIB,
                    growing_bytes_per_token_rank=slope,
                    state_allowance_mib_per_stream=state/MIB,
                    stream_gib=stream/GIB, resident_at_context=resident,
                    max_base_runtime_reserve_gib_for_10=(target-need10)/GIB,
                    mtp0_optimistic_traffic_tok_s=(
                        bandwidth_model(experts, resident, scheme, context)
                        if not steps else None),
                    mtp0_traffic_with_packed_scratch_tok_s=(
                        bandwidth_model(experts, resident, scheme, context, packed_scratch=True)
                        if not steps else None),
                ))
    return dict(
        classification="source geometry and C23 ledger; assumed reserves; no measured fit or speed",
        tp=TP, ep=EP, visible_gib=VISIBLE/GIB, utilization=UTILIZATION,
        radix_state_slots_per_stream=radix_slots,
        allocation_target_gib=target/GIB, context=context,
        page_rounded_context=padded_context, main_fp8_bytes_per_token=MAIN_FP8,
        index_bf16_bytes_per_token=INDEX_BF16,
        mtp_additional_bytes_per_token=DRAFT_FP8_INDEX,
        int4_g32_draft_payload_bytes=draft_bytes(),
        mtp_additional_state_bytes_per_stream=MTP_EXTRA_STATE,
        gdn_temporal_bytes=GDN_TEMPORAL, gdn_conv_bytes=GDN_CONV,
        ple_state_bytes=PLE_STATE,
        host_ple_fp8_gib=51200000000/GIB,
        host_ple_bf16_gib=102400000000/GIB,
        memory=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-reserve-gib", type=float, default=2.75)
    p.add_argument("--mtp-runtime-extra-gib", type=float, default=0.25)
    p.add_argument("--context", type=int, default=CONTEXT)
    p.add_argument("--radix-state-slots", type=int, choices=(1, 5), default=1)
    p.add_argument("--markdown", action="store_true")
    args = p.parse_args()
    data = calculate(args.runtime_reserve_gib, args.mtp_runtime_extra_gib,
                     args.context, args.radix_state_slots)
    if not args.markdown:
        print(json.dumps(data, indent=2))
        return
    print("| Weights | Pruned % | Target GiB/rank | MTP0 pool GiB/rank | Resident | MTP3 pool GiB/rank | Resident |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for a, b in zip(data["memory"][::2], data["memory"][1::2]):
        print(f"| {a['scheme']} | {a['pruned_percent']:g} | {a['target_payload_gib']:.6f} | "
              f"{a['cache_and_state_gib']:.6f} | {a['resident_at_context']} | "
              f"{b['cache_and_state_gib']:.6f} | {b['resident_at_context']} |")


if __name__ == "__main__":
    main()
