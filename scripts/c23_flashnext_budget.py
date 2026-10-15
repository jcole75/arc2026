#!/usr/bin/env python3
"""C23 desk arithmetic; no model weights, GPU, downloads or labels required.

Ledger: four C15 header-model-bf16-*.safetensors.json files, RadixArk revision
7b719225242aacd3dbd3f9407468c2ee9a9d2594. Native v0.30 model.py, hyperconnection,
PLE, QSA, indexer and Marlin source were inspected separately. Header bytes are
not a measurement of CUDA allocation; runtime reserve is explicitly assumed.
"""
import json
import math

GIB = 2**30
VISIBLE = 23034 * 2**20
UTILIZATION = .97
RUNTIME_RESERVE = 2.75 * GIB
# Exact logical BF16 payload, after dropping vision and MTP. Includes embeddings.
BF16 = dict(replicated=1512353048, tp=8320129792, kv_tp2=62914560)
HC_PADDING = 96 * 12 * 10240 * 2
A_LOG_PROMOTION_TP4 = 864
MTP_TP4 = 1339485696  # exact payload+HC padding, before draft workspace/caches
HOST_PLE = 51200000000  # FP8 payload; headers/scalar metadata excluded
MAIN_KV = 12 * 1 * 256 * 2 * 2
INDEXER = 12 * 128 * 2 // 4
GDN = 36 * ((10240 // 4) * 3 * 2 + (48 // 4) * 128 * 128 * 2)
PLE_STATE = 9 * 10240 * 2
RAW_INDEX_RING = 12 * 4 * (128 * 2 + 3 * 8)
STATE_ALLOWANCE = 32 * 2**20  # two live/boundary copies + rounding; conservative


def expert_bytes(experts, ep=4, padded=False):
    width = 768 if padded else 640  # TP4 local 160 padded to 192 = 20% overhead
    return 48 * experts * 3 * 2560 * width * 9 // 16 // ep + 48 * experts * 3 * 8 // ep


def payload(experts, tp=4, ep=4, padded=False):
    nonexpert = BF16["replicated"] + BF16["tp"] // tp + BF16["kv_tp2"] // min(tp, 2)
    nonexpert += HC_PADDING + A_LOG_PROMOTION_TP4 * 4 // tp
    nonexpert -= 48 * (512 - experts) * 2560 * 2  # replicated router rows
    return nonexpert + expert_bytes(experts, ep, padded)


def rows():
    values = []
    for experts in (512, 448, 384, 320, 256):
        weights = payload(experts)
        pool = max(0, VISIBLE * UTILIZATION - weights - RUNTIME_RESERVE)
        avg = lambda streams: max(0, math.floor((pool - streams * STATE_ALLOWANCE) /
                                               (MAIN_KV + INDEXER) / streams))
        capacity = lambda context: max(0, math.floor(pool / (
            context * (MAIN_KV + INDEXER) + STATE_ALLOWANCE)))
        mtp_pool = max(0, pool - MTP_TP4)
        values.append(dict(pruned_fraction=(512 - experts) / 512, experts=experts,
                           experts_per_rank=experts // 4, expert_bytes=expert_bytes(experts),
                           bf16_bytes=weights - expert_bytes(experts), gpu_payload_bytes=weights,
                           gpu_payload_gib=weights / GIB, payload_with_mtp_gib=(weights + MTP_TP4) / GIB,
                           available_cache_gib=pool / GIB, average_context_c8=avg(8), average_context_c16=avg(16),
                           resident_at_59k=capacity(59000), resident_at_102400=capacity(102400),
                           stream_capacity_at_59k=capacity(59000),
                           resident_59k_optimistic_tok_s=(bandwidth_roofline(experts, capacity(59000))["optimistic_tok_s"]
                                                        if capacity(59000) else 0),
                           mtp_payload_and_reserve_fit=weights + MTP_TP4 + RUNTIME_RESERVE <= VISIBLE * UTILIZATION,
                           mtp_cache_ceiling_gib_payload_only=mtp_pool / GIB,
                           mtp_resident_at_59k_payload_only=math.floor(mtp_pool / (
                               59000 * (MAIN_KV + INDEXER) + STATE_ALLOWANCE)),
                           tp4_no_ep_payload_gib=payload(experts, ep=4, padded=True) / GIB,
                           tp2_dp2_ep4_payload_gib=payload(experts, tp=2, ep=4) / GIB))
    return values


def bandwidth_roofline(experts, batch, depth=59000):
    """Uniform independent routing; perfect within-step weight reuse; all-rank bottleneck.

    This is an optimistic traffic model, not a measured rate or a strict upper
    bound for correlated real routers. QSA, index scan and GDN read/write included.
    PCIe/collectives, dispatch, dequant and launches are omitted.
    """
    expert = expert_bytes(experts)
    dense = payload(experts) - expert - 1271398400 // 4  # no full embedding-table read
    touched_fraction = 1 - (1 - 10 / experts)**batch
    attention_read = 12 * 2048 * 256 * 2 * 2
    index_scan = depth * INDEXER
    gdn_rw = 2 * 36 * 12 * 128 * 128 * 2
    traffic = dense + expert * touched_fraction + batch * (attention_read + index_scan + gdn_rw)
    return dict(experts=experts, resident_batch=batch, bytes_per_rank_step=traffic,
                optimistic_tok_s=batch * 300e9 / traffic)


def main():
    # Dense matrix FLOPs counted from logical payloads, excluding lookup tables.
    dense_logical = sum(BF16.values()) - 1271398400
    flops_expert = 2 * 48 * 10 * 3 * 2560 * 640
    # dense_logical is BF16 bytes, hence equals 2*number of matrix parameters.
    flops = dense_logical + flops_expert
    flops += 12 * 24 * 2048 * 256 * 4 + 3072 * 59000 + 36 * 48 * 128 * 128 * 8
    print(json.dumps(dict(
        classification="exact tensor/cache geometry; assumed runtime reserve; unmeasured fit/speed",
        visible_gib=VISIBLE / GIB, utilization=UTILIZATION, allocation_target_gib=VISIBLE * UTILIZATION / GIB,
        runtime_reserve_gib=RUNTIME_RESERVE / GIB, host_fp8_ple_total_gib=HOST_PLE / GIB,
        host_fp8_ple_per_rank_gib=HOST_PLE / 4 / GIB,
        main_kv_bytes_per_token_rank=MAIN_KV, indexer_bytes_per_token_rank=INDEXER,
        gdn_state_bytes_per_stream_rank=GDN, ple_state_bytes_per_stream_rank=PLE_STATE,
        raw_index_ring_bytes_per_stream_rank=RAW_INDEX_RING,
        state_allowance_bytes_per_stream_rank=STATE_ALLOWANCE,
        mtp_payload_increment_bytes=MTP_TP4,
        compute_flops_per_token=flops, compute_only_ceiling_tok_s=4 * 121e12 / flops,
        memory=rows(), bandwidth=[bandwidth_roofline(e, b) for e, b in
                                 [(448, 2), (448, 8), (448, 16), (384, 5), (384, 8), (384, 16),
                                  (320, 7), (320, 8), (320, 16), (256, 10), (256, 8), (256, 16)]]), indent=2))


if __name__ == "__main__":
    main()
