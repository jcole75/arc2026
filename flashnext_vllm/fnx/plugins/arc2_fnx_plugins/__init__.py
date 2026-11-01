"""Team Turducken ARC-2 Flash-Next plugins for stock vLLM 0.30 (fresh code; each one off unless its env var is set).

vLLM loads `register` in every process (engine and workers) through the `vllm.general_plugins` entry point.
  ARC2_FNX_QSA_FP8KV=1             FP8 (e4m3) main K/V cache for QSA attention; use with --kv-cache-dtype fp8_e4m3
  ARC2_FNX_PER_LAYER_EXPERTS=1     per-layer routed-expert counts (text_config.num_experts_per_layer)
  ARC2_FNX_ROUTING_CAPTURE=<dir>   per-layer top-k routing mass / counts snapshots (run with --enforce-eager)
  ARC2_FNX_MOE_CAPTURE=<dir>       MoE block input/output rows per layer, for router + shared-expert repair (--enforce-eager)
  ARC2_FNX_QUANT_HC=1             hyper-connection up projections through the model's quant config (INT8/INT4)
  ARC2_FNX_QUANT_LM_HEAD=1         lm_head through the model's quant config (requant it with --module-bits lm_head=8)
  ARC2_FNX_PLE_BF16=1              serve the n-gram PLE unquantized (BF16 shards swapped in by arc2vllm/ple_bf16_swap.py)
  ARC2_FNX_SKIP_EXPERTS=<keep>    batch-aware expert refill: own top-<keep>, other slots from experts the batch loads
  ARC2_FNX_LOAD_DIAG=1             log resolved quant methods of dense layers; name the layer on a load mismatch
  ARC2_FNX_EMBED_HOST=1            input embedding (embed_tokens) in pinned host memory, read via UVA; frees it for KV
  ARC2_FNX_PREEMPT_LOG=<file>      one JSON line per V1 scheduler preemption (tokens recomputed, KV usage)
  ARC2_FNX_FORCE_CAR=1             vLLM custom all-reduce on 4 PCIe GPUs (reports them fully connected; P2P test still runs)
  ARC2_FNX_MOE_BM_MIN=<n>          minimum Marlin MoE row block (16/32/48/64) instead of 8 at decode
  ARC2_FNX_UNQUANT_MOE=<backend>   backend for unquantized MoE (the BF16 MTP drafter) under --moe-backend marlin
  ARC2_FNX_DPTP_MOE=dp|sp          DP x TP>1 + expert parallel for Qwen4Exp (dp: sequence-parallel MoE off)
  ARC2_FNX_OWNER_CHECK=<file>      after every schedule(), each live KV block ID has one owner (request, group)
  ARC2_FNX_LAYER_DUMP=<dir>        per-step row fingerprints at every layer site (GDN / indexer / QSA / MoE / state)
  ARC2_FNX_W8A16=triton|humming    kernel for the INT8 (uint8b128) dense layers instead of Marlin; ARC2_FNX_W8A16_CONFIG
                                   = tile table from k8bench (triton)
  ARC2_FNX_SKIP_FUSED=1            the expert refill in two Triton kernels (with ARC2_FNX_SKIP_EXPERTS)
  ARC2_FNX_LOGITS_TOPK=<k>         each TP rank all-gathers its top-k logits, not the full vocab (exact at top_k 20)
  ARC2_FNX_PAUSE_IN_PLACE=1        a running request that cannot get KV blocks pauses in place instead of preempting;
                                   no admission while any is paused (ARC2_FNX_PAUSE_LOG, _ADMIT_MARGIN, _STALL_STEPS)
  ARC2_FNX_KV_CENSUS=<file>        each engine core's KV cache groups (spec, block, page bytes, dtype) as JSON lines
  ARC2_FNX_P2P=ag,rs,ar            push-based P2P all-gather / reduce-scatter over the DP pair and TP all-reduce
                                   (Triton, PCIe posted writes; ARC2_FNX_P2P_CTAS, _MAX_ROWS, _CHECK)
  ARC2_FNX_QSA_DECODE=b,t,s,w      QSA indexer decode scorer launch (tile width, tiles per program, stages, warps)
  ARC2_FNX_ROUTE_FUSED=1           MoE router in two Triton kernels (split-K gate GEMM; top-k + refill in one launch;
                                   with ARC2_FNX_SKIP_EXPERTS; ARC2_FNX_ROUTE_GEMM=0 keeps cuBLAS for the gate)
  ARC2_FNX_HC_FUSED=1              HC down + inject projection (INT8, Triton) and hc_silu in one kernel (_HC_SPLIT)
  ARC2_FNX_EXPERT_PLACEMENT=<json> per-layer EP expert placement from a table (make_placement.py), not linear
  ARC2_FNX_KV_BLOCK=<tokens>       attention block size for the packed hybrid KV pool; Mamba state pages unpadded
                                   (fewer bytes of state blocks per lane; multiple of 32)
  ARC2_FNX_INDEXER_SHARD=1         QSA indexer compressed keys sharded by token over the TP pair: half the cache and
                                   half the scoring per GPU, top-k candidates exchanged (same selection; block 1408)
  ARC2_FNX_QSA_SPARSE=<table>      INT4 QSA sparse decode launch per graph size ("rows:block_n,warps,splits,stages;..."
                                   from qsa_sparse_bench.py) instead of vLLM's GB300 table
  ARC2_FNX_HC_UPMIX=bn,w,s        HC silu + INT8 up projection + gate mix in one Triton kernel (hc_upmix_bench.py)
  ARC2_FNX_COMPACT_SAMPLE=1        sample on the top-K gather's candidates, not a full-vocab row (with _LOGITS_TOPK)
  ARC2_FNX_FAULT_PROBE=1           diagnosis: sync after every eager module call and collective to name a CUDA fault
  ARC2_FNX_HADA_PAD=<rows>         pad the INT4 KV write's hadacore rows to a multiple (bitwise; no row-tile overrun)
  ARC2_FNX_GDN_FQ=int8row|int8head|fp8row   probe: GDN state rounded to 8 bits after each step (accuracy only)
  ARC2_FNX_GDN_STATE=int8row       GDN recurrent state stored as int8 rows + fp32 scale (Triton decode/MTP kernels; lossy)
  ARC2_FNX_COMPACT_REJECT=1        MTP verification on the top-K candidates (with ARC2_FNX_LOGITS_TOPK; same distribution)
  ARC2_FNX_GDN_REPLAY=<B>          MTP: GDN state written once per B buffered tokens (checkpoint + replay; not bitwise)
  ARC2_FNX_ROLL=<keep>,<head>      at the context window a request keeps prompt + first <head> + latest reasoning (~<keep>
                                   tokens) and goes on, reusing its KV and GDN state (kv_roll.py; _ROLL_LOG, _ROLL_MAXPOS)
  ARC2_FNX_QSA_PROBE=<dir>[,p,b]  probe: QSA selected groups for b consecutive calls every p, per layer (eager only)
  ARC2_FNX_STATE_RELOAD=1          with ARC2_FNX_HOST_TIER: a finished turn's KV + state saved to host slots and restored
                                   for the request that continues it (vllm_xargs arc2_save / arc2_load; state_reload.py;
                                   on v2's state layouts too, where the tier then takes no preemption swaps)
  ARC2_FNX_NO_STOP_DRAFT=<ids>     e.g. 248046,248044: the greedy MTP drafter never proposes these (exact; a stop token
                                   then comes last in its step, so state reload can save the turn)
  ARC2_FNX_STATE_SLOTS=<lanes>     PLE + indexer-ring states in private [slots, ...] tensors, not pool blocks: 3 more
                                   blocks of context per lane (state_slots.py; <lanes> ~ 3 x max-num-seqs)
"""
import logging
import os

log = logging.getLogger("arc2_fnx_plugins")


def register() -> None:
    if os.environ.get("ARC2_FNX_QSA_FP8KV") == "1":
        from .qsa_fp8kv import install

        install()
        log.warning("arc2_fnx_plugins: QSA FP8 main KV enabled (pid %d)", os.getpid())
    if os.environ.get("ARC2_FNX_PER_LAYER_EXPERTS") == "1":
        from .per_layer_experts import install as install_per_layer

        install_per_layer()
        log.warning("arc2_fnx_plugins: per-layer expert counts enabled (pid %d)", os.getpid())
    if os.environ.get("ARC2_FNX_QUANT_HC") == "1":
        from .hc_quant import install as install_hc

        install_hc()
        log.warning("arc2_fnx_plugins: quantized hyper-connection up projections (pid %d)", os.getpid())
    if os.environ.get("ARC2_FNX_QUANT_LM_HEAD") == "1":
        from .lm_head_quant import install as install_lm_head

        install_lm_head()
    if os.environ.get("ARC2_FNX_SKIP_EXPERTS"):
        from .skip_experts import install as install_skip

        install_skip()
    if os.environ.get("ARC2_FNX_PLE_BF16") == "1":  # BF16 n-gram PLE on the auto-round hybrid (ple_bf16_swap.py)
        from .ple_bf16 import install as install_ple_bf16
        install_ple_bf16()
    if os.environ.get("ARC2_FNX_LOAD_DIAG") == "1":
        try:  # diagnostics only: never the reason a server fails to start
            from .load_diag import install as install_diag

            install_diag()
        except Exception as exc:  # noqa: BLE001
            log.warning("arc2_fnx_plugins: load diagnostics unavailable: %r", exc)
    if os.environ.get("ARC2_FNX_ROUTING_CAPTURE"):
        from .routing_capture import install as install_capture

        install_capture(os.environ["ARC2_FNX_ROUTING_CAPTURE"])
        log.warning("arc2_fnx_plugins: routing capture to %s (pid %d)", os.environ["ARC2_FNX_ROUTING_CAPTURE"], os.getpid())
    if os.environ.get("ARC2_FNX_MOE_CAPTURE"):
        from .moe_capture import install as install_moe_capture

        install_moe_capture(os.environ["ARC2_FNX_MOE_CAPTURE"])
        log.warning("arc2_fnx_plugins: MoE block capture to %s (pid %d)", os.environ["ARC2_FNX_MOE_CAPTURE"], os.getpid())
    if os.environ.get("ARC2_FNX_EMBED_HOST") == "1":
        from .embed_host import install as install_embed_host

        install_embed_host()
    if os.environ.get("ARC2_FNX_PREEMPT_LOG"):
        from .preempt_log import install as install_preempt_log

        install_preempt_log(os.environ["ARC2_FNX_PREEMPT_LOG"])
    if os.environ.get("ARC2_FNX_FORCE_CAR") == "1":
        from .force_car import install as install_car

        install_car()
    if os.environ.get("ARC2_FNX_MOE_BM_MIN"):
        from .moe_block import install as install_moe_block

        install_moe_block()
    if os.environ.get("ARC2_FNX_UNQUANT_MOE"):
        from .unquant_moe import install as install_unquant_moe

        install_unquant_moe(os.environ["ARC2_FNX_UNQUANT_MOE"])
    if os.environ.get("ARC2_FNX_DPTP_MOE"):
        from .dp_tp_moe import install as install_dptp

        install_dptp(os.environ["ARC2_FNX_DPTP_MOE"])
    if os.environ.get("ARC2_FNX_OWNER_CHECK"):
        from .owner_check import install as install_owner_check

        install_owner_check(os.environ["ARC2_FNX_OWNER_CHECK"])
    if os.environ.get("ARC2_FNX_LAYER_DUMP"):
        from .layer_dump import install as install_layer_dump

        install_layer_dump(os.environ["ARC2_FNX_LAYER_DUMP"])
    if os.environ.get("ARC2_FNX_W8A16"):
        from .w8a16 import install as install_w8a16

        install_w8a16(os.environ["ARC2_FNX_W8A16"])
    if os.environ.get("ARC2_FNX_LOGITS_TOPK"):
        from .logits_topk import install as install_logits_topk

        install_logits_topk(int(os.environ["ARC2_FNX_LOGITS_TOPK"]))
    if os.environ.get("ARC2_FNX_PAUSE_IN_PLACE") == "1":
        from .pause_in_place import install as install_pause

        install_pause()
    if os.environ.get("ARC2_FNX_KV_CENSUS"):
        from .kv_census import install as install_kv_census

        install_kv_census(os.environ["ARC2_FNX_KV_CENSUS"])
    if os.environ.get("ARC2_FNX_P2P"):
        from .p2p_comm import install as install_p2p

        install_p2p(os.environ["ARC2_FNX_P2P"])
    if os.environ.get("ARC2_FNX_QSA_DECODE"):
        from .qsa_decode_tune import install as install_qsa_decode

        install_qsa_decode(os.environ["ARC2_FNX_QSA_DECODE"])
    if os.environ.get("ARC2_FNX_ROUTE_FUSED") == "1":
        from .route_fused import install as install_route

        install_route()
    if os.environ.get("ARC2_FNX_HC_FUSED") == "1":
        from .hc_down_fused import install as install_hc_fused

        install_hc_fused()
    if os.environ.get("ARC2_FNX_EXPERT_PLACEMENT"):
        from .expert_placement import install as install_placement

        install_placement(os.environ["ARC2_FNX_EXPERT_PLACEMENT"])
    if os.environ.get("ARC2_FNX_KV_BLOCK"):
        from .kv_block import install as install_kv_block

        install_kv_block(int(os.environ["ARC2_FNX_KV_BLOCK"]))
    if os.environ.get("ARC2_FNX_INDEXER_SHARD") == "1":
        from .indexer_shard import install as install_indexer_shard

        install_indexer_shard()
    if os.environ.get("ARC2_FNX_QSA_SPARSE"):
        from .qsa_sparse_tune import install as install_qsa_sparse

        install_qsa_sparse(os.environ["ARC2_FNX_QSA_SPARSE"])
    if os.environ.get("ARC2_FNX_COMPACT_SAMPLE") == "1":  # with ARC2_FNX_LOGITS_TOPK
        from .compact_sample import install as install_compact_sample

        install_compact_sample()
    if os.environ.get("ARC2_FNX_HC_UPMIX"):  # not with ARC2_FNX_HC_FUSED: both replace GatedResidual's mixes
        from .hc_upmix import install as install_hc_upmix

        install_hc_upmix(os.environ["ARC2_FNX_HC_UPMIX"])
    if os.environ.get("ARC2_FNX_CORRECTOR"):  # last: it wraps the MoE block forward after every other plugin
        from .moe_corrector import install as install_corrector

        install_corrector(os.environ["ARC2_FNX_CORRECTOR"])
    if os.environ.get("ARC2_FNX_FAULT_PROBE") == "1":  # after p2p: it wraps the collectives P2P installed
        from .fault_probe import install as install_fault_probe

        install_fault_probe()
    if os.environ.get("ARC2_FNX_HADA_PAD"):  # INT4 KV write: pad hadacore rows (first-prefill illegal address)
        from .hada_pad import install as install_hada_pad

        install_hada_pad(int(os.environ["ARC2_FNX_HADA_PAD"]))
    if os.environ.get("ARC2_FNX_GDN_FQ"):  # accuracy probe: GDN state rounded to 8 bits after every step
        from .gdn_fakequant import install as install_gdn_fq

        install_gdn_fq(os.environ["ARC2_FNX_GDN_FQ"])
    if os.environ.get("ARC2_FNX_GDN_STATE"):  # 8-bit GDN state: half the state traffic and pool bytes
        from .gdn_int8 import install as install_gdn_int8

        install_gdn_int8(os.environ["ARC2_FNX_GDN_STATE"])
    if os.environ.get("ARC2_FNX_COMPACT_REJECT"):  # MTP verify: rejection sampling on the gathered candidates
        from .compact_reject import install as install_compact_reject

        install_compact_reject()
    if os.environ.get("ARC2_FNX_GDN_REPLAY"):  # MTP verify: GDN checkpoint + replay buffer, no per-token state store
        from .gdn_replay import install as install_gdn_replay

        install_gdn_replay(int(os.environ["ARC2_FNX_GDN_REPLAY"]))
    if os.environ.get("ARC2_FNX_GDN_SPEC_PRIVATE"):  # after GDN_REPLAY: its column-1 buffer in private slots, not pool
        from .gdn_spec_private import install as install_gdn_spec_private

        install_gdn_spec_private()
    if os.environ.get("ARC2_FNX_QSA_PROBE"):  # diagnosis: QSA indexer selections over consecutive steps (eager)
        from .qsa_select_probe import install as install_qsa_probe

        install_qsa_probe(os.environ["ARC2_FNX_QSA_PROBE"])
    if os.environ.get("ARC2_FNX_STATE_SLOTS"):  # PLE + indexer-ring states in private slots, not pool blocks
        from .state_slots import install as install_state_slots

        install_state_slots()
    if os.environ.get("ARC2_FNX_ROLL"):  # roll at the context window: scheduler, worker and frontend patches
        from .kv_roll import install as install_roll

        install_roll()
    if os.environ.get("ARC2_FNX_HOST_TIER"):  # last: preempted requests swap KV + state to pinned host RAM (host_tier.py;
        from .host_tier import install as install_host_tier  # _ENGINES, _LOG, _CHECK, _TEXT; not with _ROLL; with v2's
        # _STATE_SLOTS / _GDN_SPEC_PRIVATE / _GDN_REPLAY it serves state reload saves only)

        install_host_tier()
    if os.environ.get("ARC2_FNX_STATE_RELOAD"):  # after the host tier: a finished turn's KV + state for its continuation
        from .state_reload import install as install_state_reload  # (state_reload.py; _FRAC, _TTL; client --state-reload)

        install_state_reload()
    if os.environ.get("ARC2_FNX_NO_STOP_DRAFT"):  # the greedy MTP drafter never proposes these ids (exact; lets a
        from .state_reload import install_no_stop_draft  # stopped turn's state be saved: its stop token comes last)

        log.warning("arc2_fnx_plugins: no stop-token drafts %s: %s", os.environ["ARC2_FNX_NO_STOP_DRAFT"],
                    install_no_stop_draft([int(x) for x in os.environ["ARC2_FNX_NO_STOP_DRAFT"].split(",") if x.strip()]))
