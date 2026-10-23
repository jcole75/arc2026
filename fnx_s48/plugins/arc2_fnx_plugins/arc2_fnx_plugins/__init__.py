"""Team Turducken ARC-2 Flash-Next plugins for stock vLLM 0.30 (fresh code; each one off unless its env var is set).

vLLM loads `register` in every process (engine and workers) through the `vllm.general_plugins` entry point.
  ARC2_FNX_QSA_FP8KV=1             FP8 (e4m3) main K/V cache for QSA attention; use with --kv-cache-dtype fp8_e4m3
  ARC2_FNX_PER_LAYER_EXPERTS=1     per-layer routed-expert counts (text_config.num_experts_per_layer)
  ARC2_FNX_ROUTING_CAPTURE=<dir>   per-layer top-k routing mass / counts snapshots (run with --enforce-eager)
  ARC2_FNX_MOE_CAPTURE=<dir>       MoE block input/output rows per layer, for router + shared-expert repair (--enforce-eager)
  ARC2_FNX_QUANT_HC=1             hyper-connection up projections through the model's quant config (INT8/INT4)
  ARC2_FNX_QUANT_LM_HEAD=1         lm_head through the model's quant config (requant it with --module-bits lm_head=8)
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
