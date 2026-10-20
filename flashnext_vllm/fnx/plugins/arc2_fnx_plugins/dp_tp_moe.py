"""DP x TP>1 with expert parallel for Qwen4Exp on stock vLLM 0.30 (ARC2_FNX_DPTP_MOE=sp|dp), e.g. DP2 x TP2 + EP4.

Why stock vLLM refuses it:
  ParallelConfig.use_sequence_parallel_moe is True for DP > 1, TP > 1 and EP with the allgather_reducescatter
  all2all backend (the only backend that runs without NVLink or DeepEP, so the only one on L4). Qwen4Exp then raises
  NotImplementedError("Qwen4Exp HC does not support sequence-parallel MoE") in Qwen4ExpSparseMoeBlock.__init__ and
  Qwen4ExpDecoderLayer.__init__.

  In vLLM's other Qwen3-Next-family models, sequence-parallel MoE means more than a sharded MoE: attention is
  reduce-scattered instead of all-reduced, the residual add and norm run on 1/TP of the tokens, the MoE block is
  called with already_sequence_parallel=True, and the next layer all-gathers before attention. Qwen4Exp does not fit
  that scheme. Its residual is the hc_count x H hyper-connection state, and each block's combine is delayed to the
  next HC mix: the MoE output crosses the layer boundary as (state, block_output, injection). PLE adds into that state
  using per-request n-gram and short-conv context. So the model never shards the residual: attention ends in a full
  TP all-reduce, every HC mix and PLE runs on the whole, TP-replicated batch, and the guard refuses SP.

  The MoE block itself does not need any of that. Qwen4ExpSparseMoeBlock inherits Qwen3NextSparseMoeBlock.forward,
  which, called without already_sequence_parallel, is self-contained under SP: it takes this rank's 1/TP chunk of
  its (replicated) input, dispatches and combines over the EP group, and all-gathers the result over TP. The HC and
  PLE code downstream receives the same full [tokens, H] tensor as without SP.

Modes (both are lossless: the same expert sums, in a different summation order):
  sp  keep vLLM's sequence-parallel MoE and lift the Qwen4Exp guard. MoE all-gather / reduce-scatter over all 4 EP
      ranks on per-TP-rank token chunks, then a TP all-gather. vLLM replicates the shared expert under SP.
  dp  turn sequence-parallel MoE off (use_sequence_parallel_moe -> False). MoE all-gather / reduce-scatter over the DP
      group, then the stock late all-reduce over TP. This is the path DP4 x TP1 already runs, plus a 2-rank TP
      all-reduce. The shared expert stays TP-sharded.

Registered through vLLM's general-plugin hook (`register`), in every process (API server, engine cores, workers).
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("arc2_fnx_plugins")

MODES = ("sp", "dp")
_STATE = {"mode": None, "hide": 0}


def _sp_property(stock):
    """use_sequence_parallel_moe as seen by vLLM: stock value, except while a Qwen4Exp guard is being evaluated
    (sp mode) or always False (dp mode)."""

    def use_sequence_parallel_moe(self) -> bool:
        if _STATE["mode"] == "dp" or _STATE["hide"]:
            return False
        return stock.fget(self)

    return property(use_sequence_parallel_moe, doc=stock.__doc__)


def _hiding(init):
    """Run a Qwen4Exp constructor with use_sequence_parallel_moe reading False, so its guard passes."""

    def __init__(self, *args, **kwargs):
        _STATE["hide"] += 1
        try:
            init(self, *args, **kwargs)
        finally:
            _STATE["hide"] -= 1

    __init__.__wrapped__ = init
    return __init__


def _revealing(init):
    """Run the shared Qwen3-Next MoE constructor with the real value (it sets is_sequence_parallel, which the
    FusedMoE layer, the shared expert and forward() use)."""

    def __init__(self, *args, **kwargs):
        saved, _STATE["hide"] = _STATE["hide"], 0
        try:
            init(self, *args, **kwargs)
        finally:
            _STATE["hide"] = saved

    __init__.__wrapped__ = init
    return __init__


def install(mode: str) -> None:
    mode = mode.strip().lower()
    if mode not in MODES:
        raise ValueError(f"ARC2_FNX_DPTP_MOE={mode!r}: expected one of {MODES}")
    if _STATE["mode"] is not None:
        if _STATE["mode"] != mode:
            raise RuntimeError(f"dp_tp_moe already installed as {_STATE['mode']!r}, asked for {mode!r}")
        return
    from vllm.config.parallel import ParallelConfig

    stock = ParallelConfig.__dict__["use_sequence_parallel_moe"]
    ParallelConfig.use_sequence_parallel_moe = _sp_property(stock)
    if mode == "sp":
        from vllm.model_executor.models import qwen3_next
        from vllm.models.qwen4_exp.nvidia import model as model_mod

        # The guards sit in these two constructors. Everything else they build that reads the flag goes through
        # Qwen3NextSparseMoeBlock.__init__ (FusedMoE, shared expert), which sees the real value again.
        model_mod.Qwen4ExpDecoderLayer.__init__ = _hiding(model_mod.Qwen4ExpDecoderLayer.__init__)
        model_mod.Qwen4ExpSparseMoeBlock.__init__ = _hiding(model_mod.Qwen4ExpSparseMoeBlock.__init__)
        qwen3_next.Qwen3NextSparseMoeBlock.__init__ = _revealing(qwen3_next.Qwen3NextSparseMoeBlock.__init__)
    _STATE["mode"] = mode
    log.warning("arc2_fnx_plugins: DP x TP>1 + EP for Qwen4Exp, MoE mode %s (pid %d)", mode, os.getpid())


def register() -> None:
    """Entry point for a standalone `vllm.general_plugins` registration (inert unless ARC2_FNX_DPTP_MOE is set)."""
    mode = os.environ.get("ARC2_FNX_DPTP_MOE")
    if mode:
        install(mode)
