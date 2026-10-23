"""Minimum Marlin MoE row block (ARC2_FNX_MOE_BM_MIN=<16|32|48|64>).

vLLM 0.30's fused_marlin_moe picks block_size_m from [8, 16, 32, 48, 64] by the expected tokens per expert, so
decode at tens of lanes lands on 8-row blocks. A larger minimum trades padded rows for fewer, fuller blocks. This
rebuilds fused_marlin_moe from its own source with the candidate list starting at the minimum (exact same code
otherwise), and refuses to install if the source no longer has that line. Lossless: the row block only changes
how tokens are tiled.
"""
from __future__ import annotations

import inspect
import logging
import os
import textwrap

log = logging.getLogger("arc2_fnx_plugins")
ANCHOR = "for block_size_m in [8, 16, 32, 48, 64]:"


def install() -> None:
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm

    bm_min = int(os.environ["ARC2_FNX_MOE_BM_MIN"])
    src = textwrap.dedent(inspect.getsource(mm.fused_marlin_moe))
    if src.count(ANCHOR) != 1:
        log.warning("arc2_fnx_plugins: MoE block minimum NOT installed (fused_marlin_moe changed)")
        return
    sizes = [b for b in (8, 16, 32, 48, 64) if b >= bm_min] or [64]
    src = src.replace(ANCHOR, f"for block_size_m in {sizes}:")
    ns: dict = {}
    exec(compile(src, inspect.getsourcefile(mm.fused_marlin_moe), "exec"), mm.__dict__, ns)  # noqa: S102
    new = ns["fused_marlin_moe"]
    new.__wrapped_original__ = mm.fused_marlin_moe
    mm.fused_marlin_moe = new
    # modules that imported the function by name keep their own reference
    import sys

    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, "fused_marlin_moe", None) is new.__wrapped_original__:
            mod.fused_marlin_moe = new
    log.warning("arc2_fnx_plugins: Marlin MoE row blocks %s (pid %d)", sizes, os.getpid())
