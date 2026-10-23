"""Backend for unquantized MoE layers when the server runs --moe-backend marlin (ARC2_FNX_UNQUANT_MOE=<backend>).

The W4A16 hybrid checkpoint quantizes the 47 decoder MoE layers but keeps the MTP drafter's experts in BF16. With
--moe-backend marlin (needed for the W4A16 experts), vLLM 0.30 refuses the BF16 MoE ("moe_backend='marlin' is not
supported for unquantized MoE"), so MTP speculative decoding cannot start. This maps 'marlin' to the given backend
(e.g. triton) for unquantized MoE only; quantized MoE layers keep Marlin. Numerics of the target model are
unchanged (the drafter only proposes; the target verifies every token).
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("arc2_fnx_plugins")


def install(backend: str) -> None:
    from vllm.model_executor.layers.fused_moe.oracle import unquantized as uq

    orig = uq.map_unquantized_backend

    def map_unquantized_backend(runner_backend):
        if str(getattr(runner_backend, "value", runner_backend)) == "marlin":
            runner_backend = backend
        return orig(runner_backend)

    uq.map_unquantized_backend = map_unquantized_backend
    log.warning("arc2_fnx_plugins: unquantized MoE under --moe-backend marlin runs on %s (pid %d)", backend, os.getpid())
