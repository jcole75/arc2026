"""Per-layer expert placement for expert parallelism from a table (ARC2_FNX_EXPERT_PLACEMENT=<json>).

vLLM 0.30 places experts linearly (rank r: experts [r*n/ep, (r+1)*n/ep)) or round-robin, the same for every layer.
On keep340_tau the low ids carry more traffic, so EP ranks 0/1 run longer MoE kernels than rank 3 and every
reduce-scatter / TP all-reduce after the experts waits for them. make_placement.py balances each layer from a
routing capture; this plugin builds each MoE layer's expert map from that table. Weight loading follows the expert
map, so each rank loads exactly the experts the table gives it. Same experts, same routing, same math per
expert; only which GPU computes which expert changes, so the cross-GPU sum of partials meets in another grouping
(rounding-level).

The layer comes from the FusedMoE factory's `prefix` (model.layers.<i>....); a layer whose expert count or EP size
does not match the table keeps vLLM's placement (logged).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys

import torch

log = logging.getLogger("vllm.arc2_fnx_plugins")


def install(path: str) -> None:
    from vllm.model_executor.layers.fused_moe import expert_map_manager as emm

    mgr = emm.ExpertMapManager
    if getattr(mgr, "_arc2_placement", None):
        return
    table = json.load(open(path))
    layers = {int(k): v for k, v in table["layers"].items()}
    state = {"applied": 0, "skipped": 0, "order": 0}
    init, calc = mgr.__init__, mgr._calculate_expert_maps

    def __init__(self, *args, **kwargs):
        prefix = sys._getframe(1).f_locals.get("prefix") or ""
        m = re.search(r"layers\.(\d+)\.", prefix)
        self._arc2_layer = int(m.group(1)) if m else None
        state["order"] += 1
        init(self, *args, **kwargs)

    def _calculate_expert_maps(self):
        calc(self)
        layer = getattr(self, "_arc2_layer", None)
        if not self.use_ep or self._expert_map is None or layer not in layers or self.num_fused_shared_experts:
            return
        ranks = layers[layer]
        n = sum(len(r) for r in ranks)
        if len(ranks) != self.ep_size or n != self.global_num_experts or self._expert_mask is not None:
            state["skipped"] += 1
            log.warning("arc2_fnx_plugins: expert placement: layer %d keeps vLLM's map (table %d ranks / %d experts, "
                        "model %d / %d)", layer, len(ranks), n, self.ep_size, self.global_num_experts)
            return
        mine = ranks[self.ep_rank]
        dev = self._expert_map.device
        expert_map = torch.full((self.global_num_experts,), -1, dtype=torch.int32, device=dev)
        expert_map[torch.tensor(mine, dtype=torch.long, device=dev)] = torch.arange(len(mine), dtype=torch.int32,
                                                                                   device=dev)
        self._expert_map = expert_map
        self._local_num_experts = len(mine)
        state["applied"] += 1
        if state["applied"] == 1 or state["applied"] % 12 == 0:
            log.warning("arc2_fnx_plugins: expert placement from %s: %d layers so far (layer %d, EP rank %d holds "
                        "%d experts) (pid %d)", os.path.basename(path), state["applied"], layer, self.ep_rank,
                        len(mine), os.getpid())

    mgr.__init__ = __init__
    mgr._calculate_expert_maps = _calculate_expert_maps
    mgr._arc2_placement = path
