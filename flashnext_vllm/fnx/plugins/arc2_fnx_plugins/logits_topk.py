"""Top-K logits gather for the vocab-parallel lm_head (ARC2_FNX_LOGITS_TOPK=K).

Under TP2 vLLM all-gathers every sampled row's full logits each decode step so that both ranks can sample: 17 rows x
248,320 vocab per engine, half of it over PCIe into each GPU. Flash-Next samples with top_k 20 (its
generation_config; the runner refuses the arm otherwise), so only a row's 20 best logits can ever be drawn. Each
rank sends its local top-K (values + global ids) instead, and both scatter them into a -inf row of full width. Every
token of the global top-20 is in its own rank's local top-K when K >= 20, so after the sampler's top-k the kept
logits are the same values at the same ids as with the full gather.

Exact only while no request reads logits outside the top K: no top_k above K or -1, no penalties, logprobs or logit
processors (Jack's client sends none). The 27B's ARC2_LOGITS_TOPK (arc2-vllm plugins) is the same idea for TP4.
ARC2_FNX_LOGITS_TOPK_CHECK=N: the first N gathers also run the full gather and log whether the top-20 values match.
"""
from __future__ import annotations

import logging
import os

# a child of vLLM's logger: its handler reaches the server log from every worker (a bare "arc2_fnx_plugins"
# logger had none there, so lev-f's live checks printed nothing)
log = logging.getLogger("vllm.arc2_fnx_plugins")
SAMPLED_TOP_K = 20
STASH: dict = {}  # the last gather's candidates: ptr / rows of the full-width output, vals [rows, K*tp], ids (global)


def install(k: int) -> None:
    import torch
    from vllm.distributed.communication_op import tensor_model_parallel_all_gather
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    if k < SAMPLED_TOP_K:
        raise ValueError(f"ARC2_FNX_LOGITS_TOPK={k}: needs at least the sampled top_k ({SAMPLED_TOP_K})")
    if getattr(LogitsProcessor, "_arc2_fnx_topk", False):
        return
    full_gather = LogitsProcessor._gather_logits
    state = {"left": int(os.environ.get("ARC2_FNX_LOGITS_TOPK_CHECK", "0")), "bad": 0, "done": 0}

    def _gather_logits(self, logits):
        tp = get_tensor_model_parallel_world_size()
        if not self.use_all_gather or tp == 1 or logits.dim() != 2 or logits.shape[-1] <= k:
            return full_gather(self, logits)
        rank, width = get_tensor_model_parallel_rank(), logits.shape[-1]
        real = min(width, max(0, self.org_vocab_size - rank * width))
        if real < width:  # the last shard's vocab padding never enters the local top-K
            logits[:, real:] = float("-inf")
        vals, idx = torch.topk(logits, k, dim=-1, sorted=False)
        vals = tensor_model_parallel_all_gather(vals.contiguous(), dim=-1)
        idx = tensor_model_parallel_all_gather((idx + rank * width).contiguous(), dim=-1)
        out = logits.new_full((logits.shape[0], width * tp), float("-inf")).scatter_(-1, idx, vals)
        STASH.update(ptr=out.data_ptr(), rows=out.shape[0], vals=vals, ids=idx, k=k)  # read by compact_sample.py
        if state["left"] > 0 and not torch.cuda.is_current_stream_capturing():
            state["left"] -= 1
            state["done"] += 1
            ref = full_gather(self, logits)[:, : self.org_vocab_size].float()
            got = out[:, : self.org_vocab_size].float()
            same = bool(torch.equal(torch.topk(ref, SAMPLED_TOP_K, dim=-1).values,
                                    torch.topk(got, SAMPLED_TOP_K, dim=-1).values))
            state["bad"] += not same
            if rank == 0 and (not same or state["left"] == 0 or state["done"] == 1):
                log.warning("arc2_fnx_plugins: logits top-%d check %d: rows=%d same_top%d_values=%s (mismatches %d)",
                            k, state["done"], logits.shape[0], SAMPLED_TOP_K, same, state["bad"])
        return out

    LogitsProcessor._gather_logits = _gather_logits
    LogitsProcessor._arc2_fnx_topk = True
    log.warning("arc2_fnx_plugins: logits top-%d gather instead of the full vocab (pid %d)", k, os.getpid())
