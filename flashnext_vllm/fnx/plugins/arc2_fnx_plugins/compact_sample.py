"""Sampling on the top-K logits candidates instead of the full vocab (ARC2_FNX_COMPACT_SAMPLE=1; with
ARC2_FNX_LOGITS_TOPK).

With the top-64 gather, each decode step's sampler still works on a [rows, 248,320] row of -inf with 128 finite
candidates: an fp32 copy (36 us at 24 rows), FlashInfer's top-k mask (170 us), softmax (124 us) and top-p sampling
(98 us). Here the V2 sampler samples the same way on the candidates themselves: sorted by token id (so the
sampling walks them in vocab order), copied to fp32, temperature if any, FlashInfer top-k / top-p from logits, then
the drawn position maps back to its token id. The finite logits and their order are the full row's, so the
distribution is the same; individual draws differ from the full-vocab sampler's (random seeds already make every
run's draws differ). Rows qualify only when the stock path would do nothing else to them: no logprobs, penalties,
logit bias, bad words, thinking budget, min_p, greedy rows, explicit seeds or trace replay, top_k <= K (else the
gather itself is not exact), and FlashInfer sampling is on. Any other batch takes the stock path.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

log = logging.getLogger("vllm.arc2_fnx_plugins")


def sample_candidates(vals: torch.Tensor, ids: torch.Tensor, temperature, expanded_idx_mapping, top_k, top_p):
    """vals [rows, C] (bf16), ids [rows, C] global token ids -> sampled token ids [rows] (int64), compact fp32 logits."""
    from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sample

    ids_sorted, order = torch.sort(ids, dim=-1)
    logits = torch.gather(vals, 1, order).float()
    if temperature is not None:
        logits.div_(temperature[expanded_idx_mapping].unsqueeze(1))
    pos = flashinfer_sample(logits, top_k, top_p)
    return torch.gather(ids_sorted, 1, pos.view(-1, 1).long()).view(-1), logits


def install() -> None:
    from vllm.v1.worker.gpu.sample import sampler as smod

    from . import logits_topk

    cls = smod.Sampler
    if getattr(cls, "_arc2_compact", False):
        return
    stock_sample = cls.sample
    seen = {"compact": 0, "stock": 0, "why": {}}

    def why_not(self, idx_np, return_logprobs) -> str | None:
        """None when the batch qualifies, else the first reason it takes the stock path."""
        st = self.sampling_states
        for flag, why in ((return_logprobs, "logprobs"), (not self.use_flashinfer, "no flashinfer"),
                          (self.return_sampling_mask, "sampling mask"), (self.trace_replay_state, "trace replay")):
            if flag:
                return why
        tb = self.thinking_budget_state
        for flag, why in ((np.any(self.logit_bias_state.use_logit_bias[idx_np]), "logit bias"),
                          (np.any(self.penalties_state.use_penalty[idx_np]), "penalties"),
                          (np.any(self.bad_words_state.num_bad_words.np[idx_np] > 0), "bad words"),
                          (tb.enabled and np.any(tb.use_thinking_budget[idx_np]), "thinking budget"),
                          (np.any(st.min_p.np[idx_np] != 0.0), "min_p"), (st.any_greedy(idx_np), "greedy"),
                          (st.any_explicit_seed(idx_np), "seed")):
            if flag:
                return why
        k = logits_topk.STASH.get("k", 0)
        return None if np.all(st.top_k.np[idx_np] <= k) else f"top_k > {k}"

    def fallback(why: str) -> None:
        seen["stock"] += 1
        n = seen["why"][why] = seen["why"].get(why, 0) + 1
        if n == 1 or seen["stock"] % 5000 == 0:  # each new reason once, then a tally now and then
            log.warning("arc2_fnx_plugins: compact sampling skipped (%s); compact %d, stock %d %s", why,
                        seen["compact"], seen["stock"], seen["why"])

    def sample(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, input_ids, expanded_local_pos,
               return_logprobs=False):
        stash = logits_topk.STASH
        why = ("no top-k stash" if not stash
               else f"other logits tensor ({tuple(logits.shape)} {logits.dtype})" if stash.get("ptr") != logits.data_ptr()
               else "row count" if stash.get("rows") != logits.shape[0] or logits.shape[0] != expanded_idx_mapping.shape[0]
               else why_not(self, idx_mapping_np, return_logprobs))
        if why is None:
            st = self.sampling_states
            top_k, top_p = st.get_top_k_top_p(expanded_idx_mapping, idx_mapping_np)
            if top_k is not None or top_p is not None:
                temp_np = st.temperature.np[idx_mapping_np]
                temperature = None if np.all(temp_np == 1.0) else st.temperature.gpu
                sampled, compact = sample_candidates(stash["vals"], stash["ids"], temperature, expanded_idx_mapping,
                                                     top_k, top_p)
                if not seen["compact"]:
                    log.warning("arc2_fnx_plugins: compact sampling on %d candidates per row (rows %d)",
                                stash["vals"].shape[1], logits.shape[0])
                seen["compact"] += 1
                return sampled, compact
            why = "no top-k / top-p"
        fallback(why)
        return stock_sample(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, input_ids,
                            expanded_local_pos, return_logprobs=return_logprobs)

    cls.sample = sample
    cls._arc2_compact = True
    log.warning("arc2_fnx_plugins: compact sampling installed (pid %d)", os.getpid())
