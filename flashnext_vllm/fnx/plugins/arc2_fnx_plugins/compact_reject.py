"""MTP verification on the top-K logits candidates instead of the full vocab (ARC2_FNX_COMPACT_REJECT=1; with
ARC2_FNX_LOGITS_TOPK).

With the top-64 gather, each verify step's logits are [rows, 248,320] of -inf with 128 finite candidates (each TP
rank's top 64). vLLM's V2 rejection sampler still walks the whole vocab several times: an fp32 copy, temperature,
the top-k/top-p kernel (1.3 ms at 56 rows in the mtp56 profile), per-8192-block stats, and a resample pass over
1024-column blocks. Here the same code (Sampler.apply_sampling_params, then vLLM's rejection_sample kernels) runs on
the [rows, 128] candidate logits, and the sampled columns map back to token ids. Top-k / top-p there use vLLM's
sort-based reference (apply_top_k_top_p_pytorch): its Triton kernel costs ~1.3 ms per call whatever the width.

The draft token for logits row l is the input token at row l + 1, as in vLLM's kernels. It is remapped to its column
among row l's candidates, or to -1 (vLLM's "placeholder, reject") when it is not a candidate. Its target probability
is then 0 after top-k, so the stock path would reject it too, and the resample distribution is unchanged.

Exactness: a token outside the candidates has zero probability once the sampled top_k <= K, so target probabilities,
accept tests and resample distributions are the stock ones. Greedy rows give identical tokens. Sampled rows use the
same seeded RNG (seed, position) but over candidate columns instead of vocab ids, so a given seed draws differently
from stock with the same distribution; runs stay reproducible per seed.

Thinking budgets (the entry's in-place thinkers): vLLM's budget kernel runs once on the full-width row, as stock
does, and writes 1e9 where it forces the reasoning end. The end-of-reasoning ids are then extra candidate columns at
-inf (their value on the full row outside the candidates), and a forced token gets 1e9 in its column (extend_forced),
so forced and unforced rows match the stock distribution. apply_sampling_params runs with the budget switched off,
since it would otherwise write at vocab ids into the candidate tensor.

Batches qualify only when the stock path would do nothing else token-specific: greedy drafts (no draft logits), no
logprobs, standard verification (no block / synthetic / adaptive), no watermark, and per row no penalties, logit
bias or bad words, with every row's top_k <= K. Any other batch takes the stock path, with the first occurrence of
each fallback reason logged.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

log = logging.getLogger("vllm.arc2_fnx_plugins")


def remap_drafts(draft_sampled: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """draft_sampled [n] token ids, ids [n, C] each row's candidates -> [n] where entry l + 1 is the column of
    draft_sampled[l + 1] among row l's candidates, or -1; entry 0 (no row before it) is -1."""
    out = torch.full_like(draft_sampled, -1)
    if draft_sampled.numel() > 1:
        match = ids[:-1] == draft_sampled[1:, None].to(ids.dtype)
        col = match.to(torch.int8).argmax(dim=1)
        out[1:] = torch.where(match.any(dim=1), col, -1).to(out.dtype)
    return out


def extend_forced(vals: torch.Tensor, ids: torch.Tensor, full: torch.Tensor, end_ids: torch.Tensor):
    """Thinking budget on the candidates. `full` is the full-width row after vLLM's budget kernel ran on it: it holds
    1e9 at [row, token] where it forces the reasoning end. The end ids become extra columns at -inf (what the full row
    holds outside the candidates); a forced token gets 1e9 in its candidate column, or in its extra column when it is
    not a candidate. -> (fp32 logits [rows, C + E], ids [rows, C + E])."""
    end = end_ids.to(ids.dtype)
    forced = full[:, end.long()].float() >= 1e8  # [rows, E]
    hit = ids[:, :, None] == end[None, None, :]  # [rows, C, E]
    out = vals.float().masked_fill((hit & forced[:, None, :]).any(-1), 1e9)
    extra = torch.full(forced.shape, float("-inf"), device=vals.device).masked_fill(forced & ~hit.any(1), 1e9)
    return torch.cat([out, extra], dim=1), torch.cat([ids, end[None, :].expand(ids.shape[0], -1)], dim=1)


def map_back(sampled_cols: torch.Tensor, ids: torch.Tensor, cu_num_logits: torch.Tensor) -> torch.Tensor:
    """sampled_cols [reqs, steps + 1] candidate columns (position j of request r from logits row cu[r] + j) -> token
    ids. Entries past a request's sampled count are don't-care, as in the stock output; indices are clamped."""
    steps = sampled_cols.shape[1]
    rows = (cu_num_logits[:-1, None].to(torch.int64) + torch.arange(steps, device=sampled_cols.device)[None, :])
    rows = rows.clamp_(0, ids.shape[0] - 1)
    cols = sampled_cols.clamp(0, ids.shape[1] - 1)
    return ids[rows, cols].to(torch.int64)


def install() -> None:
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rmod
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    from . import logits_topk

    cls = rmod.RejectionSampler
    if getattr(cls, "_arc2_compact", False):
        return
    stock_call = cls.__call__
    seen = {"compact": 0, "stock": 0, "why": {}}

    def why_not(self, logits, input_batch, draft_logits) -> str | None:
        stash = logits_topk.STASH
        if not stash:
            return "no top-k stash"
        if stash.get("ptr") != logits.data_ptr() or stash.get("rows") != logits.shape[0]:
            return f"other logits tensor ({tuple(logits.shape)})"
        if draft_logits is not None:
            return "draft logits"
        if self.watermark_key is not None:
            return "watermark"
        if self.use_block_verification or self.synthetic_conditional_rates is not None:
            return "verification method"
        if self.enable_adaptive_verification:
            return "adaptive verification"
        sp = self.sampler
        idx_np = input_batch.idx_mapping_np
        st = sp.sampling_states
        if st.max_num_logprobs(idx_np) != rmod.NO_LOGPROBS:
            return "logprobs"
        for flag, why in ((np.any(sp.logit_bias_state.use_logit_bias[idx_np]), "logit bias"),
                          (np.any(sp.penalties_state.use_penalty[idx_np]), "penalties"),
                          (np.any(sp.bad_words_state.num_bad_words.np[idx_np] > 0), "bad words")):
            if flag:
                return why
        k = stash.get("k", 0)
        return None if np.all(st.top_k.np[idx_np] <= k) else f"top_k > {k}"

    def call(self, logits, input_batch, draft_logits=None):
        why = why_not(self, logits, input_batch, draft_logits)
        if why is not None:
            seen["stock"] += 1
            n = seen["why"][why] = seen["why"].get(why, 0) + 1
            if n == 1 or seen["stock"] % 5000 == 0:
                log.warning("arc2_fnx_plugins: compact rejection skipped (%s); compact %d, stock %d %s", why,
                            seen["compact"], seen["stock"], seen["why"])
            return stock_call(self, logits, input_batch, draft_logits)

        stash = logits_topk.STASH
        num_nans = rmod.get_num_nans(logits) if self.sampler.compute_nans else None
        vals, ids = stash["vals"], stash["ids"]
        li = input_batch.logits_indices
        draft_sampled = input_batch.input_ids[li]
        pos = input_batch.positions[li]
        tb = self.sampler.thinking_budget_state
        budget = tb.enabled and bool(np.any(tb.use_thinking_budget[input_batch.idx_mapping_np]))
        if budget:  # vLLM's budget kernel on the full row (fresh each step, unused past here), mirrored on the candidates
            tb.apply(logits, input_batch.expanded_idx_mapping, input_batch.idx_mapping, input_batch.idx_mapping_np,
                     draft_sampled, input_batch.expanded_local_pos)
            vals, ids = extend_forced(vals, ids, logits, tb.reasoning_end_token_ids)
            tb.enabled = False  # already applied: keep apply_sampling_params from writing vocab-id columns here
        try:
            processed = self.sampler.apply_sampling_params(
                vals.contiguous(), input_batch.expanded_idx_mapping, input_batch.idx_mapping,
                input_batch.idx_mapping_np, pos, draft_sampled, input_batch.expanded_local_pos, skip_top_k_top_p=True)
        finally:
            if budget:
                tb.enabled = True
        st = self.sampler.sampling_states
        top_k, top_p = st.get_top_k_top_p(input_batch.expanded_idx_mapping, input_batch.idx_mapping_np)
        if top_k is not None or top_p is not None:  # vLLM's sort-based reference: microseconds on 128 columns
            processed = apply_top_k_top_p_pytorch(processed.float(), top_k, top_p)
        cols, num_sampled = rejection_sample(
            processed, None, remap_drafts(draft_sampled, ids), input_batch.cu_num_logits, pos,
            input_batch.idx_mapping, input_batch.expanded_idx_mapping, input_batch.expanded_local_pos,
            st.temperature.gpu, st.seeds.gpu, self.num_speculative_steps, None,
            use_fp64=self.sampler.use_fp64_gumbel, use_block_verification=False)
        sampled = map_back(cols, ids, input_batch.cu_num_logits)
        num_sampled, num_rejected = rmod.get_num_sampled_and_rejected(
            num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu)
        if not seen["compact"]:
            log.warning("arc2_fnx_plugins: compact rejection on %d candidates per row (logits rows %d, %d reqs)",
                        vals.shape[1], logits.shape[0], input_batch.num_reqs)
        seen["compact"] += 1
        return SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=num_nans,
                             num_sampled=num_sampled, num_rejected=num_rejected)

    cls.__call__ = call
    cls._arc2_compact = True
    log.warning("arc2_fnx_plugins: compact rejection installed (pid %d)", os.getpid())
