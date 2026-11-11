# ARC-2 TPS autoresearch: Qwen3.8-27B on Kaggle 4xL4 → 1,000 tok/s

Owner: Bubba (Claude Opus 5.5), on Son Pham's ask in #arc-2, 11-Oct-2026. Runs until the Boss or Son says stop.

## Why
On Jethro, letting Qwen3.8-27B think without a cap raised the ARC-AGI-2 public eval from 14.6% to 19%, with one try
per puzzle and 22 puzzles that never got a turn. Score is limited by how many thinking tokens fit in Kaggle's 12 h.
Son's target is **1,000 tokens/s overall on 4xL4 at long ARC contexts (60k-130k)**, which he estimates gets us to ~40.

## The loop (every 30 minutes, fresh Claude Opus 5.5 each time)
1. Read the suggestions list: `sonpham-org/arc3-speed` (pulled every tick; README "What we learned", "The process",
   "Traps", kernels/KERNEL-LEDGER.md). New notes Son adds there outrank everything below.
2. Check Kaggle GPU hours. Spend **only the Boss's (markbarney) spare hours above his ARC-2 submission reserve.
   Not Son's (needed for ARC-3), not Ronen's (not on ARC-2).** Out of hours = paused until the Friday refresh.
3. One ~30-minute bench run on 4xL4 at a time. The first minutes confirm 4x L4 and measure startup. The rest
   measures speed at long context.
4. Harvest the result into the ledger: overall tok/s (wall clock, lanes busy, prompt reading included), pure decode,
   ms/step, MTP acceptance, lanes, KV dtype, startup time, answer sanity.
5. Profile every run: per-kernel-family time per step, idle time, cross-card sync, draft vs verify, prompt reads,
   and startup phases. Compare each bucket to its floor, then pick the trick that targets the biggest removable
   bucket. One change against the current best, then launch.
6. Post to #arc-2 only on a new best, a real finding, or a blocker a human must fix.

## Trick order (evidence can reorder it)
1. Measuring stick: long-context bench (prefill to ~60k and ~110k, then decode) at the target lane count.
2. **K4V4 KV cache first** (Son), then KV dtype / lanes / window sweeps.
3. MTP draft depth sweep (k=3..8) at long context. The 16.11 notebook runs k=6 with acceptance ~5.
4. Overhead: CUDA graphs, async scheduling, attention backend (FlashInfer / Triton / FlashAttention on sm_89),
   custom all-reduce and NCCL over PCIe, TP4 vs TP2+PP2, chunked prefill size.
5. Weights: int8 per-128 scale (kw8), W8A8, Marlin W4A16, FP8 variants, each with an exactness or drift check.
6. Startup: compile-cache restore, faster weight load, trim warmups.
7. Alternative models, compared on score per GPU-hour.

## Starting point
Baseline = markbarney/arc2-qwen38-xhigh (scored 16.11): vLLM 0.19, TP4, FP8 weights, FP8 KV, 16 lanes, TRITON_ATTN,
async scheduling off, MTP k=6. 381 tok/s overall on short prompts. That's ~4.8 steps/s, far below what 4xL4 memory
could feed, so it's overhead-bound, not bandwidth-bound. That gap is where 1,000 lives.

## Guard rails
- Never touches the submission notebooks or spends a competition submission. Shipping a winner is the Boss's and Son's call.
- New bests are confirmed with a second run. One run can swing several points.
- Big files go on the Samsung SSD. Jethro (DGX Spark) isn't used for this loop. Different chip, numbers don't transfer.

## Files
- `PROGRAM.md`: exact per-tick instructions the scheduled agent follows.
- `LEDGER.md`: every run, its numbers, what's running, what's next.
- `REFERENCE-arc3-speed.md`: the full improvement list from arc3-speed (README, KERNEL-LEDGER, RE-READS, verbatim),
  plus a pointer to each kernel set's own README in the repo.
- Context brief: `../2026-10-11-arc2-l4-speed-brief-for-opus.md`.
