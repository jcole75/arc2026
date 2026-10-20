# Flash-Next: input embedding in host RAM gives +6.9% KV pool, lossless; a host KV tier is worth ≤3.4% (Son, 20-Oct-2026)

Code: `flashnext_vllm/fnx/plugins/arc2_fnx_plugins/embed_host.py` and `preempt_log.py`. Both are already in the
`flashnext_vllm/` snapshot, byte-identical to the measured code, and `register()` there already wires them. Both
are env-gated and do nothing unless set.

## How to turn it on

Add `ARC2_FNX_EMBED_HOST=1` to the vLLM server's environment. In the Kaggle fast-load path that is the `env = dict(...)`
line in `flashnext_vllm/jobs/fnx_kaggle_load/kaggle_fast.py` (~line 387), next to `ARC2_FNX_QSA_FP8KV="1"`.
- It works with the `fnx_overlay` loader: `FnxOverlayLoader` overrides only `load_weights`, and the plugin hooks
  `BaseModelLoader.load_model`.
- Measured on a GCP 4x L4 box with vLLM's stock loader. Not yet run inside the Kaggle notebook.

## What it does

- `embed_tokens` is 248,320 x 2,560 BF16, 1.18 GiB. Under TP4 that is a 0.30 GiB vocab shard per rank, and decode
  only gathers one 5 KB row per token from it.
- Right after the model loads (before vLLM sizes the KV cache), each rank's shard is copied to pinned host memory.
- The parameter's storage is swapped for a CUDA view of that host memory (UVA), exactly as vLLM's own host-pinned
  PLE table works.
- vLLM's stock lookup kernels then read the same bytes over PCIe. The output is bitwise identical, in eager mode and
  inside CUDA graphs.
- The freed GPU memory lands in the KV pool.
- A tied `lm_head` would stay on the GPU; this checkpoint has `tie_word_embeddings: false`.

## Result (keep-384 = your prune25 mask, INT4 "full" config, TP4 + EP4, util 0.96, box job 20-Oct)

| | Stock | `ARC2_FNX_EMBED_HOST=1` |
|---|---|---|
| Weights per rank ("Model loading took") | 13.92 GiB | 13.62 GiB |
| KV cache memory per rank | 4.3 GiB | 4.6 GiB |
| GPU KV cache size (max-model-len 98k, graphs 1-64) | 1,192,470 tokens | **1,275,102 tokens (+6.9%)** |
| Lanes at the 64k cap (59k prompt + 8k gen) | 16 | 17 |
| Decode at that fit (all lanes resident) | ~345 tok/s (16 x the measured per-lane rate) | **365.6 tok/s** (21.5 per lane) |

- At max-model-len 81,920 with graphs up to 32 (the puzzle-run shape), the pool is 1,327,668 tokens with the plugin.
- Gather cost: decode-sized gathers are unchanged (~20 us for 32 tokens). An 8,192-token prefill chunk takes 0.8 ms
  instead of 0.2 ms.
- Host RAM: 0.3 GiB per rank.

## Exactness, and a non-determinism floor to know about

- The lookup itself is bitwise. A GPU check compares the fused vocab-parallel gather and F.embedding at 1 to 8,192
  tokens, eager and in a CUDA graph with fresh ids per replay.
- The full server cannot be compared bitwise, because **the INT4 stack is not deterministic run to run**, even eager
  and one request at a time. We teacher-forced the same held-out reasoning traces (20 items, 297k positions,
  prompt_logprobs top-20):

  | Pair (the same 2 items) | mean \|dlogp\| | p99 | argmax agreement |
  |---|---|---|---|
  | stock vs embed-on-host | 0.0427 | 0.42 | 97.8% |
  | stock vs the same stock server, repeated | 0.0423 | 0.44 | 97.6% |
  | embed-on-host vs itself, repeated | 0.0424 | 0.41 | 97.8% |

  The plugin adds nothing beyond that floor.
- The floor itself matters for any KL or drift comparison on this stack. Two identical passes differ at 99.8% of
  positions. For scale, the INT4 stack's measured cost vs BF16 is mean |dlogp| 0.262.
- The source is not isolated yet. Candidates are QSA top-k ties, split reductions, the GDN kernels and the PLE
  prefetch.
- Greedy decode under CUDA graphs shows the same: the same prompt twice gives first-token logprobs -1.33 then -1.11.

## Preemptions under your adaptive admission, and why we did not build a host KV tier

Run: 30 dev puzzles (dev40 flags, first 30 targets), 64k cap, admission floor 16, 28 lanes, gate at KV 0.85, every
vLLM preemption logged with `ARC2_FNX_PREEMPT_LOG=<file>`. That log records the tokens each preemption throws away,
which vLLM's own `prompt_tokens_total` never counts.

| Minutes | gen tok/s | Running | KV max | Preemptions |
|---|---|---|---|---|
| 5-35 | 509-529 | 28 | 0.46 -> 0.98 | 0 |
| 35-60 | 319-490 | 26.6 -> 18.6 | 1.00 | 10 |
| 60-72 (drain) | 92-144 | 5 -> 2 | -> 0.14 | 0 |

- Whole run: 71.9 min, 403.6 tok/s, 1.74M completion tokens. 20 of 30 traces hit the 64k cap.
- **10 preemptions on only 4 requests**, each throwing away a deep lane (median 55k tokens). In total 497k tokens are
  recomputed: ~149 s of box prefill at the measured 3,349 tok/s, **3.4% of the run**.
- That 3.4% is all a host-RAM KV tier (park a preempted lane's KV in RAM, restore instead of recompute) could buy
  here.
- It cannot keep more lanes resident: a lane's KV has to be on the GPU to decode. The drop after minute 35 is the
  pool holding only ~20 lanes at full depth.
- Building one on vLLM 0.30 would take:
  - prefix caching with `--mamba-cache-mode align --prefix-cache-retention-interval <block size, 1552 here>`. The
    default retention of 0 keeps no GDN checkpoints past the prompt;
  - the OffloadingConnector with `offload_prompt_only: false`;
  - two patches: one skips the QSA raw-key ring cache, which fails its startup asserts; the other fixes a stride
    assumption for packed hybrid layouts.
  Not worth it at ≤3.4%.
- The cheaper fix targets what we saw. vLLM preempts `running[-1]`, the lane it re-admitted last, so a deep lane is
  resumed, recomputes ~50k tokens and is preempted again; 6 of the 10 preemptions were such repeats.
  - A scheduler-policy plugin (victim = fewest computed tokens, or hold a preempted lane until it has room) is being
    measured now on our side.
  - It is not in this repo yet; we will send it if it pays.
