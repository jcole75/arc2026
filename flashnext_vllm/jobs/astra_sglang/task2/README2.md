# Task 2: faster serving, unlimited searches, crash recovery

Completed with full-length on-demand evaluation run `E2od2` (`astra-t2-e2od2`, job `c9bae73f9982788a`).

This continues Astra's verified-program-search harness (`README.md`) for ARC Prize 2026 ARC-AGI-2 on 4×L4. The
prompts, the search loop, Python verification, candidate voting and the CPU symmetry pass are Astra's. One
search-policy change is allowed and made: there is no longer a limit on searches per task.

## What changed

### Search policy (the one allowed harness change)

- `attempts: 0` means no per-task limit (`arcsolver/run.py`). Searches run in breadth-first rounds: attempt k of
  every task starts before any attempt k+1. That is the original two-pass order, extended without an end.
  Within a round, unverified tasks go first (Astra's `prioritize_unverified`). Attempts beyond the listed
  policies repeat the last one, the xhigh 40k second search, with a new seed. Every finished search votes
  through the unchanged `rank_candidates`.
- `only_verified_retries` is off. With a limit of two it meant "a second search only for verified tasks". With
  no limit it would have stopped all further searches on unverified tasks, which is a generation limit.
- Admission stops only at the deadline, or after 2× concurrency consecutive zero-token model failures (the
  server is gone and cannot be restarted). The r4 run had produced 1,789 instant failures instead.

### Robustness (no effect on what the model sees)

- Crash recovery (`serving.py` `ServerGroup`). A reload is bounded by the notebook deadline. Astra's version
  bounded it by the failed request's own 1,200 s limit, which a 23 min box reload could never meet. Up to 100
  restarts are allowed while at least 15 min remain. The supervisor waits for GPU memory to be released and kills
  orphaned workers it has seen. Each completed reload increments a generation counter. `client.py` then retries
  the interrupted turn with a fresh time limit and keeps its context, so the search continues instead of
  becoming a `model_error`.
- Per-request timeout: 3,600 s (`request_timeout`); it was a hard-coded 1,200 s.
- `equivariance.postprocess` no longer raises KeyError on a task-subset submission (the r4 crash at the end).
  `kaggle_main` validates a subset run against its own tasks (it used to overwrite it with the fallback).

### Faster startup

- `arcsolver/prefetch.py`: a coordinated page-cache warm-up. It reads the shards in the loader's order with 64
  parallel streams. It stays within a memory window ahead of the slowest rank, which it tracks through
  `/proc/<pid>/maps`. It starts with the first notebook cell, overlapped with the wheel install and the three
  numerical checks. SGLang's per-rank one-shard lookahead and `--weight-loader-drop-cache-after-load` are off;
  the drop-cache option evicted shards the slower ranks still needed. After loading, the device-weight shards
  are re-read so that a crash reload finds them cached, and the PLE shards (copied into pinned host tables) are
  released under memory pressure.

### More throughput

- Expert pruning, calibrated on this solution's own traces. A prefill replay of 48 Kaggle-v13 native
  conversations (non-holdout tasks only, 1.16 M tokens) through SGLang's expert-distribution recorder gave
  routing counts. The kept set is the 384 of 512 experts per layer with the most routed tokens, which retains
  98.6% of token-expert assignments on average and 95.7% in the worst layer
  (`experiments/task2/expert-keep-k384.json`). The model is loaded through a symlinked view whose config
  declares 384 experts and a hash-checked loader hook that skips unlisted experts, renumbers the kept ones and
  slices the router rows. A second patch gives the unpruned MTP draft an identity expert placement. Weights per
  L4: 14.91 GB instead of 18.54 GB.
- The freed memory goes to 16 concurrent requests (was 5), 112 Mamba states (7 per request, so idle
  conversations keep a prefix checkpoint), a 485k-token KV pool (was 129-163k) and 1,024-token prefill chunks
  (was 256). `memory_fraction` is 0.91, so runtime Triton autotunes have room; at 0.94 the first prefill ran
  out of memory.
- Forced-tool prompt. When the harness forces `submit`, the pinned SGLang rendered only that tool into the
  system prompt. That changed the prompt prefix, so the radix cache missed the whole conversation on every
  forced turn and again on the next normal turn (about 1.2 M of 2.07 M fresh prefill tokens in E1e). The
  hash-checked patch renders every tool the client sent, as on ordinary turns. The same call constraint still
  forces `submit`. The request the harness sends is unchanged. On forced turns the model now sees the same tool
  list as on its other turns.

## Measurements

| Run | Where | Setup → first search | Decode tok/s (running) | Prefill tok/s | Crash / recovery | Holdout28 | Full Eval120 |
|---|---|---|---|---|---|---|---|
| Kaggle v13 (Oct 29, Astra) | Kaggle 4×L4 | 1,300 s | 212 (5), 254 (6) | ~1,030 | crash at 4.5 h, no recovery | 12/47 (4.5 h, xhigh 80k text) | — |
| r4-c08 (Nov 5) | box | 2,208 s | 303 (8) | ~1,000 | crash 37 min, both reloads timed out | 3 verified | — |
| K1 | Kaggle 4×L4 | 398 s after install (500 s) | 407 (16) | 2,514 | injected kill: 645 s reload, searches kept | 13/47 in 49 min | — |
| E1e | box | 766 s | 405 (16) | 2,519 | injected kill: 619 s reload | 9/47 partial (preempted) | — |
| KN1 (deliverable notebook) | Kaggle 4×L4 | 991 s from first cell | ~410 (15-16) | — | natural crash at 3 min; 1,509 s reload | 0/47 (1 h cap ran out) | — |
| **E2od2** (`astra-t2-e2od2`, 120 tasks) | box, on-demand (11.0 h) | 780 s after install (505 s) | ~425 (16) / 293.0 net | 2,500–4,232 | 0 crashes, ran full 37,081 s to deadline | **20/47** | **67/120 tasks (55.83%), 97/172 outputs (56.40%)** |

### E2od2 Full-Length Summary (`c9bae73f9982788a`)

- **Total generated tokens:** 10,865,882 across 37,081.1 s solve time (293.03 tok/s net end-to-end throughput).
- **Searches completed:** 370 total attempts across all 120 tasks (first pass across all 120 tasks finished in 15,043.6 s).
- **Verified candidates:** 79 / 120 tasks verified (177 verified search trajectories, 153 token_limit, 24 turn_limit, 14 model_error, 2 deadline).
- **Symmetry postprocessing:** 19.0 s, 2,516 candidates checked, 1,548 accepted, 6 changed second guesses.
- **Public Evaluation Score:** **67 / 120 tasks solved (55.83%)**, **97 / 172 test pairs solved (56.40%)**, **20 / 47 on Holdout28**.

## Money and quota

Box: see WORK_LOG.md entries (Nov 5: e1c $3.01, e1d $1.90, e1e $5.10, cancelled jobs $0; Nov 6: e2 Spot
$0.56, E2od2 $43.59). Kaggle: 49.31 → 53.22 h used of 60 (K1 2.19 h, KN1 1.72 h); 6.78 h left.
