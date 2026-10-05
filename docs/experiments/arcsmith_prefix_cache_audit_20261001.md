# ARCsmith prefix-cache audit (2026-10-01)

**Question:** ARC-3's open-sourced Milestone-2 stacks got about 4x per-level speed, with 94% prefix reuse from hybrid prefix caching, FP8 KV and MTP. Does that carry over to the ARCsmith 27B agent?

**Data:**
- Run `arcsmith_q27_c15_3h_h30_v1` (GH200, vLLM 0.29, 27B NVFP4, MTP2, c15, 3 h, holdout30 = 16/50).
- 1,130 captured chat requests, re-rendered with the served chat template.
- Rendered length equals vLLM's reported `prompt_tokens` for 1,068 of the 1,068 requests that report it.
- Script: `scripts/audit_arcsmith_prefix_cache.py`.
- Copies of the request bodies and tokenizer: `/media/jcole75/8T/arc2026-runs/arcsmith_prefix_cache_audit_20261001`.

## Findings

- **Observed vLLM prefix hit rate:** 51.7% (27B GH200), 55.0% (A3B GH200), 55.0% (L4 c16 run).
  - The same rate on GH200 with free KV means the cause is structural, not capacity.
- **The vLLM hybrid granularity is not the problem.** vLLM uses Mamba cache mode `align` with 1,600-token attention blocks.
  - Ideal token-level reuse against earlier requests is 58.0%; quantized to 1,600-token blocks it is 54.9%.
  - A finer prefix-match unit (Lord Han Solo's vLLM overlay, `--prefix-match-unit 128`) would gain about 3 points.
- **OpenCode compaction is the problem.**

  | | requests | prompt tokens | generated tokens |
  |---|---:|---:|---:|
  | main agent (with tools) | 890 | 19.55M | 4.15M |
  | compaction (summarizer system prompt) | 240 (about 8 per task) | 6.18M (24%) | 2.41M (37% of all generation) |

  - Compaction requests diverge from the main prompt at token 41 because they use their own system prompt and no tools, so their whole history is re-prefilled.
  - Each compaction generates a median of 6.9k tokens (thinking on).
  - Each of the 201 post-compaction main-agent restarts re-prefills its summary-based history: 3.24M tokens.
  - Ordinary main-agent turns are append-only and reuse 70% versus the previous request. Their new tail averages 3.4k tokens, of which about 2.0k is the previous reply (reasoning is kept in 656 of 659).
- **Why compaction is frequent:** the harness passes `--context-size 65536 --output-limit 32768`, so OpenCode reserves 32k for output and compacts at about 32k prompt.
  - Median prompt length at a compaction request is 20.7k (p90 41.9k).
  - Main-agent replies: p50 778, p90 16.9k, p99 32,000 (the cap). 90 of 852 exceed 16k, so lowering the output reserve would truncate about 10% of replies.
- **KV cost:** the 27B has 16 full-attention layers of 64, with 4 KV heads × 256 dims, so bf16 KV is 64 KiB per token.
  - 16 streams × 100k tokens is about 98 GiB, which does not fit 4xL4.
  - 8 streams × 80–96k tokens, or 16 streams × about 45k tokens, does.
  - FP8 KV is reportedly unavailable for NVFP4 Qwen3.8 under vLLM (ARC-3 notes); unverified here.

## Implications

- The ARC-3 4x mostly fixed a stack without prefix caching, with starved KV and with time-based yields. ARCsmith already has caching, MTP2 and moderate concurrency.
- The transferable lever is **fewer compactions**, via a larger OpenCode context (e.g. `--context-size 131072` on GH200, or about 98k at c8 on L4).
  - Upper bound on savings: about 37% of decode plus about 75% of uncached prefill, if compaction were eliminated entirely.
  - This would also stop the post-compaction re-exploration, which the token counts do not capture.
  - Effect on accuracy is unknown: Franzen reports larger context helped on hard ARC-3 games; long-context quality of the 27B is untested.
- **Secondary:** route compaction through the main system prompt and tools (summary instruction as the last user turn) so its prefix is a cache hit (−6.2M prefill tokens).
  - The earlier non-thinking compactor screen was negative (9 vs 13, single run), so keep thinking on.

## Proposed test (not run)

- **Arms:** context 131072 / output 32768 vs the 65536 control, otherwise R56 harness at c15 on GH200, holdout30, 3 h.
- **Primary measures:** correct outputs over time, plus compactions per task and generated tokens per correct output.
- **L4 version:** c8 at context 98304 vs 65536, 2 h each (about 16 L4 quota-hours).

## Review addendum (2026-10-01, Fable): compaction trigger and simulated counts

- **Correction to the trigger description.** OpenCode auto-compacts when the previous turn's `prompt_tokens + completion_tokens` (reasoning included) exceeds `context - output_reserve` = 32,768. Every one of the 228 compactions that follow a main turn was preceded by a turn with prompt+completion > 32,768 (p50 43.4k; prompt alone p50 31.4k). Long thinking replies (p90 16.9k, cap 32k) therefore pull compactions earlier than history length alone would.
- **Simulated compactions per task** (replaying the captured growth per session with the same trigger; reproduces the observed 8.0/task at the current setting):

  | context | output reserve | threshold | compactions / task |
  |---:|---:|---:|---:|
  | 65,536 (current) | 32,768 | 32,768 | 8.2 (observed 8.0) |
  | 65,536 | 16,384 | 49,152 | 4.6 (but truncates ~10% of replies) |
  | 131,072 | 32,768 | 98,304 | 1.7 |
  | 262,144 | 32,768 | 229,376 | 0.4 |

- The simulation assumes the agent's trajectory does not change with a longer context; in practice it would spend fewer turns re-exploring after summaries, so this is conservative on tokens but says nothing about accuracy.

## vast.ai tests (2026-10-01)

Rented 4x RTX 4090 (vast.ai instance 53694546, $1.80/h; sm89 like the L4, 24 GB each, so the same kernel
paths and KV capacity as Kaggle's L4x4, but faster). Image `vllm/vllm-openai:v0.27.1` (Kaggle's vLLM
version), weights `unsloth/Qwen3.8-27B-NVFP4` from HF (config.json sha256 identical to the Kaggle snapshot),
harness bundle extracted from the Kaggle notebook cells (hash-verified) with the pinned OpenCode/proot/bwrap
binaries. Package: `/media/jcole75/8T/arc2026-runs/vast_arcsmith_pkg_20261001` (`run_arm.sh` mirrors the
notebook's server and solver invocations).

### FP8 KV cache: works

`--kv-cache-dtype fp8` with the notebook's other flags (TP4, MTP2, prefix caching, c8): server ready in
311 s, FlashInfer resolved `kv_cache_dtype=float8_e4m3fn, arch=sm89`, smoke request answered correctly
with reasoning. Available KV memory 14.09 GiB per GPU; **GPU KV cache size 1,617,547 tokens** (6.17 streams
at 262k, i.e. about 16 streams at 100k). The ARC-3 note that fp8 KV is impossible for NVFP4 Qwen3.8 under
vLLM does not hold for the 27B on vLLM 0.27.1. Accuracy with fp8 KV is untested (vLLM warns of a possible
drop without scaling factors); treat it as a capacity lever to validate separately.

### Context A/B (running)

Arms `ctx131k_c8` then `ctx65k_c8`: agent context 131,072 vs 65,536 (output reserve 32,768 in both), c8,
2 h solver clock each, bf16 KV, seed 20260910, holdout30 panel, multi-test-first order. Outputs scored
host-side; compactions counted from the OpenCode session records.

#### Arm A result: ctx131k_c8 (2026-10-01, 4x4090)

- Server ready 75 s (warm compile cache); runner used 7,026 of 7,200 s; all 30 tasks returned.
- **7/50 top-2 (7 top-1), task-macro 4.0/30**: 221dfab4 (2), 247ef758 (1), 4a21e3da (2), 53fb4810 (1), dd6b8c4b (1).
- **Compactions: 6 total, 0.2 per task** (GH200 65k run: 8.0 per task). Prefix-cache hit rate 82.1% (GH200 65k: 51.7%).
- Tokens (OpenCode per-message records): input 7.18M, output 1.98M. Generation 310 tok/s mean while busy (p90 461) at c8.
- Analysis: `/media/jcole75/8T/arc2026-runs/vast_arcsmith_ctx_ab_20261001/ctx131k_c8/ANALYSIS.json`.

#### The 32k output cap is the larger waste (arm A analysis)

- In arm A, 35 of 261 assistant turns ended with `finish=length` (the 32,768 output limit), and those turns
  held **57% of all generated tokens** (1.12M of 1.98M). 26 of 30 tasks had at least one capped turn.
- **18 of 30 tasks never replaced the solver stub.** 17 of them had 1–2 capped turns and ≤10 tool calls.
  Trace of 16b78196: three bash calls in the first 19 s, then a think that hits the cap at +1,227 s with no
  tool call; the no-write rescue prompt (variant `medium`) follows and also thinks to the cap. 28 minutes, no code.
- The effort text does not restrain the thinking (the medium-variant rescue capped too). The notebook's
  `--disable-first-candidate-thinking-repair` flag is parsed but unused in this bundle.
- GH200 R56 run for comparison: 43 of 852 main replies capped (5%), carrying 33% of main-agent generated
  tokens. With compaction (37% of all generation) about 58% of that run's generated tokens produced nothing.
- Per-stream decode at c8 on 4x4090 was ~26 tok/s, so one capped turn costs ~20 min.
- **Arm C queued:** `ctx131k_out64k_c8` = arm A with `--output-limit 65536` (compaction threshold 65k prompt,
  ~4.6 compactions/task by simulation), to see whether the long thinks finish and act.

#### Arm B result: ctx65k_c8 (paired control)

| metric | ctx131k_c8 | ctx65k_c8 |
|---|---:|---:|
| top-2 outputs /50 | 7 | **10** |
| task-macro /30 | 4.0 | 7.0 |
| tasks logged (not censored) | 30 | 27 |
| tasks that never replaced the stub | 18 | 13 |
| compactions | 6 | 78 (2.6/task) |
| assistant turns | 261 | 441 |
| output tokens | 1.98M | 2.40M |
| prefix-cache hit rate | 82.1% | 51.4% |
| generation tok/s while busy | 310 | 383 |

Solved in both: 3 tasks; only 131k: 2; only 65k: 4. The score gap (3 outputs) is inside noise, but the
mechanism signal is not what the audit assumed: the 131k arm compacts less and reuses more cache, yet
produces fewer turns, more stub tasks and fewer outputs. Hypothesis: compaction acts as a reset after a
runaway think, because after a capped 32k turn the retained reasoning pushes the next request over the
65k threshold, the history is summarized, and the agent resumes short and acts; at 131k the capped
reasoning stays in context and the rescue turn runs away again. Larger context alone is therefore not a
win for this harness; the output-cap behaviour has to be fixed first (arm C tests a 65k output limit).

Evidence for the reset reading (next assistant turn after a capped turn):

| arm | capped turns | followed by another capped turn | session ended | compaction next | tool call next |
|---|---:|---:|---:|---:|---:|
| ctx131k | 35 | 9 | 10 | 3 | 11 |
| ctx65k | 25 | 0 | 0 | 13 | 11 |

Solved-task turn sequences (t = tool call, L = capped, C = compaction): at 65k, 3 of 7 solved tasks went
cap → compaction → tool calls; at 131k, 4 of 5 solved tasks went cap → tool call directly, so recovery
without a reset happens, just less reliably. Both `--disable-first-candidate-thinking-repair` and
`--no-write-rescue-disable-thinking` are recorded in the run config but applied nowhere in this bundle.

**Arm D queued:** `ctx98k_out64k_c8` = context 98,304 with output 65,536, i.e. arm B's 32k compaction
threshold with the doubled output cap, completing a 2x2 with arms A–C (context x output limit).

#### Arm C result: ctx131k_out64k_c8 — the output limit did not move

- **0/50.** Stub tasks 20, capped turns 37 holding 58% of output tokens, compactions 9, turns 278: the
  mechanism metrics match arm A (18 / 35 / 57% / 6 / 261) almost exactly, and the longest reply is still
  exactly 32,000 tokens. `--output-limit 65536` therefore did not change the per-request cap; arm C is
  in effect a replicate of arm A (compaction threshold 65k instead of 98k).
- **Noise calibration:** two near-identical arms scored 7 and 0 of 50. Single 2-hour runs on holdout30 at
  this budget cannot rank settings by score; only the mechanism metrics (stub tasks, capped turns, wasted
  tokens) are stable enough to compare, and a submission decision needs replicates.
- Arm D (98k / "64k") is consequently a replicate of arm B's compaction threshold (32,768) at a larger
  context value, i.e. close to a seed-free replicate of B.

#### Where the 32,000 cap comes from, and arm E

- The harness wrote `limit.output = 65536` into the task's opencode.json, but OpenCode clamps the request's
  `max_tokens` at its internal `OUTPUT_TOKEN_MAX` (32,000). The pinned binary reads the override
  `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX` (`outputTokenMax: G("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX")`).
- `max_tokens_proxy.py` (package dir) is a loopback proxy that rewrites `max_tokens` and streams the reply;
  smoke-tested on the box (32,000 -> 65,536, SSE intact). `run_arm.sh` starts it when `PROXY_MAX_TOKENS` is set.
- **Arm E queued:** `ctx131k_cap64k_c8` = arm A with the cap raised to 65,536 via both the env var and the
  proxy (the proxy log's `max_tokens_in` shows whether the env var reached OpenCode inside the sandbox).
  Measures: do the capped thinks finish below 64k and act (reply-length distribution, stub tasks, capped turns).

#### Arm D result and the four-arm picture (all c8, 2 h, 4x4090, same seed)

| arm | agent context | configured output | effective cap | compactions | stub tasks | turns | top-2 /50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A ctx131k | 131,072 | 32,768 | 32,000 | 6 | 18 | 261 | 7 |
| B ctx65k | 65,536 | 32,768 | 32,000 | 78 | 13 | 441 | 10 |
| C ctx131k_out64k | 131,072 | 65,536 | 32,000 | 9 | 20 | 278 | 0 |
| D ctx98k_out64k | 98,304 | 65,536 | 32,000 | 25 | 15 | 274 | 11 |

- Union of the four arms: 15/50 (tasks solved in at least one arm). Scores of near-identical arms differ by
  up to 7 outputs, so the per-arm scores are noise-dominated; the stub-task and compaction counts move
  together with the scores in the direction the reset hypothesis predicts (more compactions, fewer stubs,
  more outputs), but a 4-arm, single-seed design cannot establish it.
- Decision for the harness: the actionable defect is the runaway think that hits the cap and leaves the
  session with nothing; a larger context is only useful once that is handled (reset the turn, or let it
  finish — arm E).
- Measured compaction trigger (prompt+completion of the turn before each compaction, minimum): 33.6k at
  65k context, 66.4k at 98k, 99.8k at 131k. So the threshold is context minus the *effective* output
  reserve (min(configured output, OpenCode's 32,000 clamp)); with the clamp raised to 65,536 (arm E) the
  131k arm's threshold drops to about 65k.

#### Candidate fixes for the capped turn

1. **Strip dead reasoning (proxy, no harness change).** In later requests a capped turn appears as an
   assistant message with `reasoning_content`, empty content and no tool calls (14 such in the GH200 R56
   captures). `max_tokens_proxy.py --strip-capped-reasoning` deletes the reasoning of exactly those
   messages, so the next turn starts from the useful history instead of resuming a dead think. This
   reproduces what compaction did by accident in arms B/D, without summarizing the history.
2. **Let the think finish (arm E):** cap 65,536 via `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX` or the proxy.
   Costs up to ~40 min per long turn at c8 on L4-class streams.
3. **No-think rescue (harness change):** add a `<model>-nothink` alias (`chat_template_kwargs.enable_thinking=false`)
   to the task's opencode.json and pass it as `--model` for the rescue `opencode run`; this is what
   `--no-write-rescue-disable-thinking` was meant to do. Weaker than 1 because a no-think solver guess
   rarely passes training pairs.

#### Arm E interim (45 min in, proxy log)

- `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX` did **not** reach OpenCode inside the proot sandbox (every request
  arrived with `max_tokens` 32,000); the proxy rewrite to 65,536 did the work.
- 149 requests: finish tool_calls 140, stop 6, length 3. Completion tokens p50 952, p90 29.7k, max 65,536.
  **14 replies exceeded 32,000 tokens; 11 of them finished and acted below 65,536, 3 hit the new cap.**
  So most "runaway" thinks are 32–64k thinks that complete; at the 32k cap they were all lost.

#### Reasoning effort: the harness setting is inert (from the ARC Prize post of 2026-10-01)

- ARC Prize verified Qwen3.8-27B at 42.4% on ARC-AGI-2 ($0.45/task) and noted the chat template guides
  `low` and `xhigh` but not `medium`, so medium used more tokens yet scored below low.
- The model's `chat_template.jinja` confirms it: `reasoning_effort` defaults to `xhigh` (`high` maps to it),
  guidance text exists only for `xhigh` and `low`; `medium` enables thinking with no guidance.
- The GH200 R56 captures show the harness's requests carry only model/max_tokens/tool_choice/stream/seed:
  no `reasoning_effort`, no `chat_template_kwargs`. **`--opencode-variant xhigh` and the rescue's `medium`
  never reached vLLM; every turn ran at the template default (xhigh).** `low` has never been tried.
- `max_tokens_proxy.py --reasoning-effort low` injects `chat_template_kwargs.reasoning_effort`.
  **Arm G queued:** arm F plus low effort (`ctx131k_cap64k_strip_low_c8`), to measure tokens per task and
  outputs under the time cap; ARC Prize's low > medium result suggests low keeps most accuracy at far
  fewer tokens, which is the regime the L4 budget needs.
- Direct (no-tool) answers are not a lever here: the base 27B direct-with-reasoning scores 3/50 on holdout30.

#### ARC Prize verified results for Qwen3.8-27B (arcprize.org/results/alibaba-qwen3-8-27b, read 2026-10-01)

Semi-private ARC-AGI-2: xhigh 42.4% ($0.447/task), low 22.8%, medium 13.2%, none 1.5%; ARC-AGI-1: xhigh
87.5%, low 69.2%, medium 68.7%, none 34.0%. Direct prompting (their baseline harness) on Baseten, BF16;
cost from recorded tokens at $0.425/M input and $2.55/M output, so about 170k output tokens per task.

Public-eval per-task table restricted to holdout30 (direct prompting, pass marks):

| effort | passes /30 | tasks |
|---|---:|---|
| xhigh | 10 | 16de56c4 2d0172a1 3dc255db 409aa875 4a21e3da 581f7754 7666fa5d 7b3084d4 8f215267 d35bdbdc |
| medium | 3 | 4a21e3da 53fb4810 8f215267 |
| low | 2 | 4a21e3da 8f215267 |
| none | 0 | |

- Direct xhigh equals ARCsmith's best task-macro on holdout30 (10/30 after 3 GH200-h at c15) with about a
  third of the tokens, and solves a largely different set: the agent's hits on this panel (221dfab4,
  247ef758, 53fb4810, 62593bfd, dd6b8c4b) are all misses for direct xhigh. Union of the two sets: 15/30.
- The repo's earlier direct screen scored 3/50 outputs on holdout30; the cap and prompt of that screen
  need checking against this (ARC Prize's attempts run to ~80k thinking tokens).
- On this hard panel low collapses (2/30), so a low-effort agent arm (G) is expected to lose accuracy;
  the question is only whether it wins under a wall-clock cap.

#### Direct-prompt arm (H) queued after G

`direct_arm.py` reproduces ARC Prize's model_baseline protocol: their `system_prompt.txt` (fetched
2026-10-01) with training pairs rendered as `--Example i-- / INPUT: / OUTPUT:` JSON grids, test input as
JSON, one chat request per test input, `chat_template_kwargs.reasoning_effort=xhigh`, answer = last JSON
grid in the reply. Arm `direct_xhigh_64k_a1`: holdout30, 1 attempt per test output, 65,536 max tokens,
c8, bf16 KV, same vLLM flags as the agent arms, 9,000 s launch deadline. Purpose: does our NVFP4 27B under
vLLM 0.27.1 reproduce the ~10/30 that ARC Prize's table shows for xhigh on these tasks, at a 64k cap and
one attempt? If yes, a direct stage is a cheap, NVARC-complementary component for the Kaggle ensemble.

Box queue (all on instance 53694546): E ctx131k cap64k -> F + strip -> G + low effort -> H direct xhigh.

#### Arm E result: ctx131k_cap64k_c8 (cap 65,536 via proxy)

| metric | A ctx131k (cap 32k) | E ctx131k (cap 64k) |
|---|---:|---:|
| top-2 outputs /50 | 7 | **11** |
| task-macro /30 | 4.0 | 6.83 |
| tasks finished inside the clock | 30 | 26 |
| stub tasks (no solver ever written) | 18 | **7** |
| capped turns | 35 of 261 (13%) | 4 of 297 (1.3%) |
| replies > 32k tokens | 0 (impossible) | 27, of which 23 finished and acted |
| output tokens | 1.98M | 2.56M (51% in the >32k replies) |
| compactions | 6 | 16 |
| gen tok/s busy | 310 | 418 |

- The first arm where the mechanism and the score move together: the runaway thinks mostly complete
  between 32k and 64k and then act, and the stub count falls by more than half. Score ties the best
  arms (B 10, D 11) with a different failure profile (time-censoring instead of stubs).
- Remaining cost: long thinks eat the clock (4 tasks censored at c8 on 4x4090; L4 streams are slower).
- E's hits: 16de56c4 (2), 247ef758, 36a08778, 4a21e3da (2), 53fb4810, 7b0280bc, 8f215267, d35bdbdc, dd6b8c4b.
  Three tasks (36a08778, 7b0280bc, d35bdbdc) were solved by no other arm; union of the five arms 18/50.

#### Arm F result: ctx131k_cap64k_strip_c8 (E + strip dead reasoning)

- **11/50 (task-macro 7.5)**, same as E. Capped turns 8 of 274 (E: 4 of 297); replies >32k 24; the strip
  rule fired on only 2 messages in the whole run, so it is not the lever; it stays in the proxy as a no-cost
  guard.
- Stub tasks 16 (E: 7), but the per-task sequences show what "stub" mostly is now: ten tool-call turns
  with no write, then the harness stop from `--max-unmodified-solver-steps 10`, then a short rescue. That
  mode (REPL exploration without ever drafting solver.py) swings between replicates, so stub count is as
  noisy as the score; only the capped-turn count is a stable mechanism signal, and it stays low.
- Solved in both E and F: 5 tasks; only E: 4; only F: 3. Union of all six arms so far: 20/50.
- Decision for the notebook: cap 65,536 via the proxy (+strip), fp8 KV, 131k agent context, 16 streams.

#### Candidate notebook built (2026-10-02)

`scripts/create_arcsmith_cap64k_fp8_20261002.py` -> `notebooks/arc2026-nvarc-arcsmith-cap64k-fp8-20261002.ipynb`
(46 cells; built from the hash-verified v13 source). Changes, all in the fallback stage: `--kv-cache-dtype fp8`
(same 8 GiB KV budget, so 16 streams fit ~100k contexts), agent context 131,072, and `scripts/max_tokens_proxy.py`
bundled and hash-listed, started after `SERVER_READY.json`, with the runner's `--base-url` pointing at it
(max_tokens 65,536, strip capped reasoning); proxy terminated on signal/watchdog paths. NVARC settings,
holes-only routing and merge policy unchanged. Kernel metadata staged at
`dist/kaggle-kernels/nvarc-arcsmith-cap64k-fp8/` (not pushed). Pending: arm G (low effort) and arm H
(direct prompting) decide whether a direct stage is added ahead of the agent.

#### Arm G result: ctx131k_cap64k_strip_low_c8 (reasoning_effort=low injected)

- **1/50 (task-macro 1.0)** vs 11/50 for arm F at xhigh. 422 of 423 requests carried the injected
  `chat_template_kwargs.reasoning_effort=low`. Turns 472 (F: 317), output tokens 2.54M (F: 2.38M),
  reply p50 1,445 / p90 17.9k, 3 capped. Low effort shortened individual thinks but the agent took more
  turns and solved almost nothing; no token saving either. Consistent with ARC Prize's low = 2/30 on these
  tasks. **Low effort is rejected for the agent; xhigh stays.**

#### Arm H result: direct_xhigh_64k_a1 (ARC Prize protocol, our NVFP4 27B, vLLM 0.27.1)

- 50 requests (one per test output), c8, 65,536 cap: **finish stop 21 / length 29**; all 21 completed
  replies parsed; **9/50 correct (7 tasks, task-macro 5.17)** in 6,637 s including server start. Median
  request 1,050 s (~62 tok/s per stream at c8 on 4x4090); 2.96M completion tokens, 58% of them in capped replies.
- Hits: 16de56c4.1, 247ef758.1, 36a08778.0, 409aa875.0, 4a21e3da.0+.1, 8f215267.0, d35bdbdc.1+.2.
  Overlap with ARC Prize's xhigh passes on holdout30: 5 of their 10 (16de56c4, 409aa875, 4a21e3da,
  8f215267, d35bdbdc); ours only 247ef758, 36a08778; theirs only 2d0172a1, 3dc255db, 581f7754, 7666fa5d,
  7b3084d4 (plausibly among our 29 capped replies; their attempts run to ~80k tokens, two attempts).
- Versus agent arm E (11/50 in 2 h, same hardware): direct is simpler (no OpenCode, no sandbox, batchable),
  slightly fewer outputs at a 64k cap, and 43% accuracy on the replies that finish; the loss is entirely in
  the capped tail, so the cap (and the per-stream speed on L4) is the design variable.

#### Direct-fallback candidate built and tested (2026-10-02)

`scripts/create_arcsmith_direct_fallback_20261002.py` -> `notebooks/arc2026-nvarc-direct-fallback-20261002.ipynb`
(47 cells from the hash-verified v13 source). NVARC, handoff, slot report, fallback plan and all integrity
checks unchanged. The agent phase is replaced (SETTINGS `fallback_stage="direct"`) by `run_direct_phase`:
`scripts/direct_arm.py` (bundled, hash-listed, with `scripts/arcprize_system_prompt.txt`) runs one request per
plan-empty (task, test index) in the audited hole order, xhigh, `direct_max_tokens` 90,112, c8, bf16 KV with
an 11 GiB budget (`kv_cache_dtype` switchable to fp8 pending arm I); answers are banked into the root
submission every 60 s through `_merge_direct`, which fills only slots the plan marks empty and never writes a
grid equal to the other attempt; `_restore_primary_if_needed` still guards every retained NVARC slot.
Tests: unit test of `_direct_targets`/`_merge_direct` extracted from the built run cell (retained slots
untouched, duplicate-attempt refusal, index routing); end-to-end `direct_arm.py --targets` against a mock
OpenAI endpoint (routing, parsing, invalid-target dropping, partial submission). Kernel metadata staged at
`dist/kaggle-kernels/nvarc-direct-fallback/` (not pushed).
- Visible-run handling: the public integration check keeps NVARC's "cheap canary" pattern: the direct phase
  uses `direct_visible_max_tokens` 24,576 outside hidden reruns (full 90,112 cap hidden), and
  `finish_inline_acceptance` counts parsed direct answers from `direct/records.jsonl` as the
  "verified solver" rows (reported as `fallback_mode: direct`). Launch reserve 1,800 s so no request starts
  that cannot finish before the archive deadline.

#### Correction: fp8 KV gives no capacity on this model

Arm I (direct, `--kv-cache-dtype fp8`) reports a 1,651,805-token KV pool, identical to the bf16 run (the
earlier fp8 probe: 1,617,547). vLLM aligns the attention block size to the Mamba page size for this hybrid
model, so the pool is bound by the linear-attention state, which fp8 does not shrink. fp8 KV is dropped
from both candidates (`kv_cache_dtype` stays "auto"); the cap64k agent notebook was rebuilt accordingly.
Capacity planning for L4: 11 GiB bf16 ≈ 1.26M tokens, so c8 at 12k prompt + 90k generation (0.8M) fits.

#### Pushed (2026-10-02 ~07:10 UTC)

`jcole75/nvarc-direct-prompt-fallback` version 1 (notebook sha256 bef09ac6...), private, offline, L4x4,
pinned docker image; visible canary running (public 3-task panel: NVARC on one task, direct fallback on the
two holes at a 24k cap). Submission to the competition is made from the Kaggle UI after the canary's
acceptance report is read.

#### Arm I result: direct replicate (fp8 KV, same capacity as bf16)

- **12/50 correct (11 tasks, task-macro 7.33)**; finish stop 26 / length 24; all completed replies parsed.
  Second direct draw at the same settings as H (9/50): mean 10.5/50 for one attempt at a 64k cap.
- Two independent direct attempts (H ∪ I) solve 15/50; with agent arm E the union is 18/50. So a second
  attempt per slot, when time allows, is worth about +3 outputs on this panel.
- vast.ai instance 53694546 destroyed 2026-10-02 ~10:55 UTC; credit left $13.44; total spend ≈ $38.

#### Submitted (2026-10-02 10:52:53 UTC)

Visible canary cancelled by the user (about 4 min of L4 quota left; the visible phase is v13's untrimmed
4,200 s panel). Version 2 submitted from the notebook UI with the visible run cancelled; the hidden rerun
is therefore the first execution of the direct phase. Fail-safes unchanged from v13: any exception after
the NVARC handoff restores the validated NVARC submission; direct answers are banked progressively into
plan-empty slots only. Watcher: `work/submission_watch/watch_20261002.sh` (polls from T+10 h, 15-min cadence).

#### GH200 direct-prompt ceiling test (2026-10-03 01:30 CDT): `direct_xhigh_96k_a2_gh200_20261002`

- 27B NVFP4 under vLLM 0.29 (GH200), ARC Prize prompt, xhigh, **cap 98,304, 2 attempts, c16**, holdout30:
  **18/50 top-2, 11/50 top-1, task-macro 11.0/30** in 10,999 s (server 220 s). 100 requests: 68 finished,
  32 capped; completion tokens p50 **83.6k**, p90 at the cap; 73 of 100 replies exceeded 64k.
- Best single-component holdout30 result to date (ARCsmith agent 3 h c15: 16/50; NVARC-93k at 128 TTT
  items: 11/50). The 64k-cap arms (9 and 12/50, one attempt) were losing most of their replies to the cap.
- Design consequences for the Kaggle fallback: cap ~96k, first attempts on every hole before any second
  attempt (direct_arm already orders jobs that way), c8 on L4x4 (bf16 KV 11 GiB ≈ 7 concurrent 110k
  contexts); at ~600 tok/s aggregate on L4x4 an attempt costs ~2.4 stream-minutes per 1k tokens → ~100
  attempts in a 4 h residual, enough for one attempt per NVARC hole on the hidden set.

#### Holes are not where the value is (2026-10-03 01:45 CDT)

NVARC-93k at 128 TTT items (`nvarc_ttt_r11/nvarc93k_t16_holdout30`) leaves **1 of 50** attempt slots empty
on holdout30, while the GH200 direct run solves 12 outputs NVARC got wrong with both attempts. Union 23/50.
Attempt-2 replacement policies on holdout30:

| policy | top-2 /50 | task-macro /30 |
|---|---:|---:|
| NVARC top-2 (baseline) | 11 | 6.67 |
| NVARC attempt 1 + direct attempt 1 as attempt 2 | **16** | **10.00** |
| direct top-2 only | 18 | 11.00 |

NVARC top-1 is 9; only 2 solves came from its attempt 2, so replacing attempt 2 costs little. The hidden
set allows ~100 direct attempts in the residual (~28% of outputs), so targets must be chosen: v18's KGMon
admission (lowest-confidence fraction of answered items, attempt 2 marked replaceable) is the mechanism.
Next build: direct phase on the v18 base: fill plan-empty slots, then replace attempt 2 on admitted rows,
first attempts before second attempts, cap 98,304.

#### Direct + KGMon candidate built (2026-10-03 02:40 CDT)

`scripts/create_direct_kgmon_fallback_20261003.py` -> `notebooks/arc2026-nvarc-direct-kgmon-fallback-20261003.ipynb`
(49 cells) from the v18 source (sha 35dc7c4e…). NVARC primary and the KGMon admission are unchanged except
`kgmon_target_fraction` 0.25 -> 0.30. The agent phase is replaced by the direct phase: targets = plan-empty
slots + admitted `replaceable` attempt-2 slots in the frozen KGMon order; first attempts on every target
before any second attempt; cap 98,304 (24,576 in visible runs); c8, bf16 KV 11 GiB. `_retained_primary_slots`
authorizes a changed replaceable slot only if it equals one of the direct phase's recorded answers and
differs from attempt 1; retained slots stay byte-identical. The OpenCode routing canary is skipped in
direct mode; visible acceptance uses direct-specific checks. Unit-tested merge (fill, replace, equal-answer
no-op) and checksum simulation with newline-terminated bodies.

#### Kaggle canary v4 (holes-only direct, 2026-10-03 05:20 CDT): mechanism works, visible cap too small

- Full chain ran on L4x4: NVARC public panel, handoff, bundle checksums (newline fix), vLLM server, direct
  phase (DIRECT_STARTING/FINISHED receipts): 5 targets, 5 requests, **all capped at the 24,576 visible cap**,
  0 parsed, 0 filled; acceptance failed only on the "produced an answer / filled a hole" checks.
- **L4 speed:** 122,880 tokens in 723 s at 5 streams ≈ 34 tok/s per stream. A 90k think ≈ 45 min; a 4 h
  residual at 8 streams ≈ 45 attempts (not the ~100 estimated from the 4090 box).
- Fix: visible runs now use `reasoning_effort=low` and a 300 s launch reserve (hidden runs keep xhigh,
  98,304 cap, 1,800 s reserve); both direct builders updated; `nvarc-direct-kgmon-fallback` v2 pushed.

#### Solves as a function of the completion cap (GH200 xhigh run, 100 requests, holdout30)

Correct attempts counted only if their completion fit under the cap (truncation analysis of the 98,304 run;
tokens spent = Σ min(tokens, cap) over the 100 requests).

| cap | top-2 outputs | top-1 | tokens spent | correct attempts within cap |
|---:|---:|---:|---:|---:|
| 32,768 | 0 | 0 | 3.3M | 0 |
| 49,152 | 6 | 4 | 4.8M | 7 |
| 65,536 | 9 | 6 | 6.1M | 12 |
| 81,920 | 13 | 8 | 7.1M | 18 |
| 98,304 | 18 | 11 | 7.8M | 25 |

Correct answers finish at a median of 65.7k tokens (wrong-but-finished at 73.8k; 32/100 capped). Under 32k
nothing is solved, so a 32k agent-style cap is the worst possible setting for this model at xhigh, and the
fallback must keep the 98k cap. On L4x4 at ~30–34 tok/s per stream a 98k attempt is ~50 min, so a 4 h
residual at 8 streams buys ~40 first attempts (~9 solved outputs at the holdout30 rate). The runner now sizes
late launches to the remaining clock and skips launches that cannot reach 49k tokens.

#### Target selection for a time-limited direct phase (holdout30, NVARC-93k t16 × GH200 direct xhigh)

Per output: replace NVARC attempt 2 with direct attempt 1 → gain = [a1 or d1] − [a1 or a2]. Over all 50
outputs: 7 gains, 2 losses (NVARC attempt 2 was right), net +5. Only 2 of the 7 gains lie in the lowest-30%
KGMon band; direct solves are spread across NVARC's confidence range. Cumulative gain after the first K
attempts (holes first in all orderings):

| ordering | K5 | K10 | K15 | K20 | K30 | K50 |
|---|---:|---:|---:|---:|---:|---:|
| KGMon ascending | 0 | 0 | +2 | +3 | +3 | +5 |
| smallest task first | 0 | +1 | +3 | +3 | +6 | +5 |
| lowest-30% KGMon, then smallest | +1 | +2 | +2 | +2 | +4 | +5 |

Decision (both direct notebooks): admit every answered item (`kgmon_target_fraction` 1.0; attempt 2 stays
replaceable only when direct returns a different grid), and order targets empty-slots-first, then smallest
task first (`targets.json` carries a priority column; `direct_arm.py` sorts by attempt, priority, size).
Sample is 50 outputs / 11 direct solves, so this is a direction, not a measurement.

#### Original-4B canary v2 (2026-10-03 06:33 CDT)

`nvarc-original-4b-direct-kgmon-fallback` v2 (r=256 α=32, 1,200 s cap; public mode 8 train items): NVARC
training health and inference verified on the 4-task panel (4/4 queries with candidates), KGMon admission at
fraction 1.0 selected all 4 eligible items, the direct phase ran 8 requests on 5 targets. Every request hit the
24,576 visible cap **at reasoning_effort=low too** (154k tokens in 569 s, 8 streams ≈ 34 tok/s each), so no
parsed answer and acceptance failed on the two answer checks. The Qwen3.8 chat template accepts only xhigh /
medium / low (not "high") and supports `enable_thinking=false`; visible runs now send no-think requests so the
integration check gets parsed answers and exercises the merge. Hidden runs unchanged (xhigh, 98,304).

Same-seed replicate (the stopped "high" run, 33 overlapping requests): only 11/33 answers identical to the
first xhigh run (batched decoding is not deterministic at a fixed seed); 10 vs 6 correct on the overlap. The
18/50 ceiling therefore carries a wide interval; the seed-20261003 replicate running now gives the second draw.

#### Seeded xhigh replicate (GH200, seed base 20261003, 2026-10-03 09:40 CDT)

| run | top-1 | top-2 /50 | fully solved tasks /30 | capped /100 | median completion |
|---|---:|---:|---:|---:|---:|
| xhigh 98k ×2, seed 20260910 | 11 | 18 | 7 | 32 | 83.5k |
| xhigh 98k ×2, seed 20261003 | 14 | 20 | 7 | 34 | 76.9k |

Union of the two runs' solved outputs: 24/50 (intersection 14). Direct prompting at xhigh/98k sits at 18–20/50
on holdout30 per two attempts; additional attempts keep finding new solves (4 attempts → 24), so attempt count
is the lever when time allows. Wall time 10,804 s for 100 requests at c16 on the GH200.

#### Medium effort (GH200, 2026-10-03 10:17 CDT)

`reasoning_effort=medium`, 98k cap, 2 attempts: **1/50 top-2, 0 top-1**, no request capped, median completion
29.7k tokens, 2.94M tokens total (xhigh: 7.8M tokens, 18–20/50). Medium is useless like low (vast arm G: 1/50);
this model only solves ARC-AGI-2 tasks at xhigh, and xhigh needs the full cap. Hidden-run settings stay
xhigh/98,304; the "cheaper attempts" idea is closed.

#### NVARC recipe arms on the clean 93k model (holdout30, 128 training items, GH200)

| arm | top-1 | top-2 /50 | fully solved /30 | empty slots | wall |
|---|---:|---:|---:|---:|---:|
| r=64 α=128 (v13/v18 lineage; `nvarc93k_t16_holdout30`, 2026-09-30) | 9 | 11 | – | 1 | 8,259 s |
| r=256 α=32 (public recipe; `nvarc93k_t16_r256a32_holdout30`, 2026-10-03) | 7 | 13 | 5 | 3+1 | 7,993 s |

Same inference/rescoring settings and clock. The public LoRA settings are not worse on a clean panel (+2/50,
inside the ±2–3 draw noise), with slightly more empty slots (two tasks produced no decoded grid). Next arms:
256 items (r=64 α=128) and train batch 4; the 3090 is replicating the r=64 arm for variance.

3090 replicate of the r=64 α=128 arm (`nvarc_ttt_local3090/nvarc93k_t16_r64a128_holdout30_3090`, same frozen
component, hash-identical weights, 280 W cap): **9/50 top-2, 5 top-1, 2 full tasks, 6 empty slots**, 3.39 h.
NVARC draw noise at this level is ≈ ±2/50 (11 vs 9), so r=256 α=32 at 13/50 is "not worse, possibly better".
3090 timing at 128 items: median task 352 s (mean 406 s, max 1,079 s), training median 106 s; inference and
rescoring are the larger share. An L4 is roughly 1.5–2× slower on this bandwidth-bound decode, which puts the
hidden run near 60 tasks × 600–800 s per GPU ≈ 10–13 h: the public recipe is time-saturated on L4x4, as its
author says.
| 256 items, r=64 α=128 (`nvarc93k_t32_r64a128_holdout30`, 2026-10-03) | 5 | 9 | 3 | 3 | 9,689 s |

256 training items at one epoch gives no gain over 128 (9 vs 11/9), and the wall time grew only 17% because
inference and rescoring dominate. TTT data volume is saturated at this recipe; the next arms vary the inference
views (8 and 32) to find the accuracy-per-hour trade-off on the part of the task that costs the time.

3090 batch-4 arm (`nvarc93k_t16_r64a128_bs4_holdout30_3090`, per-device batch 4, 32 steps/task): **10/50 top-2,
7 top-1** vs 9/50 at batch 1 (same draw noise), total 3.09 h vs 3.39 h (−9%; training 54 vs 62 min), 9.8 GB.
Batch 4 is a free ~9% of task time with no accuracy cost on this panel; the GH200 batch-4 arm gives the second
accuracy draw. Next on the 3090: timing of the 8-view inference arm.

GH200 batch-4 arm (`nvarc93k_t16_r64a128_bs4_holdout30`): **11/50 top-2, 7 top-1, 4 full tasks**, 7,147 s vs
8,259 s at batch 1 (−13%). Batch-4 summary over two draws: 11 and 10 vs 11 and 9 at batch 1, time −13% / −9%.
Caution: empty slots rose (11 vs 1 on the GH200, 9 vs 6 on the 3090), i.e. more test inputs with no decoded
grid; the direct fallback fills those, but it is a sign that some tasks train worse with fewer steps.

GH200 8-view arm (`nvarc93k_t16_v8_holdout30`) **failed**: 15 of 30 groups raised `No available kernel` in
unsloth's Qwen3 decode SDPA (masked GQA, query length 1; the chunked non-16-view batch path carries an
attention mask, and the frozen solver disables math SDPA). Same failure class as the r6 repair of 2026-09-28.
Re-queued as `nvarc93k_t16_v8_mathsdpa_holdout30` with the math fallback kept on (`NVARC_MATH_SDPA=1`); the
32-view arm is running and will be re-run the same way if it fails. The 3090 copy of the 8-view arm runs
without the error (Ampere has a fused kernel for that shape).

#### Confidence-gated progressive TTT (simulation, 2026-10-03 evening; user suggestion)

KGMon top-candidate score vs correctness, pooled over three 128-item runs (140 scored outputs): quintiles from
high to low score are 15/28, 5/28, 5/28, 4/28, 1/28 correct. Simulated policy "stage 1 = 32 items/16 views
(r3, 6/50); escalate to 128 items/16 views (t16, 11/50) unless the stage-1 score ≥ θ": θ=6.7 stops 10/50 at
stage 1 with 11/50 (no loss); θ=4 → 13 stopped, 9/50; θ=1 → 17 stopped, 8/50. Because the 32-item stage
costs ~74% of the 128-item stage (inference dominates), the time saved is ~5% (≤10% with an 8-view stage 1).
"Escalate only on no candidates" never triggers (0 empty slots at 128 items). Conclusion: the gate is accurate
but the cheap stage is not cheap enough; test progressive *inference* (8 views, then more views for
low-confidence items) once the 8-view arms report, and keep using the low-score band for the fallback.

3090 8-view arm (`nvarc93k_t16_v8_holdout30_3090`, 128 items, r=64 α=128, 8 inference views, 8 rescoring):
**9/50 top-2, 7 top-1, 4 full tasks, 14 empty slots**, total 2.22 h vs 3.39 h at 16 views (−35%). Accuracy
unchanged on this draw; empty slots rise (6 → 14), which the direct fallback fills. Combined with batch 4
(−9%) this is roughly −40% of NVARC time: enough to lift the 1,200 s cap pressure on L4 or to hand the direct
phase several hours. GH200 rerun of 8 views (math SDPA) is the second accuracy draw; the 3090 now runs
8 views + batch 4 together.

3090 8 views + batch 4 (`nvarc93k_t16_v8_bs4_holdout30_3090`): **8/50 top-2, 7 top-1, 15 empty**, 2.20 h —
no time saving over 8 views alone (2.22 h) and accuracy in the same 8–10 band. Batch 4 is not worth carrying
once views are reduced; the 8-view setting alone is the time lever (−35%).

3090 zero-shot arm (`nvarc93k_zeroshot_v8_holdout30_3090`, no TTT, 8 views): **3/50 top-2**, 32/50 outputs
with no decoded candidate, only 8 outputs scored and none of the 3 correct ones in a confident band
(score ≥ 6.7: 0). Time 0.59 h (median 52 s/task) vs 2.22 h for 128 items/8 views. A zero-shot first stage
costs ~26% of the full stage and can retire at most ~16% of outputs, so the staged scheme is net slower
unless stage-1 candidates are reused; "no candidates" would escalate 64% of outputs anyway. Closed for the
93k on this panel; GH200 zero-shot arms (8 and 16 views) give the second data point.

GH200 32-view arm (`nvarc93k_t16_v32_holdout30`, 128 items, r=64 α=128, 32 inference views): **10/50 top-2,
5 top-1, 4 full tasks, 4 empty**, 14,276 s (+73% vs 16 views). Views summary on this panel: 8 → 9/50 (3090),
16 → 11/9 (GH200/3090), 32 → 10/50; accuracy is flat from 8 to 32 views while time scales with views, so
8 views is the setting (tomorrow's candidate), pending the GH200 8-view rerun as its second draw.

GH200 8-view rerun with the math fallback (`nvarc93k_t16_v8_mathsdpa_holdout30`): **6/50 top-2, 6 top-1,
15 empty**, 5,242 s (−37% vs 16 views). Two-draw means on this panel: 16 views 10/50 (11, 9), 8 views 7.5/50
(9, 6); empties 1–6 vs 14–15. So 8 views likely costs ~2–3 outputs of 50 on an unconstrained clock, inside
the ±2 noise but in the wrong direction, while freeing ~35% of NVARC time and producing holes the direct
phase fills first. On L4 the 1,200 s cap binds at 16 views (today's run used the full clock), so the hidden-set
cost of 8 views should be smaller than the GH200 measurement. Tomorrow's v4 (8 views + 16 direct streams)
is the test of whether freed time plus direct beats saturated NVARC; its score is one draw either way.

3090 r=256 α=32 + 8 views (`nvarc93k_t16_r256a32_v8_holdout30_3090`): **8/50 top-2, 7 top-1, 15 empty**,
2.43 h. 8-view draws: 9, 6, 8 (mean 7.7/50); 16-view draws: 11, 9, 13 (mean 11). On an unconstrained clock
8 views costs ~3/50. The open question is only whether L4's cap pressure at 16 views (full-clock hidden run)
plus the freed direct time offsets that; v4 is the test. Next 3090 arm: 16 views with merged 8-prompt DFS
batches (`NVARC_INFER_BATCH=8`), the speed lever that keeps every view.

GH200 zero-shot 8-view arm (`nvarc93k_zeroshot_v8_holdout30`): **3/50, 31 empty attempt-1 slots**, 2,122 s —
identical to the 3090 draw. Zero-shot first stage closed: it retires ~nothing and costs a quarter of the full
stage. The 16-view zero-shot arm runs for completeness only.
GH200 zero-shot 16 views (`nvarc93k_zeroshot_v16_holdout30`): **5/50, 31 empty**, 3,521 s. TTT is worth
~6/50 over zero-shot at the same views; zero-shot stays closed as a first stage.

Merged 8-prompt DFS batches (`NVARC_INFER_BATCH=8`, 16 views, r=256): the 3090 arm completed 29/30 tasks and
then went **CUDA out-of-memory on the largest task** (16b78196, 24 GB card; an L4 has the same 24 GB), so the
merge is unsafe on Kaggle without a per-task fallback to 4-prompt batches. The GH200 arm hit `No available
kernel` (queued without the math fallback); re-queued as `..._v16_b8_mathsdpa_holdout30`. Timing of the 29
completed tasks is compared with the unmerged baseline below.
Timing (3090, 29 common tasks): merged-8 batches 2.67 h vs unmerged 3.23 h (**−18%**, median 264 vs 348 s)
with all 16 views kept. Next: size-guarded merge (8-prompt batches only below a grid-cell threshold, 4 above)
so the largest tasks cannot OOM on 24 GB; if it passes all 30 tasks on the 3090 it goes into the 10-05 build.
GH200 r=256 α=32, 16 views, second draw (`..._v16_holdout30_rep2`): **10/50 top-2, 6 top-1, 5 full, 9 empty**,
7,971 s. r=256 draws 13, 10 (mean 11.5) vs r=64 α=128 draws 11, 9 (mean 10): equal within noise; keep r=256
(the public recipe) since it is not worse and matches the submitted notebook.
3090 r=256 α=32, 16 views (`nvarc93k_t16_r256a32_v16_holdout30_3090`): **9/50 top-2, 5 top-1, 5 empty**,
3.31 h. r=256 draws now 13, 10, 9 (mean 10.7) vs r=64 α=128 11, 9 (mean 10): no difference.
GH200 merged 8-prompt batches, 16 views, r=256, math fallback (`..._v16_b8_mathsdpa_holdout30`): **9/50
top-2, 6 top-1, 4 full, 8 empty**, 7,299 s vs ~7,980 s unmerged (−9% on the GH200; −18% on the 3090 where
decode is more bandwidth-bound, so L4 should be nearer the 3090 figure). Accuracy within the r=256 band
(13/10/9). Merging keeps every view; with the size guard it is the time lever for the 10-05 build.
GH200 12 views exact (`nvarc93k_t16_r256a32_v12_holdout30`, r=256): **7/50 top-2, 6 top-1, 11 empty**,
6,851 s. Views ladder on the 93k: 8 → 9/6/8, 12 → 7, 16 → 11/9/13/10/9, 32 → 10. Below 16 views costs
~3/50; above 16 adds nothing. For a NVARC-only clock, 16 views is right; views are cut only to buy time for
the 27B, which is now the primary candidate (see `leaderboard_profile_20261004.md`).
3090 size-guarded merge (`..._v16_b8guard700_holdout30_3090`, 8-prompt batches only below 700 grid cells):
**all 30 tasks, no OOM, 10/50 top-2, 7 top-1, 5 full, 11 empty**, 3.10 h vs 3.31 h unmerged (−7%; the big
tasks that dominate time are the ones left unmerged). Safe on 24 GB; worth ~7% of NVARC time.

#### Low effort × 8 attempts (GH200, 2026-10-04 10:30 CDT)

`reasoning_effort=low`, 32k cap, 8 attempts, c16: 400 requests, 32 capped, **only 63 parsed answers**,
median completion 23.3k tokens, 9.1M tokens, 6,558 s. Attempts 1–2: **1/50 top-2, 0 top-1**. ARC Prize's
22.8% at low does not reproduce with this prompt/parser: most low-effort replies end without a parseable
grid (open question: format, not truncation, since 337 finished with `stop`). Sampling at low effort is
closed as a route; xhigh at the full cap remains the only working setting.
3090 8 views + guarded merge (`..._v8_b8guard700_holdout30_3090`): OOM on 16b78196 (900 cells) after 29/30
tasks despite the guard — at r=256 the margin on 24 GB is too thin; guarded merge is not safe at r=256.

#### Uncapped xhigh (GH200, 245,760-token limit, 2 attempts, 2026-10-04 14:10 CDT)

**24/50 top-2, 15 top-1, 10/30 fully solved tasks**, 0 capped, median completion 83.8k, mean 85.4k, 8.54M
tokens, 13,560 s at c16. Versus the 98k cap (two seeds): 18 and 20/50, 7/30 full tasks, 7.8M tokens.
**+20–33% solves for +9% tokens**; 6 of 33 correct answers needed >98k tokens. The 98k cap was costing about a
quarter of the 27B's solves. Builders now use `direct_max_tokens=245760` (the server context is 262,144);
late launches are still sized to the remaining clock.

#### Uncapped xhigh, 4 more seeds (GH200, seed base 20261004, finished 2026-10-05 02:13 CDT)

200 requests, median 84.6k tokens, 17.1M tokens, 26,376 s at c16. pass@1 **18/50**, pass@2 **24/50** (identical to
the first uncapped run — the 24/50 is now replicated), pass@3 24, pass@4 **29/50**. Union of all 6 uncapped
attempts (2 runs): **33/50**. Majority vote over the 6 attempts as attempt 1/2: top-1 25, top-2 **26/50**.
Reading: more attempts keep adding solves (24 → 29 → 33 oracle), but naive voting recovers only +2 of the +9 —
selection is the gap (limiter 4). A selector that recognises correct minority answers (e.g. a check against the
training pairs, or a judge pass) is worth up to +7 at 6 attempts; on the hidden set the attempt budget decides
whether >2 attempts per task are affordable at all.
