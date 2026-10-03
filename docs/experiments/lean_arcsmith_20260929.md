# Lean ARCsmith loop — build and first results (2026-09-29)

This is plan item 2 in `docs/PLAN_FINAL_MONTH_20260929.md`. The code is in
`standalone/lean_arcsmith/`:

- `lean_solver.py` is the loop.
- `sandbox.py` runs programs label-free: rlimit, subprocess, timeout.
- `score.py` is the output-weighted scorer. It runs on the workstation, and
  holdout solutions never go to the GH200.

## Loop

1. **Prompt:** ChatML with the grids as digit rows and "write
   `transform(grid)`", sent to vLLM `/v1/completions`. Each round-0 request
   takes `n` samples over a shared prefix.
2. **Thinking budget:** `--think-tokens`, default 8192. If a sample hits the
   budget while still inside `<think>`, the loop appends a forced-answer
   suffix (`</think>` and an open python block) and continues for
   `--answer-tokens`, default 3072.
3. **Sandbox:** each program runs on the train and test inputs. A program is
   **passing** if it reproduces every train output exactly.
4. **Feedback:** up to `--rounds` repair rounds. Each round sends the
   `--repair-width` best failing programs back with a feedback turn showing
   mismatch grids for up to two failing examples. Past reasoning is not
   replayed, and there are no file tools and no compaction.
5. **Answers:** the task stops at `--stop-after` passing programs or at its
   time box. Test outputs of passing programs are voted, and the top two
   become the attempts.

## GH200 setup

- vLLM v0.27.1 Docker image, container `lean-q27`, port 8042.
- Model: unsloth Qwen3.8-27B NVFP4.
- MTP2, 60 GiB KV cache, `max-num-seqs` 64, 64k context.
- The 27B direct-solve training job was stopped at the user's request
  (2026-09-29).

## Smoke test: 8 random ARC-AGI-2 training tasks (seed 1), 6 samples

| Run | Budget | Correct outputs | Train-passing correct | Output tokens | Wall time |
|---|---|---:|---:|---:|---:|
| smoke1 | 16k tokens, no forced answer | 3/8 | 3/3 | 718k | 392 s |
| smoke2 | 8k think + 3k forced answer, 2 feedback rounds | **5/8** | **5/5** | 616k (77k/task) | 407 s |

- In smoke1, 38 of 48 samples hit the length limit inside `<think>` and
  produced no code. The forced answer fixes this.
- Easy tasks exit at 36 s and 7k tokens. Two of the smoke2 solves came from
  feedback rounds.
- GH200 aggregate generation was about 2,360 tok/s at 47 running requests.
  The OpenCode agent peaked at about 870 tok/s on this GPU.

## Holdout30 benchmark — the lean loop fails the gate

Run `h30_q27_s6`: 6 samples, 8k think + 3k forced answer, 2 feedback rounds,
16 tasks in flight. Predictions are in
`/media/jcole75/8T/arc2026-runs/lean_arcsmith/h30_q27_s6`.

| Metric | Lean loop | ARCsmith agent (R56 base) |
|---|---:|---:|
| Correct top-2 | **1/50** | 9/50 |
| Outputs from train-passing programs | 6 (1 correct) | 25 (9 correct) |
| Wall time | 2,019 s (all tasks finished) | 3,582 s |
| Output tokens per task (median) | ~120k | ~500k |

- Only 3 of 30 tasks produced a train-passing program.
- The 5/8 on training tasks did not transfer, because ARC-AGI-2 eval tasks are
  far harder.
- The agent's long exploration, which runs code to inspect grids, appears to
  be where the solving happens. Tokens cut from the agent are not free.

## Complementarity on holdout30

Computed on the workstation from saved predictions.

| Source | Correct | Overlap with ARCsmith | Union with ARCsmith |
|---|---:|---:|---:|
| NVARC93k, 32/16/8 (clean: continuation excluded holdout30) | 6 | 1 | **14** |
| Original 4B NVARC, 32/16/8 (**contaminated**: trained with the holdout30 tasks) | 12 | 1 | 20 |
| DRM1280 | 10 | 2 | 17 |
| T5Gemma2 1B | 8 | 1 | 16 |

ARCsmith base solved these outputs: 247ef758.0, 332f06d7.0, 4a21e3da.0/1,
581f7754.1, 62593bfd.0/1 and 9385bd28.0/1.

**Consequences:**

- The original 4B's 12/50 is not a valid comparison: its training included
  the holdout30 tasks (user correction, 2026-09-29). The only clean
  93k-vs-original comparison is the public leaderboard, where both land around
  29–32, within rerun noise.
- Against the clean 93k primary, ARCsmith adds 8 outputs (6 → 14) with an
  overlap of 1.
- The ARCsmith *agent* is strongly complementary to NVARC. Fitting it on L4 is
  the goal; replacing it with the lean loop is not.

Note from R56: 25 of that run's 50 outputs came from programs that passed the
train pairs, but only 9 of those were correct. Passing the train pairs is not
high precision on this panel, so the merge policy has to be measured, not
assumed.

## Kaggle 4x L4 measurement (private visible runs, `jcole75/lean-arcsmith-l4x4`)

- **v1:** ran out of GPU memory at runtime with `gpu_mem` 0.92 and
  `max_batched_tokens` 16384. The 0.88 / 8192 settings work.
- **v2:** scored 0/172, because every request exceeded the solver's 900 s HTTP
  timeout. The default is now 7200 s. The 28k-thinking GH200 variant failed
  the same way and was killed. The server-side numbers are still valid:
  - Startup: wheel install 115 s, then server ready after another 575 s, so
    690 s total.
  - 27B NVFP4 on TP4 with MTP2, at 59–64 running requests: generation is
    **p50 ~720 tok/s and p90 ~800 tok/s**. Mean MTP acceptance length is 2.8.
  - The agent reached about 360–420 tok/s at c16. The same GPUs roughly
    double aggregate throughput at high concurrency, and the L4/GH200 ratio
    becomes about 3.3x (GH200 was ~2,360 tok/s at 47 requests).
  - For the agent this is an available lever: raise concurrency, bounded by
    KV capacity for long contexts.

## ARCsmith agent with Qwen3.6-35B-A3B (FP8), holdout30

This is the exact R56 harness with only the server swapped. The runner is
`standalone/lean_arcsmith/run_arcsmith_arm.py --preset a3b-fp8`, and output is
in `/lambda/nfs/east-3/arc2026-drm/runs/arcsmith_a3b_fp8_h30_v1`.

| Model in agent | Correct top-2 | Charged s | Server ready | Completion tokens |
|---|---:|---:|---:|---:|
| Qwen3.8-27B NVFP4 (R56 base) | 9/50 | 3,582 | ~290 s | n/a |
| Qwen3.6-35B-A3B FP8, MTP2 | **4/50** | 3,629 | 207 s | 6.98M (6.40M reasoning) |

- A3B hits: 16de56c4.1 (new, not solved by 27B), 247ef758.0, 4a21e3da.1 and
  581f7754.1. The union with 27B is 10/50.
- At c15 the GH200 is limited by agent latency, so A3B's decode-speed
  advantage isn't exercised. It is not a drop-in replacement at equal
  concurrency and time.

**Queued next:** 27B at c15 (an R56 replication, to measure noise), then 27B
at c30. The question is whether higher concurrency raises correct outputs per
hour, which matters most on L4.

## ARCsmith 27B base on holdout30: full history

Source: the research dashboard's `/api/rlvr-summary`, on port 8792. All runs
are 1 h charged at c15 on GH200.

| Run | Correct top-2 |
|---|---:|
| R72 fresh base | **12/50** |
| R69 fresh base | 11/50 |
| R53 base | 10/50 |
| R56 base | 9/50 (reused as control in R57–R59) |

- The planning baseline is **about 10.5/50 per GH200-hour**, with a
  run-to-run spread of about ±1.5.
- No RL, ThinkingCap, prompt-board or second-answer variant beat the fresh
  base.
- The earlier 17–18/43 results were on the separate, exposed public30 panel
  (9 tasks overlap with holdout30).

## Metric: written rule vs observed scores (unresolved)

**Written rule** (competition Evaluation page): each test output scores 0 or 1,
and the final score is divided by the total number of test outputs. That is
per-output scoring.

**Observed:** all 93 distinct nonzero scores from the user's 172 submissions
are exact multiples of 1/720 = 0.1389%. A random two-decimal score fits about
7% of the time.

- Per-output scoring fits only with 720 or 1,440 hidden outputs. That is
  implausible for 120 tasks with 1–3 tests each; public eval has 172 outputs,
  which would give a step of about 0.59%.
- Per-task scoring over 120 tasks fits exactly (1/120 × 1/6).
- The implemented scorer appears to behave per task, but this is unresolved.
  Report both metrics. `score.py` prints task-macro alongside output counts.

Holdout30 per task (30 tasks):

| Source | Task-macro |
|---|---:|
| NVARC93k | 10.6% |
| ARCsmith 27B | 16.7% |
| DRM1280 | 18.3% |
| A3B | 6.7% |
| Lean loop | 3.3% |
| 93k ∪ ARCsmith | 25.6% |
| DRM ∪ ARCsmith | 31.7% |

**Scheduling implication, if the scorer is per task:** multi-test-first
ordering was optimized for output weighting. Under per-task scoring, a
single-test task is worth as much as a three-test task and is cheaper to
finish. Prefer ordering changes that improve both metrics.

## 27B agent: fresh replicate and cross-run union (holdout30)

- **2026-09-29 replicate at c15** (`arcsmith_q27_c15_h30_v1`): 11/50 outputs,
  task-macro 5.5/30 (18.3%), in 3,592 s. Server ready in 134 s. Completion
  tokens were 2.48M, of which 2.30M were reasoning.
- **Across 8 base runs** (R53, R56–R59, R69, R72 and this replicate), each
  single run scores 5.0–6.0/30 task-macro.
- **Best-of-runs per task is 12.0/30 (40%)**, and 13 distinct tasks were
  solved at least once. Much of the agent's miss rate is run-to-run
  randomness, not inability.
- **Implication:** diversity through restarts and independent attempts has
  large headroom. It needs a selection signal better than train-pair
  verification alone, because 21–26 outputs per run are train-verified but
  only 9–12 are correct.

## Is holdout30 harder? (uncapped full-120 run, 2026-09-07/08)

Source: `eval_out/opencode_rlm_public_eval120_uncapped_20260907/LIVE_STATUS.json`,
27B agent at c15, stopped by the user at 117/120 tasks.

| Subset | Task-macro |
|---|---:|
| Holdout30 tasks | **38.3%** (11.5/30) |
| Other 90 public-eval tasks | **48.9%** (44/90) |

- The holdout/non-holdout split is irrelevant for the base Qwen3.8-27B
  (user, 2026-09-29): it was never trained on either set, so exposure does not
  apply. The 38% vs 49% gap is within sampling noise for 30 tasks (SE about
  ±9 points).
- On the same holdout30 tasks, the 27B agent scores about 18% with a 1-hour
  GH200 budget (about 2 min per task at c15) versus 38% uncapped (median
  ~34 min per task). Best-of-8 one-hour runs reach 40%.
- Accuracy is compute-limited, not capability-limited. The deployment question
  is how much agent time per task fits beside NVARC on L4, and which tasks get
  it.

## 27B agent concurrency on GH200 (holdout30, 1 h charged)

| Concurrency | Outputs | Task-macro | Completion tokens | Server ready |
|---|---:|---:|---:|---:|
| c15 (replicate) | 11/50 | 5.5/30 (18.3%) | 2.48M | 134 s |
| c30 | 5/50 | 3.5/30 (11.7%) | 1.72M | 221 s |

- c30 hits: 16de56c4.0/1, 247ef758.0, 53fb4810.0 and 8f215267.0. Two of these
  tasks (53fb4810 and 8f215267) are not in the c15 hits.
- With 30 tasks all in flight under a 1 h clock, more work is unfinished at the
  cutoff and discarded. Token accounting counts completed requests only. This
  penalizes high concurrency more than a 12 h, 120-task run would.
- **Conclusion for GH200:** no evidence that more than c15 helps. The L4
  high-concurrency probe (`jcole75/arcsmith-l4x4-h30-probe`: c48, 2 h,
  holdout30) is the relevant test, since the L4s are throughput-limited where
  the GH200 is not.

## Kaggle 4x L4 ARCsmith probe: c48, holdout30 visible, 2 h clock

Notebook: `jcole75/arcsmith-l4x4-h30-probe`, built by
`scripts/create_arcsmith_l4_h30_concurrency_probe.py`. It is the production
ARCsmith notebook with a holdout30 visible panel and c48 / max-num-seqs 48.
Output is in `/media/jcole75/8T/arc2026-runs/lean_arcsmith/arcsmith_probe_c48`.

- **Timings:** server ready 546 s after launch. The runner ran 4,832 s of its
  6,342 s budget, and total elapsed was 5,629 s.
- **Result:** 1/50 outputs. 1 task completed and 29 were censored by the
  deadline. The first returned task (36a08778, at 3,939 s) still had stub
  code.
- **Tokens:** usage for interrupted generations isn't recorded, and the vLLM
  log wasn't archived, so throughput is unmeasured.
- **Why:** all 30 tasks ran at once on L4. At about 700 tok/s total, each agent
  got roughly 110k tokens in 80 min, about what the agent spends before writing
  code. Under a fixed clock, high concurrency spreads tokens too thin.
- **Conclusion:** high L4 concurrency doesn't help the agent. Use moderate
  concurrency (about 8–16) so tasks finish, and spend the time on the tasks
  most likely to pay off.

## 27B agent time curve: 3 h at c15 on GH200 (holdout30)

Run `arcsmith_q27_c15_3h_h30_v1`. Server ready in 122 s. It used 6.56M
completion tokens and 24.2M prompt tokens.

Correct outputs out of 50 over time:

| Minutes | 20 | 33 | 38 | 58 | 73 | 78 | 93 | 180 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Outputs | 3 | 6 | 8 | 10 | 11 | 14 | 16 | 16 |

- **Final:** 16/50 outputs, task-macro 10.0/30 (33.3%).
- **Shape:** the curve rises steadily to about 90 min, then plateaus. At c15
  the remaining tasks are the hard ones, and extra time on them didn't help
  here.
- **For allocation:** most of the value comes in the first ~1.5 GH200-hours per
  30 tasks, which is 3–6 L4x4-hours per 30 tasks at 27B speed.

## A3B FP8 on Kaggle 4x L4, production ARCsmith harness (holdout30, c16)

Notebook: `jcole75/arcsmith-l4x4-h30-a3b-fp8`. The model is the Kaggle dataset
`nareshmeena07/qwen36-35b-a3b-fp8` (official-style FP8 with MTP weights), run
with MTP2 and TP4.

- **Result:** 0/50. Only 2/50 outputs had any solver source written, and 1
  was train-verified. Elapsed was 5,259 s and server startup 611 s. Tasks
  ended after 650–3,541 s each.
- **Cause:** a harness mismatch, not speed.
  - A3B calls an unavailable `Read` tool, then explores with bash.
  - The production flags (`--max-unmodified-solver-steps 10`,
    `--solver-tool-first`, tool parser `qwen3_coder`) end the solver stage
    before any code exists.
  - On GH200 the RLVR harness (`qwen3_xml`, different policy) let A3B write
    solvers.
- **Throughput:** the vLLM server log isn't archived, so L4 throughput is
  still unmeasured.
- **The AWQ probe** (`jcole75/arcsmith-l4x4-h30-a3b-awq`, same harness) is
  expected to fail the same way. Auto-push was stopped, and the user was asked
  to cancel the queued run.

## A3B FP8 on GH200, full 120 public-eval tasks, c32, 6 h cap

Run: `/lambda/nfs/east-3/arc2026-drm/runs/arcsmith_a3b_fp8_full120_c32_v1`,
using the R56 RLVR harness with MTP2. Server ready in 170 s. The harness
raised a finalize TimeoutError at the cap, so the scores come from the 5-min
live curve (`~/lean_arcsmith/a3b_full120_curve.log`).

| Elapsed | Outputs /172 | Task-macro /120 |
|---|---:|---:|
| 0.9 h | 6 | 3.0 |
| 1.5 h | 11 | 5.5 |
| 2.5 h | 15 | 8.5 |
| 3.5 h | 18 | 11.0 |
| 5.0 h | 20 | 13.0 |
| 5.9 h | 21 | **14.0 (11.7%)** |

- **Comparison:** 27B uncapped at c15 reached 40/120 at 5.33 h and 51.5/120
  at 7.72 h. A3B is about 3x weaker per GH200-hour on the full set,
  consistent with holdout30 (4/50 vs 9–12/50).
- **Conclusion:** A3B is not competitive as an ARCsmith model without
  substantial improvement. Its L4 speed advantage cannot plausibly make up a
  3x quality gap, and it also needs harness adaptation (see the L4 probe
  above).
