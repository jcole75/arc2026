# ARC-2 holdout 15: turn solver and local 3090 concurrency

Final first-panel results, October 21, 2026. All six generation cohorts stopped
and froze before terminal host scoring completed at 02:38:59 UTC. The scored
panel is already **ARC-AGI-2 evaluation**: 15 tasks and 24 query grids. These are
local held-out results, not an official competition score. First-panel answers
are terminal and will not receive further solver actions.

The board interface has a useful Luna signal. It improves exact queries over
the primary program pass while using 51.1% fewer output tokens. Qwen remains
0/24, including 0/16 on the fixed clean subset; the native strategy needs a
substantive change. More training fits alone did not improve query accuracy.

| Cohort | Exact queries | Complete tasks exact | Pixel accuracy | Turns | Output tokens |
| --- | --- | --- | --- | --- | --- |
| Qwen original 8K program | 0/24 | 0/15 | 12.35% | 84 | 490,843 |
| Qwen revised 8K program | 0/24 | 0/15 | 4.47% | 90 | 433,749 |
| Qwen 16K board | 0/24 | 0/15 | 63.10% | 46 | Unknown; 440,452 known, 587,908 charged bound |
| Luna primary program | 4/24 | 2/15 | 52.81% | 66 | 1,281,551 |
| Luna cumulative program continuation | 4/24 | 2/15 | 62.81% | 102 | Unknown; 1,867,490 known |
| Luna board | 6/24 | 2/15 | 89.96% | 47 | 626,587 |

A complete task requires every query grid in that task to match exactly.
Pixel accuracy is secondary and does not establish a solved task. Output tokens
include reasoning; reasoning is not added again. Luna usage was recovered from
provider metadata into hash-linked sidecars without changing frozen answers or
quality records. Its bridge enforces no 16K cap: 14/47 board turns exceeded
16K output, and the largest reasoning stream was 26,610 tokens.

The fixed board-plus-verified-program top-two policy solves **8/24 queries and
3/15 complete tasks**. It uses both the Luna board cohort and the cumulative
program continuation; its generation cost is therefore incomplete, with a known
floor of 2,494,077 output tokens. The continuation already includes the primary
program pass. Counting that primary pass again would double-count inherited
work. Candidate priorities were frozen before labels; no query-guided selection
or pixel-level answer merging was used.

The fixed secondary panel excludes five tasks with interrupted native calls.
On its ten tasks and sixteen queries, Qwen board is 0/16 with 339,901 measured
output tokens; Luna board is 5/16 with 453,040 tokens. Luna primary and cumulative
program continuation each solve 2/16. No subset wall-time estimate is made.

| Concurrent requests, 32K context each | Total output tokens | Summed batch seconds | Output tokens/s |
| --- | --- | --- | --- |
| 1 | 30,720 | 845.04 | 36.35 |
| 2 | 30,720 | 763.09 | 40.26 |
| 3 | 30,720 | 566.77 | **54.20** |

Three is the best tested setting under the preregistered 5% lower-concurrency
rule. Four slots failed allocation before requests. The sweep used all fifteen
identical full initial prompts, two balanced repetitions and 1,024 generated
tokens per request, with prompt caching disabled. It executed no board actions.
The metric includes prefill, HTTP, scheduling and durable receipt writes; it is
not a decode-only rate or proof of the optimum for every response length.

The final native audit re-executed all 30 accepted board events and verified all
46 request observations against the exact preceding persisted state. Six
legality failures rolled back atomically. Known usage was 440,452 tokens over
37 calls; nine interrupted calls retain 147,456 unknown-usage reservations.
Every native completion and task charge respected the 16,384/65,536 caps.
Legality failures plus two truncated replies used 82,982 known tokens (18.84%).
The staged recovery prototype is synthetic-tested but has no measured quality
gain; it is not sufficient by itself to justify repeating the failed strategy.

The next study fixes the other half of holdout30: fifteen disjoint evaluation
tasks and 26 queries in
`/media/jcole75/8T/arc2026-runs/arc2_board_hybrid_eval15_20261021T024709Z`.
It is running a Luna board control and Luna hybrid, with a revised native
Qwen game/program interface starting behind admission checks. The
hybrid retains game actions while adding an optional shared program verified
only on demonstrations. It can freeze a board and one passing program from a
single generation trajectory. A training pass will not automatically end the
episode. Both Luna cohorts retain their original frozen sources and settings.
The first native hybrid was withdrawn for poor action delivery after six tasks
started: 233,014 known output tokens plus 49,152 tokens in three interrupted
reservations. The original roster/gate were archived, and a label-blind
engineering amendment substitutes a single-action-list native interface with
the same limits and candidate policy. Five synthetic v2 engine/export/seal/score
checks pass; live protocol and full prompt checks precede evaluation generation.
No second-panel query scoring has launched.

Primary receipts:
`BOARD_TERMINAL_HANDOFF_COMPLETE.json`, `HOST_SCORES.json`,
`HOST_COST_COMPARISON.json`, `NATIVE_ACTION_REEXECUTION_FINAL_AUDIT.json`, and
`game_board_20261020_v1/serving_concurrency/FINISHED.json` under
`/media/jcole75/8T/arc2026-runs/arc2_turn_holdout15_20261020T165728Z`.
The terminal receipt pins the score, cost, gate, seal, selected answers and
serving-result hashes. All owned generation/serving/handoff processes exited.
The read-only replay remains at [127.0.0.1:7884](http://127.0.0.1:7884/).

## Earlier checkpoints, recorded before terminal scoring

The following working notes preserve the pre-score chronology and original
admissions. Their present-tense statements describe those earlier checkpoints;
the completed results above supersede their pending or unopened status.

October 20, 2026. Status: **five requests fastest tested for 16K server slots;
six slots failed allocation. Both five-request program cohorts froze with one
training fit each. The four-request cohort was interrupted by host OOM and
withdrawn. The original Luna pass froze seven training fits; its saved-state
continuation finished with ten training fits after 102 cumulative turns. The
user clarified the intended direct board-game interface; its Qwen trial uses
three 32K-context slots. Luna finished all 15 board episodes in 47 logical
turns. Three foreign CUDA overlaps stopped Qwen after five completed answers.
After the user released the GPU, it resumed with three concurrent requests and
finalized all 15 episodes at 01:53 UTC on October 21. Its history, completed
answers and original budget charges are preserved. A clean 32K-slot serving
sweep was waiting for isolated GPU admission at 01:55 UTC.
No query score yet.**

The final native board audit passes: 30 committed events re-execute exactly,
all 46 saved request observations match their preceding state, and six real
illegal batches reproduce their errors without committing. There are 37 known
calls with 440,452 output tokens and nine prior interrupted calls with 147,456
retained reservations (587,908 charged tokens). Fourteen episodes ended by a
model finish; one used host finalization at its task budget. All replies and
task charges respect the 16,384/65,536 caps. Warm wall time summed across phases
is 6,595.25 seconds, excluding admission and loading and including previously
interrupted work. This is separate from the upcoming isolated serving metric.
Rejected legal-action batches used 66,424 known tokens, and truncated replies
used another 16,558 (18.84% combined). Staged error/recovery feedback addresses
that overhead prospectively; no quality or cost improvement has been measured.

This panel is already drawn from **ARC-AGI-2 evaluation**, not an easier ARC-1
or training-task screen. A source check against the local 120-task evaluation
challenge file matches all 15 tasks and 24 query inputs; query solutions remain
unopened. `ARC2_EVAL_PANEL_SOURCE_VERIFIED.json` records that check. A draft
confirmation plan fixes the second half of holdout30 (15 other evaluation tasks,
26 queries), pending a useful current result and frozen settings. It is disjoint
from this workbench panel; no claim is made about other historical experiments.

The active board-game implementation and its limits are described in the
[board-game design](../plans/arc2_board_game_20261020.md). Its output boards are
a different artifact from the earlier verified programs. Practice-board
reproduction is not reported as a shared-program training fit. Four 32K slots
failed allocation; three passed a live synthetic action and usage check.

The completed Luna program continuation adds 36 turns to the original 66.
It has 96 accepted program-edit batches in total, including inherited work;
the final canonical audit validates all 102 turns, journal chains and rollbacks.
All 15 cases are frozen. Its cumulative parent elapsed time is 13,068.17 seconds,
including dispatch, scheduling and idle gaps. Its exact completion-token total
remains unknown because one abandoned actor lacks terminal accounting. Recovered
records show 1,867,490 known output tokens cumulatively. It is a program baseline,
separate from the new board-game trial.

At the 20:54 UTC checkpoint, the complete native results are:

| Native cohort | Training fits | Turns | Generated tokens | Warm cohort seconds | Truncated replies |
| --- | --- | --- | --- | --- | --- |
| Original 6K thought / 2K action, five requests | 1/15 | 84 | 490,843 | 3,924.60 | 20 |
| Revised 4K thought / 4K action, five requests | 1/15 | 90 | 433,749 | 3,481.93 | 2 |

The passing task differs between these cohorts. The revised split improves
action delivery and reduces measured generation, but its unchanged training-fit
count does not establish a quality improvement. Both complete native journal
audits pass, usage is fully known, and their owned servers have stopped.

The complete six-turn Luna pass froze all 15 cases with 7 full training fits
after 66 logical turns. Sixty-two batches were accepted as program edits. Four
invalid batches consumed their turns and preserved the prior semantic state.
Parent elapsed time was 5,618.18 seconds, including dispatch and scheduling;
this is not a pure inference measurement. Local provider metadata later recovered
1,281,551 output tokens for the complete primary pass. All selected programs have
training-only generality audits; direction and row-heuristic ambiguities remain
explicit for narrower programs. These audits did not change any selection or
return extra feedback to an actor.

`TOP2_POLICY_PREREGISTRATION.json` fixes separate native and mixed cohort
priorities before labels. The optional top-two report keeps at most two distinct
training-passing program hashes per task. It reports any-of-two exact matches
and the first attempt's pixel accuracy without merging predictions. Individual
cohort scores and their full generation costs remain separately visible.

The user also requested GPT-6 Luna at max effort as stand-ins for Qwen.
`luna6_max_external_v1` is a separate, training-only study on the same panel.
Each logical turn uses a fresh agent that receives the complete evidence and
current persisted program, ledger and feedback. It returns one action batch;
the parent executes that batch through the same isolated verifier. At most
three such agents run together. Neither Qwen candidates nor past reasoning
are transferred into those prompts.

The external agent interface does not expose completion-token usage or enforce
the native generation cap. Original bridge and frozen-cohort usage therefore
remain **null/unknown**. The later metadata-only recovery is admitted in
`ACTOR_USAGE_RECOVERY_ADMISSION.json`, with quality-hash-matched sidecars pinned
in the still-closed query gate. It reconciles unique provider responses against
turn totals and excludes infrastructure actors and later audit turns. Output
already includes reasoning, which is never added a second time. Missing terminal
accounting keeps exact totals and efficiency unknown.

The board cohort used 626,587 recovered output tokens in 47 logical turns,
51.1% fewer than the primary program cohort. This is a cost result; held-out
accuracy is still unopened. Fourteen board turns exceeded 16K output tokens,
so Luna cannot establish an 8K or 16K hard-cap claim. Its logical turns, prompt
bytes, action bytes, program delivery, training trajectory and parent-observed
elapsed time are recorded separately. After scoring, a separate terminal
quality/cost join validates the sidecars, bridges and snapshots against the
sealed study while preserving the original frozen records and host scores.
`NATIVE_METERED_SUBSET_ANALYSIS_PLAN.json` fixes a secondary common subset of ten
tasks and 16 queries, excluding the five tasks whose native calls were
interrupted. This selection uses infrastructure records before any query labels
are opened. Every cohort uses the same subset; missing costs stay unknown and
there is no subset wall-time estimate. The original 15-task/24-query panel
remains the primary quality result.

The user selected the first 15 tasks in
`data/arc2_holdout30_task_ids.json`, in its existing order. The panel contains
24 query grids. Each selected task was checked for exact equality between the
official evaluation challenge file and the packaged holdout challenges.
Query solutions remain unopened.

Run artifacts:

`/media/jcole75/8T/arc2026-runs/arc2_turn_holdout15_20261020T165728Z`

The run directory contains the panel, source hashes, immutable runtime snapshot,
plan, process identities, launch commands, and live logs. `RESEARCH_STATE.json`
records the latest checkpoint; `/tmp/arc2_workbench_holdout15_current.json`
identifies the current owned server. Check live process state before acting on
any saved PID.

## Frozen protocol

Use existing Qwen3.8-27B UD-Q4_K_XL GGUF weights, llama.cpp, q8 K/V, MTP-2,
xhigh thinking, temperature 0.6 and the existing 280 W power cap. Four server
slots share a total 65,536-token context, giving 16,384 tokens per slot. The
initial sweep measures request concurrency 1, 2, 4 and 3, in that order, on all
15 identical first-turn prompts. Each serving-only request generates 1,024
tokens; its truncated thought is archived and no action is executed. A short
warmup precedes timing. Full prompt counts, native timings, busy-slot telemetry,
VRAM, temperature and end-to-end latency are retained.

Rank complete settings by aggregate generation tokens per second. If settings
are within 5 percent of the fastest rate, prefer lower concurrency for lower
latency. Run the chosen setting and highest remaining setting through the full
15-task solver independently, with matched seeds and budgets:

| Setting | Value |
| --- | --- |
| Generation per logical turn, including thought and actions | At most 8,192 tokens |
| Generation per task, including rejected replies | At most 32,768 tokens |
| Turns per task | At most six |
| Complete evidence and current workspace prompt | At most 8,192 tokens |
| Board representation | Lossless digit rows with explicit shape |
| Action response | Full typed JSON schema, then host validation |
| Selection | First active program passing every training pair; otherwise abstain |

Each task owns an independent locked journal. Only demonstrations are executed
during generation. Query inputs are prompt-only, and prior reasoning is not
replayed. Native code executes in the existing Bubblewrap isolation. The
generation runner has no solution-file reader. Both complete cohorts must be
frozen and a hash-checked study seal written before the separate host scorer
can open query labels. Serving throughput, training fits, local query results
and external competition results are separate measurements.

## Implementation and current state

The workbench now supports `rows-v1` prompt encoding without changing raw
journal evidence, and resume checks that encoding. The concurrent cohort runner
archives each turn and distinguishes missing usage from returned usage. Model
unavailability retains the token reservation and produces an infrastructure
failure rather than a false completed task. The full-cohort controller advances
only from a successful serving sweep and requires every task in each cohort.

The initial model load spent most of its time in page faults through the
external FUSE volume. Before any model generation began, the owned server was
stopped and restarted with `--load-mode none` for streamed weight uploads.
`MODEL_LOAD_RETRY.json` retains both the reason and original launch. Loading is
outside measured inference timing. No unrelated process was stopped, no model
was downloaded, and the GPU power setting was unchanged.

Validation: 29 focused mechanism tests passed; the cohort-only check also passed
after the latest accounting change. Ruff and whitespace checks passed. Tests
are mechanism evidence, separate from the pending holdout measurements.

Update this report after actual timing and complete, sealed host scoring.

## Cold-load staging update

The streamed load and a cache copy were competing for reads from the same
external HDD. Before any timed request, the still-loading owned model process
was stopped so a single sequential copy could finish. The copy stages the same
GGUF under `/home/jcole75/models/arc2-workbench-gguf-cache/`, computes SHA-256
while reading the source, and rereads the NVMe target to verify identical bytes.
The pre-copy capacity check reserved more than 200 GiB free after completion.
The locked launcher waits for that verification receipt before starting the
model from NVMe. No incomplete transfer is eligible for serving.

The initial four-slot sweep is a starting point. Full solver admission is held
for a capacity review after that sweep: if observed VRAM and scaling permit
more slots at the same 16K context per slot, extend the serving sweep before
selecting the two full solver configurations. This decision uses serving data
only. Runtime source, panel, seeds, action interface and solver token budgets
stay fixed throughout the comparison.

## Verified staging and excluded first timings

The 17,923,394,624-byte NVMe copy passed source-stream and target-reread SHA-256
verification. The source file's recorded modification time also remained
unchanged. The NVMe server started at 17:49:10 UTC and was observed healthy by
17:49:36 UTC. It exposed four 16,384-token slots; the compute process used about
21,430 MiB on the initial serving requests.

The 15-task single-request serving cohort completed in 359.75 seconds, returning
15,360 tokens (42.70 tokens/second including prefill). **This rate is excluded
from configuration selection.** A separate Claude task launched Humming CUDA
microbenchmarks during that cohort and the partially completed two-request
cohort. The independent process sampler captured 102 overlap samples before
the owned experiment was stopped. All completed records remain archived, and
unreturned in-flight usage is unknown. No full solver cohort had started.

`SWEEP_INVALIDATED_BY_GPU_OVERLAP.json` records that exclusion. The user explicitly
chose to wait for the other job. A clean retry waits for a 120-second idle GPU
window, observes CUDA process ownership throughout timing, and stops only its
own processes if another GPU workload appears. Transient observation failures
are retried without stopping work; incomplete isolation evidence is flagged
for review instead of being claimed clean.

The exact prompt-only capacity preflight retained all demonstrations and query
inputs. With redundant predicted grids removed, a 6,047-character synthetic
program and six ledger entries required 8,077 tokens on the largest initial
prompt, 7,615 on another large task, and 5,353 on a typical task. These are token
fixtures, not model-generated solutions or quality evidence. They show that
the 8K prompt limit has little room on the largest task and must be monitored
during the real solver runs.

The frozen benchmark source, current working source, and archived source
snapshot were checked against the preregistered hashes and all match. Query
solutions remain unopened.

## Accepted clean serving sweep

All 60 requests completed, each returning exactly 1,024 tokens with the expected
model identity and exact prompt count. The ownership monitor retained 548 samples,
with no foreign CUDA process and no observation errors. The four-slot server
reported 16,384 tokens per slot, including observations with all four slots busy.

| Concurrent requests | Complete prompts | End-to-end seconds | Aggregate tokens/second |
| --- | --- | --- | --- |
| 1 | 15/15 | 342.30 | 44.87 |
| 2 | 15/15 | 321.32 | 47.80 |
| 3 | 15/15 | 247.40 | 62.09 |
| 4 | 15/15 | 194.06 | 79.15 |

Four requests are 76.4 percent faster than one on this fixed serving workload.
These rates include prompt processing and caller overhead; they do not measure
ARC solves. Total GPU memory peaked at 22,623 MiB and temperature at 71 C.
The compute process used about 21,440 MiB with four active requests.

The measured increase and 2,190 MiB free before shutdown admitted a bounded
five-slot trial with 81,920 total context tokens. It keeps the same 16K per slot,
weights, q8 cache, MTP-2, prompts, seeds, decode length and power cap. The completed
owned four-slot server was stopped; unrelated processes were preserved. The
new phase waits for the same 120-second quiet window before loading.
`P5_CAPACITY_ADMISSION.json` records that decision. A speculation-off control
was preregistered for poor parallel scaling; its trigger was not reached.

The five-slot follow-up completed all 15 requests in 164.93 seconds, returning
15,360 tokens at **93.13 tokens/second**. This is 17.7 percent faster than four
requests and 2.08 times the single-request baseline. The process monitor reported
no foreign CUDA process or observation error. Five slots were observed busy
together; peak total GPU memory was 23,524 MiB and temperature 69 C. The model
process reached about 22,560 MiB.

Six slots with 98,304 total context tokens exited cleanly during CUDA compute
buffer allocation: a 504,398,464-byte allocation could not be satisfied. No
serving prompt was generated for that setting. The GPU remained available and
healthy after exit. Cache precision, GPU offload, weights, power cap and context
per slot were preserved. `P6_CAPACITY_REJECTED.json` retains the capacity result.

**Five is the best tested request concurrency for this configuration.** The
strongest two settings, five and four, were admitted to complete 15-task solver
cohorts. The sequence waits for exclusive GPU access before each server, records
ownership throughout generation, requires all tasks and usage receipts, and
stops the owned server after each completed cohort. Query solutions remain
unopened until both complete cohorts and the pre-score audit are frozen.

## Restart bookkeeping amendment before full generation

A source audit found that an incomplete cohort receipt prevented an explicit
rerun from resuming its unfinished task journals. The cohort wrapper now archives
the incomplete receipt, preserves its recorded runtime, and resumes the existing
journals and conservative token charges. Durable resume accounting also survives
an interruption after that archival. A regression fixture covers a connection
failure, a second interruption during restart, and a successful continued task:
the unknown 8,192-token reservation remains charged alongside 80 returned tokens.
Both cohort tests and lint passed.

Only `cohort.py` changed. All prompt, adapter, action, verifier and serving code
remained byte-identical. `RUNTIME_V2_AMENDMENT.json` and `runtime_snapshot_v2`
freeze that change before the first holdout solver call. Both full solver
settings use this same version and the original budgets, panel and seeds.

## Live baseline evidence and action-budget control

The baseline remains unchanged and will complete all 15 tasks. At the 19:05 UTC
checkpoint, five tasks had frozen and ten had started. One frozen program passed
all demonstrations after a real semantic repair across five turns; the other
four completed tasks abstained. Two near misses reached 2/3 training pairs but
did not achieve a full fit. These are training results, not query scores.

The sampled truncated replies contained the native forced-thinking closure and
incomplete action/code payloads. The 6,144-token thought allowance was honored,
but the remaining approximately 2K tokens were insufficient for those programs.
Completed request audits also matched native generation counts and exact prompt
counts, with no turn exceeding its requested generation cap. Accepted memory
actions and accepted executable programs are counted separately.

This delivery failure motivated a controlled change: **4,096 thought tokens and
4,096 action tokens within the same 8,192-token turn**. Task generation remains
capped at 32,768, with six turns maximum. Panel, task order, seeds, complete
evidence, schema, verifier, selection, weights, MTP, cache precision and context
remain matched. Short final turns split their remaining allowance proportionally.

`runtime_v3_stage` contains a separate runnable package; the live v2 workspace
source stayed byte-identical. Only the adapter's configurable action fraction
and the cohort wrapper's argument/provenance changed. Forty-two focused tests
passed against that explicitly selected package, including the original state
and sandbox checks plus the new split and resume-policy tests. Lint passed.
The v3 package and `runtime_snapshot_v3` are hash-frozen before ARC generation.

The admitted cohort list is now:

1. Complete the original v2 baseline at concurrency five.
2. Run the 4K/4K split on all 15 tasks at concurrency five.
3. Run the same split independently on all 15 at concurrency four.

The previously queued v2 concurrency-four cohort was canceled before any of its
generation began. Only its waiting coordinator was held; the running baseline
client and model continue. `FULL_COHORT_ADMISSION_V3.json` records the amendment,
and the replacement sequence waits for that same live baseline phase before
advancing. All three intended cohorts must finish, pass ownership/usage audits,
and freeze before the study is sealed and host query scoring begins.

The first frozen program also passed training-only role renaming, horizontal
reflection and horizontal padding checks. The padding fixture was corrected to
infer each demonstration's own background; its original fixed-color fixture is
archived as invalid. Period-six anchoring, color-frequency role assumptions and
the created output color remain explicit generalization assumptions. No query
input was executed in those checks and no selection changed.

The clean retry passed its 120-second idle gate and started a fresh four-slot
server at 18:06:29 UTC. Its benchmark runs under `throughput_p4_clean1`, with
independent CUDA process observations in `CLEAN1_COMPUTE_ISOLATION.jsonl`.
Do not combine its measurements with the excluded first attempt.

## External actors and the global query gate

`standalone/arc2_external_actor.py` exports a checksummed pending prompt, accepts
one strictly validated action batch, and commits it through the Workbench's
atomic batch/verifier. It uses an external event type and a separate logical
turn allowance. The native charged-token meter remains unused; actor usage
stays unknown. Stale submissions, altered training evidence, changed workspace
state, duplicate submissions, and recovery after commit are checked explicitly.

`standalone/arc2_external_study.py` records dispatch identities, freezes each
episode's first active training pass, resumes the parent after an interrupted
receipt write, and requires all 15 tasks for a complete cohort. At the 19:36 UTC
checkpoint, one Luna case had improved from 1/3 to 3/3 exact demonstrations in
two fresh-agent turns. That program also passed foreground-color renaming and
horizontal/vertical reflection on demonstrations only. Other episodes remained
in progress. This is evidence of a stateful repair, not query correctness.

The external bridge, study wrapper and mixed-usage scorer passed 23 synthetic
mechanism tests. Native-generation source remains unchanged. The global query
gate now includes this external study as well as the three admitted native
cohorts. All must freeze before scoring; no query labels or query execution are
available to the actors.

`CONDITIONAL_16K_CONTROL_PLAN.json` preregisters an additional control if fewer
than five of the 15 tasks achieve a full training fit in the best completed 8K
cohort. It proposes 12K thought plus a 4K action reserve, at most four turns and
64K generated tokens per task, with 32K server slots and a 16K prompt allowance.
Capacity is not yet tested and that cohort has not been admitted or launched.
The capacity controller will measure feasible concurrency for those larger
slots; the original five-request result does not transfer automatically.
Its larger task budget requires separate quality, token-use and wall-time comparisons.

The external bridge, auditing, parent workflow and mixed-usage scorer now pass
54 focused synthetic tests, including a separate continuation that preserves
the original cohort, reuses its program and ledger, counts inherited turns, and
records token usage as unknown. If the complete six-turn Luna pass has fewer
than ten training fits, the preregistered continuation can extend exhausted
cases to at most twelve cumulative logical turns.

The Luna continuation was admitted after the complete primary pass achieved
7/15 training fits. `luna6_max_continuation12_v1` preserves all 66 earlier turns,
keeps the seven passing cases frozen, and resumes the eight exhausted cases
from their saved programs, ledger and verifier feedback. Its copied actor rules
explicitly remind agents of the existing 24-entry ledger capacity. No new
evidence or action was added. Additional time and turns are reported separately
from inherited work. The original six-turn cohort remains unchanged.

The continuation reached 10/15 training fits: one earlier 3/4 fit became 4/4
after one extra turn, and an earlier 2/3 fit became 3/3 after two extra turns.
Another 2/3 fit became 3/3 after three extra turns; its selected program also
passes training-only palette and horizontal/vertical reflection checks.
The 75-turn checkpoint passes canonical observation, receipt, journal-chain and
rollback audits. These gains use additional turns; external token usage remains
unknown, and query generalization has not yet been measured.

A fresh protocol review led to stricter guards before continuation: a prepared
turn carries its allowance, policy-file changes cannot bypass journaled limits,
and full observations are checked against canonical training feedback. The
audit now verifies continuation source receipts and the inherited journal tip,
including a regression that forges an internally valid replacement history.
The strengthened audit also passed the actual complete 66-turn primary history.
All 84 workspace checks and 17 separate controller checks passed.

Only the conditional native 16K decision remains pending in the global query
gate. No query labels or query execution have been opened.
