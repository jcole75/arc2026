# ARC 2 stateful solver handoff

Snapshot: **October 21, 2026, 8:53 PM America/Chicago** / **October 22, 2026, 01:53 UTC**. Repository: `/home/jcole75/arc2026`.

The stateful solver is implemented and has useful Luna results. A completed matched ARC-AGI-2 evaluation comparison produced **5/19 exact queries and 4/15 whole tasks with executable macros**, versus **1/19 queries and no whole tasks with the row editor**. The newer public-memory run has **six full training fits and five finished games**, but has not been query-scored. A useful Qwen solver under the enforced 16K response ceiling and good overall token efficiency are still unproven.

This handoff covers the design, completed experiments, current runs, source candidates, and continuation procedure. The companion [machine-readable snapshot](/home/jcole75/arc2026/docs/experiments/arc2_stateful_system_handoff_20261021_snapshot.json) records the per-task state, selected-source hashes, training evidence, and all current Luna costs. The research goal remains active.

## User objective

Build an ARC-2 system that behaves more like a turn-based game: preserve boards, actions, observations and useful history between model turns; allow batched actions; and keep individual reasoning streams small, targeting about 16K. Use the local RTX 3090 for Qwen experiments, find useful concurrency, and use fresh GPT-6 Luna max subagents as a stronger reference. Optimize accuracy and token efficiency together.

The user authorized continued testing and Luna subagents. They asked us to preserve another job when GPU contention occurred earlier. Do not stop unrelated workloads to make room for this work. A request for this handoff did not pause or complete the research goal.

## How the system works

Each puzzle is a persistent editing session. The host supplies training demonstrations, query inputs, current boards, compact public notes, and training feedback. A fresh model turn returns an action JSON envelope. The host validates and commits the actions, saves the state, and constructs the next observation. Earlier private reasoning is never copied into the next actor.

```mermaid
flowchart TD
    P[Training demonstrations and query inputs] --> O[Current observation]
    S[Boards public notes selected program and feedback] --> O
    O --> M[Fresh model turn]
    M --> V[Validate action envelope and current schema]
    V --> E[Execute accepted actions]
    E --> J[Persist state journal receipts and usage]
    J --> S
    E --> T[Training verification or bounded inspection]
    T --> O
    E --> F[Finish or recorded host stop]
    F --> A[Freeze replay and audit]
    A --> H[Host query scoring after generation closes]
```

### Boards and actions

The board engine supports copying an input, resizing, clearing, painting, rectangles, flood fill, selections, copy/paste, moving selections, transforms, crops, compact row writes, and checkpoints. Object tools inspect connected components, select objects, and paint selections. General editor envelopes can contain up to 64 actions; the current unverified-program policy is narrower.

The executable actions are:

| Action | Effect |
|---|---|
| `probe_macro` | Test a proposed `transform(grid)` on training pairs without selecting it. Up to three probes can be batched. |
| `define_macro` | Select a deterministic Python transformation source. |
| `verify_macro` | Verify that selected source against every training pair, including repeatability checks. |
| `apply_macro` | Execute the previously verified source on specified input boards and write the resulting editable boards. |
| `remember` | Store a public summary of up to 500 characters. The next observation includes the last four notes. |
| `finish` | Finish after a fresh observation has read back the last output-board write. |
| `analyze_training` | New source candidate: compute facts from demonstrations and save bounded JSON memory. It is not yet quality-tested. |

A passing probe does not select a program. The actor must explicitly define that source and verify it. Query application requires a selected, source-bound, repeatable full training pass from a prior turn. Finish occurs on a later fresh turn after application. These gates prevent one unverified response from inventing a fit, applying it, and declaring completion.

The current public-memory controller requires an executable proposal on unverified turns: one to three probes, or define/verify, optionally followed by a note. It does not permit notes alone to consume turns. The analysis candidate adds one bounded computation as another permitted choice, with at most two consecutive analysis turns before an executable proposal is required.

### Persistence and bounded observations

Each session has `controller_state.json`, prepared requests and prompts under `turns/turn_NN/`, raw responses, canonical usage, and settlement receipts. `episode/journal.json` contains the editor event chain and resulting state. Program source and verification are bound by SHA-256. Duplicate settlement of the same response is idempotent; substituting a different response is rejected.

Prompts use lossless compact grid rows and references to repeated grids. Bounded macro revision history and public notes carry useful progress without an accumulating conversation. Query outputs, expected query dimensions and query correctness are excluded from generation feedback.

The prefix-capable engine can retain complete valid actions recovered before a truncated suffix. A malformed envelope fails closed. Current Luna capture additionally requires a complete valid response matching the exact prepared dynamic schema before settlement. Do not assume that the permissive generic controller API alone enforces every generation contract.

### Code map

The accepted public-memory implementation is preserved under `/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/candidate_action_memory_v10_1`. Use that manifested copy when reproducing R21; similarly named repository files may belong to earlier experiments.

| Component | Preserved source |
|---|---|
| Turn preparation, observations, persistence and settlement | [arc2_turn_controller.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/candidate_action_memory_v10_1/standalone/arc2_turn_controller.py) |
| Public notes and executable-action policy | [arc2_action_commitment_v10.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/candidate_action_memory_v10_1/standalone/arc2_action_commitment_v10.py) |
| Editable boards and action application | [arc2_board_game.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/candidate_action_memory_v10_1/standalone/arc2_board_game.py) |
| Macro verification and board integration | [arc2_game_macro_bridge.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/candidate_action_memory_v10_1/standalone/arc2_game_macro_bridge.py) |
| Program execution and isolation | [workbench.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/candidate_action_memory_v10_1/standalone/arc2_workbench/workbench.py), [sandbox.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/candidate_action_memory_v10_1/standalone/arc2_workbench/sandbox.py) |
| Fresh Luna actor preparation, capture and cost reconciliation | [luna_actor_turn.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/luna_memory_eval15/luna_actor_turn.py) |

### The new computation action

The analysis source defines `analyze(demonstrations, memory)` and returns `{"result": ..., "memory": {...}}`. Only training input/output pairs and the previous public JSON memory are supplied to its sandbox. Ordinary Python variables disappear when the process ends; only the explicit JSON memory persists.

Its current bounds are 8,000 source characters, 32,000 UTF-8 source bytes, 8 KiB of result, 4 KiB of memory, and an eight-second maximum elapsed allowance. Execution uses Bubblewrap isolation, no network or repository access, and process/resource limits. Failures preserve previously accepted memory and still consume an analysis turn. Analysis cannot select a transformation, create verification evidence, write query boards or finish a game.

This feature is intended to replace repeated manual counting and geometric reasoning with computed facts. Its effect on accuracy or model tokens has not been measured. Arbitrary actor code could embed a visible query literal despite the host not supplying query arguments; the actor contract forbids that, and protocol auditing remains necessary.

## Models and native settings

The latest native evaluation used the original **Qwen3.8 27B UD-Q4_K_XL GGUF** with the local Qwen-capable llama.cpp build. A separate Swift 27B configuration was also screened and did not improve the first-three training result.

| Latest native Qwen setting | Value |
|---|---|
| Completion ceiling on a reasoning request | 16,384 tokens total |
| Thinking allowance and action reserve | 12,288 and 4,096 tokens |
| Mechanical apply/finish request | 1,024 tokens, thinking disabled |
| Task output allowance | 131,072 tokens |
| Maximum turns per task | 12 |
| Concurrent slots | Three, each with 32,768 context tokens |
| KV cache and speculative setting | q8 KV, MTP2 |
| Sampling | Temperature 0.6; top-p 0.95; top-k 20; min-p 0 |
| Prompt caching | Disabled |
| Seed rule | `20261110 + case_index * 100 + turn_number` |

The cap shrinks when remaining context or task allowance requires it. The 16K ceiling includes reasoning and the final action JSON; it is not 16K of reasoning plus an extra action allowance. Only a selected full repeatable training fit permits the small mechanical profile.

**Luna is an uncapped reference.** Every turn is a new `gpt-6-luna` actor with reasoning effort `max` and `fork_turns="none"`. The subagent interface does not expose a hard output-cap parameter. A 16,384 reporting target in its prompt does not enforce that limit. Several Luna turns exceed it substantially.

## Concurrency result

Three requests were the best tested feasible setting with 32K context per slot:

| Requests | Aggregate output tokens per second |
|---:|---:|
| 1 | 36.35 |
| 2 | 40.26 |
| 3 | 54.20 |
| 4 | Allocation failed before requests |

The sweep used identical full initial prompts, two balanced repetitions, 1,024 generated tokens per request, and disabled prompt caching. Its metric includes prefill, HTTP, scheduling and durable receipt writes. It is not a decode-only rate or proof that three is optimal for every workload. Four slots with smaller contexts and two larger-context slots were not tested.

See the completed [concurrency and first-panel report](/home/jcole75/arc2026/docs/experiments/arc2_turn_holdout15_concurrency_20261020.md). Later long-form generation and MTP timings should not be compared causally with this benchmark.

## Completed query-scored results

All results below are local public ARC-AGI-2 development/evaluation results, not official competition scores. Different panels have different difficulty; compare matched arms within a panel rather than ranking interfaces across panels.

| Study | Completed result | Interpretation |
|---|---|---|
| Four later evaluation panels, eight native Qwen variants | 120 task runs on 60 distinct tasks; zero exact query solves | Direct board/object/prefix interfaces and more output allowance did not establish useful native quality. |
| Native prefix 16K versus 4K on the same panel | Both 0/19; 546,330 versus 132,434 output tokens | About 4.13 times the output cost with no exact-solve gain. |
| Full Luna prefix reference | 7/21 exact queries, 4/15 whole tasks | Positive uncapped game-interface evidence on its own panel. |
| Matched Luna executable macro versus row editor | Macro 5/19 queries and 4/15 whole tasks; row 1/19 and 0/15 | Clearest matched evidence for keeping executable verification with the editor. |
| Earlier first-panel Luna board plus verified-program top two | 8/24 queries and 3/15 whole tasks | Different panel and frozen merge policy; generation cost has an incomplete known floor above 2.49 million output tokens. |

In the matched macro comparison, macro generation used 371,402 output tokens in 54 turns versus 458,728 in 42 turns for the row editor: **19.04% less output**. Total tokens increased from 3,693,725 to 4,692,816 because of additional turns and input context. Both were uncapped, and turn limits differed. Several programs contained demonstration-specific outputs or branches, so a training pass must not be treated as generalization proof.

A small training-split development pilot also had positive results, but those easier tasks do not establish evaluation quality. The latest compact training checkpoint recorded Qwen 2/3 exact with 101,776 output tokens and Luna 3/3 with 22,734. Keep it separate from the evaluation tables.

Primary reports:

- [Overnight and continuing results](/media/jcole75/8T/arc2026-runs/arc2_prefix_budget_eval15_20261021T114817Z/OVERNIGHT_RESULTS.md).
- [Matched macro and row-editor results](/media/jcole75/8T/arc2026-runs/arc2_macro_game_eval15_20261021T1526Z/RESULTS.md).
- [First-panel scoring and concurrency](/home/jcole75/arc2026/docs/experiments/arc2_turn_holdout15_concurrency_20261020.md).

An exact query requires every cell and the output shape to match. A whole task requires every query for that task to match. Pixel accuracy is secondary. Output tokens already include reasoning; do not add reasoning tokens a second time. Unknown usage must remain an interval, not become zero.

## Current evaluation panel

The current panel is the first fifteen tasks of a separately reserved thirty-task pool, with **23 query grids**. It was selected before opening the earlier matched-study scores. Its first fifteen inputs have now been reused for development; they are no longer fresh confirmation inputs. Its query labels remain closed. The second fifteen remain reserved.

The current selection is distinct from earlier uses of the phrase holdout thirty. Use the exact [reservation selection](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ORIGINAL_RESERVATION_SELECTION.json), not a remembered task list.

### Luna public memory run

At the snapshot, all fifteen tasks had been attempted. There were **78 paid actor turns, all with complete canonical usage; 74 settled action turns; 1,105,082 output tokens; six selected full repeatable training fits; five actor-finished games; and four terminal paid delivery failures**. Six tasks remain open. These are generation/training results, not query accuracy.

| Case | Task | Queries | Settled turns | Current status | Known output tokens |
|---:|---|---:|---:|---|---:|
| 1 | 80a900e0 | 1 | 6 | Finished, full training fit | 69,925 |
| 2 | 21897d95 | 2 | 6 | Open | 133,434 |
| 3 | da515329 | 1 | 6 | Open | 88,164 |
| 4 | fc7cae8d | 1 | 5 | Finished, full training fit | 42,298 |
| 5 | 45a5af55 | 1 | 3 | Finished, full training fit | 7,960 |
| 6 | 2b83f449 | 1 | 6 | Selected full training fit; query application still needed | 108,861 |
| 7 | de809cff | 1 | 6 | Open | 68,853 |
| 8 | 20270e3b | 2 | 6 | Finished, full training fit | 99,900 |
| 9 | 6e4f6532 | 2 | 6 | Open | 82,356 |
| 10 | 20a9e565 | 2 | 5 | Paid failure on turn 6 | 103,529 |
| 11 | 1ae2feb7 | 3 | 1 | Paid failure on turn 2 | 12,347 |
| 12 | 7c66cb00 | 1 | 4 | Finished, full training fit | 35,714 |
| 13 | a6f40cea | 1 | 6 | Open | 120,023 |
| 14 | 269e22fb | 2 | 5 | Paid failure on turn 6 | 81,544 |
| 15 | 4c7dc4dd | 2 | 3 | Paid failure on turn 4 | 50,174 |

The cheap 7,960-token finish is a useful individual result. Overall cost must include the expensive unsuccessful and failed tasks as well. This run is not yet an efficiency success.

Delivery failures are terminal for their own tasks, preserve their paid costs, and do not stop the rest of the cohort. Earlier diagnoses found trailing failure prose copied into JavaScript and a mistyped SHA marker. The newer helper is being redesigned to avoid copying long digest/marker code. Do not repair or reroll failed actors in the existing cohort.

### Native Qwen run

The latest native run attempted **10/15 tasks**, settled **81 turns**, found **two selected full training fits**, and explicitly finished those two games. The full fits are 80a900e0 and 45a5af55. The largest verified response was **15,683 tokens**, below the enforced 16,384 completion ceiling.

At **01:02:20 UTC on October 22**, available host RAM fell to **3.969 GiB**, below the unchanged 4 GiB runtime floor. The guard stopped the owned server and client. The GPU continued to respond. Root subsequently confirmed all **198 captured PID/start identities and six owned process groups absent**.

There are **84 requested calls**, **81 verified usage records**, and **896,568 known output tokens**. Three interrupted calls have unresolved counters, each with a 16,384 maximum. Total output is bounded by **896,568–945,720**. The five unattempted tasks are cases 10–14 in the native zero-based naming convention. Their prepared initial requests are unpaid, not unknown paid calls.

The client marked all fifteen tasks terminal during cleanup, but that does not mean all fifteen were attempted. The complete `NATIVE_RUN_FREEZE.json` was not produced before shutdown. A distinct stopped-partial archive/auditor is running; it has not received root acceptance. Do not resume the interrupted run or present it as a complete 0/15 model result.

The [stop review](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_NATIVE_STOP_REVIEW.json) and [native status](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/RUN_STATUS.md) are authoritative. Native case numbers start at zero; Luna case numbers start at one.

## Source candidates and audit status

The study labels below identify distinct preserved artifacts, not interchangeable versions of one live directory.

| Study | Purpose and current status | Primary entry |
|---|---|---|
| R11 | Compact Luna macro baseline; 15 tasks frozen and independently audited; 776,143 output tokens; unscored on the current panel | [Root acceptance](/media/jcole75/8T/arc2026-runs/arc2_macro_compact_confirm15_20261021T182050Z/ROOT_LUNA_AUDIT_ACCEPTANCE.json) |
| R16 | Native geometry plus 16K policy; interrupted after 10 attempted tasks | [Status](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/RUN_STATUS.md) |
| R18 | Earlier Luna geometry comparison; stopped partial, 21 paid actors and 258,569 output tokens; independently audited | [Stopped audit acceptance](/media/jcole75/8T/arc2026-runs/arc2_geometry_luna_eval15_20261021T2147Z/STOPPED_PARTIAL_FREEZE/ROOT_STOPPED_AUDIT_ACCEPTANCE.json) |
| R19 | Accepted public-memory controller; four bounded notes and executable-action policy | [Source review](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/ROOT_SOURCE_REVIEW_v10_1.json) |
| R21 | Current Luna memory run, still open; use the snapshot and current status | [Status](/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/RUN_STATUS.md) |
| R22 | Host scorer and normalization; R11/R18 normalized; R16/R21 normalization and score release pending | [Scorer manifest](/media/jcole75/8T/arc2026-runs/arc2_stateful_hostscore_v2_20261021T2258Z/HOST_SCORE_CANDIDATE_V2_1/SOURCE_MANIFEST.json) |
| R23 | Native public-memory v1.2 source; 26 files verified and 12 independent CPU regressions passed; no native generation admission | [Source review](/media/jcole75/8T/arc2026-runs/arc2_native_memory_16k_eval15_20261021T2358Z/ROOT_SOURCE_REVIEW_V1_2.json) |
| R24 | Training-analysis controller; 29 files verified and 18 independent CPU tests passed; accepted for Luna preflight only | [Source review](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_v11_20261022T0040Z/ROOT_SOURCE_REVIEW.json) |
| R25 | Source-only first-three-task analysis pilot helper under construction; no model canary or quality run yet | [Prospective design](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_luna_pilot3_20261022T0130Z/ROOT_PROSPECTIVE_DESIGN.json) |

Other negative development trials are preserved: the 8K executable-commitment trial used 87,904 output tokens over three tasks without a full training fit; the Swift trial used 95,173 without a full training fit; a deterministic library considered 945 primitive slots across the fifteen training sets and found no full fit. None is a quality improvement to promote.

### Native memory repairs

Use only `candidate_native_memory_v10_1_v1_2` for further R23 preparation. The original candidate incorrectly treated an accepted all-zero `write_rows` as an untouched default. Version 1.1 repaired accepted-write provenance but rejected its own manifest because of stale identity constants. Version 1.2 fixes both and preserves the original controller/budget behavior.

A query counts as materialized when an accepted editor receipt writes it, including an all-zero write or an accepted checkpoint restore. An unchanged initial blank is missing. Rejected or uncommitted actions are missing. This distinction must survive normalization and scoring.

R23 is not ready to launch merely because its CPU tests pass. It still needs exact runtime/server bindings, input-only preflight, real native count receipts, an independent live synthetic canary, and root execution/readiness pins. Its inherited model canary entry was intentionally disabled during source-only development; prepare a separately reviewed root canary driver rather than editing the accepted source in place.

### Analysis controller limits

R24 has a new persistence protocol. It rejects old saved states before mutating their episode files; do not point it at existing R19/R21 sessions. The actor sees the current accepted result, JSON memory, source identity and bounded error, while the full analysis record remains in the host history.

The independent native grammar test matched Python on **28/30 cases**. It incorrectly admitted an 8,001-character source in two unverified profiles. Root traced this to `MAX_REPETITION_THRESHOLD = 2000` in the existing llama.cpp grammar parser: larger maxima become unbounded repetition. The host/Python validator and executor still enforce 8,000. This is an inherited decoder limitation, not a 16K response-cap failure. Exact schema validation before settlement remains mandatory.

The failed test is preserved in [the boundary report](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_v11_20261022T0040Z/ROOT_EXACT_NATIVE_SCHEMA_CPU_REVIEW.json), with [the parser diagnosis](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_v11_20261022T0040Z/ROOT_NATIVE_SOURCE_LENGTH_LIMIT_DIAGNOSIS.json). No native binary was modified.

### Prospective analysis pilot

R25 fixes three reused development tasks: 80a900e0, 21897d95 and da515329. It allows six turns each, at most eighteen paid quality actors, and keeps Luna explicitly uncapped. The five-stage synthetic model canary will exercise analysis, a second analysis using persisted memory, define/verify, application, and a fresh finish before quality release.

Its training-only development signals are fixed against the same three R21 tasks' first six turns, totaling **291,523 output tokens**. One signal is a selected full repeatable fit on either previously unfit harder task within six turns with no greater total quality cost. Another is at least the baseline fit count with total output at most **218,642**, a 25% reduction. These are pilot signals, not query accuracy, native 16K compliance, or goal completion.

The new prompt reader is intended to emit a checked JSON transfer envelope and use a short fenced authorized tool call, avoiding repeated long SHA literals in actor-written JavaScript. Source and actual Python/Node transfer tests are still being prepared. Do not dispatch from this candidate before its final source handoff, independent review, and canary acceptance.

## Work still running at handoff

At the snapshot, all 78 current R21 actors were terminal and captured. The cohort is open between dispatches; its next actors must be launched explicitly. Prepared requests do not run by themselves.

At the snapshot, two infrastructure agents were active:

- `/root/r16_interrupted_partial_audit` is creating and auditing a 20.6 MiB stopped-partial runtime snapshot. Its command is running in that agent's exec session `85591`; root observed PID `2834320` alive in a filesystem wait. The source candidate is [r16_qwen_postgen_interrupted_audit.py](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/INTERRUPTED_AUDIT_CANDIDATE_V1/r16_qwen_postgen_interrupted_audit.py). The author reports ten synthetic tests and fifteen self-checks passing, 126 static pins verified, and all owned native processes absent. Root has not independently accepted the candidate or real audit. The output is still `STOPPED_PARTIAL_FREEZE_V1.staging`; do not start another capture because it is slow.
- `/root/r25_analysis_pilot_source` is implementing the source-only checked reader and pilot runner, then testing synthetic Python/Node cases. No actual puzzle panel, model, GPU or actor database was used for that source work.

During final document verification, the R16 source agent returned its handoff without a completed real audit. Root rechecked PID `2834320`: the same command was still alive in `request_wait_answer`. The author reports ten synthetic unit tests and fifteen self-checks passing; independent root acceptance and the finalized real audit remain pending. Continue observing the existing command rather than launching another snapshot.

The R25 author subsequently reported passing synthetic controller and prompt-transfer tests, including persisted JSON memory, Unicode, truncation, hash failures and exact single-tool-call tracing. Its combined suite and independent review are pending. These are CPU tests; the five-stage model canary and three-task quality pilot have not run.

Filesystem waits have been real and slow. At 01:53 UTC, `/proc/pressure/io` showed approximately 71% some-stall and 58% full-stall over ten seconds; `vmstat` observed 48% I/O wait. Some R21 captures waited similarly and then completed. A timeout alone is not process death or permission to restart.

Host RAM has fluctuated sharply; at 01:50 UTC only about 2.1 GiB was available and the approximately 29 GiB swap was full. The native server is stopped. Preserve unrelated jobs. Native admission requires 16 GiB available plus a 120-second quiet GPU window, and its 4 GiB runtime floor must remain unchanged.

## Continuation procedure

1. **Recheck the live state.** Read the handoff snapshot, mutable run statuses and source-agent handoffs. Poll the same live handles; do not restart for a slow observation. Check RAM, swap, GPU ownership, mount and free space before new native work.
2. **Continue R21 without changing its frozen generator.** The next eligible task is case 2, turn 7, followed by case 3, turn 7, under the existing round-robin order. Exclude finished and paid-failed tasks. Case 6 already has a selected full fit and still needs application and finish when scheduled. The cohort retains its twelve-turn maximum.
3. **Finish and independently accept the interrupted R16 preservation/audit.** Preserve the three unknown paid intervals and five unattempted tasks. The existing full-cohort auditor must remain intact; use the distinct partial candidate and independently rerun its checks before acceptance.
4. **Review R25 and run its synthetic model canary.** Then run the fixed three-task development pilot. Compare all paid task costs and training outcomes with the predeclared baseline. Do not transplant another cohort's task-specific rules or outputs into its prompts.
5. **Prepare the next native experiment when resources permit.** R23 is the reviewed notes-only native source; R24 still needs a separately manifested native integration if the computation pilot justifies it. Use three 32K slots, exact native prompt counts, strict prepared-schema validation, bound model/source/configuration receipts, and a live canary. Do not quietly substitute R24 into R23.
6. **Freeze before scoring.** For R21 use the separately reviewed post-generation freezer and canonical-roster audit, not the inherited legacy `final-freeze`. All fifteen tasks must be terminal through actor finish, recorded host stop or preserved paid failure. Keep these terminal states distinct.
7. **Complete normalization and explicit score release.** Existing R11/R18 bundles are frozen and unscored. Add R16/R21 adapters only against accepted cold snapshots. The accepted R22 v2.1 scorer currently allows stopped-partial status for R18 but requires R16 to be complete; a distinct reviewed derivative must explicitly handle the interrupted R16 scope before scoring it. No v2.2 candidate or real score release exists at this checkpoint.
8. **Use the reserved second fifteen for confirmation only after freezing a genuinely promising system.** Do not spend them on repeated prompt development.

### Fresh Luna dispatch and capture

There are four available team slots including root. Keep at most three non-root agents active, including infrastructure agents. Use one fresh actor per task turn, never concurrent actors for the same task.

Read the exact `ACTOR_REQUEST.json["message"]` from the prepared active session. Dispatch with `model="gpt-6-luna"`, `reasoning_effort="max"`, `fork_turns="none"`, and the exact saved actor/task name. Do not prepend hints, forward prior reasoning, alter the authorized reader or invent a response file. When printing a request through `functions.exec`, print the command's raw output rather than another JSON-escaped wrapper.

After the completion callback, run the root capture helper with that completed case/turn. Capture mutations are sequential. Its public logs are under `ROOT_HOST_CAPTURE_LOGS`; it does not dispatch or reroll models. Paid schema/delivery failure stops that task and retains usage. The root wrapper prints null for failed-call output in its compact line; read `CANONICAL_USAGE.json` or `ACTION_CONTRACT_FAILURE.json["usage_report"]` for the actual known cost. Null in that compact line does not mean zero or unknown usage.

The current parent thread for canonical actor binding is `01a1597f-5fd0-7861-a301-0dc0816da7c1`. Do not reuse that identity for actors launched from a different root chat without an explicit new source/registration design.

### Status commands

These refresh mutable status summaries; they do not generate model calls or score queries:

```bash
python3 -B /media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/root_refresh_progress.py
python3 -B /media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/root_refresh_progress.py
free -h
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
```

The R21 capture helper is `/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/root_capture_completed.py`. Pass only confirmed completed `case:turn` pairs. Its pinned underlying helper is `/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/luna_memory_eval15/luna_actor_turn.py`. Do not dispatch a replacement when capture is slow.

The metadata-only canonical usage reader is [arc2_actor_usage.py](/media/jcole75/8T/arc2026-runs/arc2_prefix_budget_eval15_20261021T114817Z/candidate_luna_training_pilot_v2/standalone/arc2_actor_usage.py). Its manifest is `/media/jcole75/8T/arc2026-runs/arc2_prefix_budget_eval15_20261021T114817Z/candidate_luna_training_pilot_v2/pilot_run_v2_final/SOURCE_MANIFEST.json`. Use its isolated metadata import and read-only database access; do not read actor private reasoning.

## Scoring and evidence rules

Training outputs are the only solver feedback. Query correctness is available only to the terminal host scorer after relevant generation, candidates and merge choices are frozen. Do not use earlier scored programs or query outcomes to repair a new solver trajectory.

The frozen R22 merge policy chooses whole-task primary and coherent alternate candidates from R16 and R21 using generation/training evidence, not query labels. It does not mix individual pixels or choose answers by correctness. Hybrid efficiency must charge **all generation from both source cohorts**, including unsuccessful, failed and discarded calls. R11/R18 remain standalone comparisons. [Merge policy](/media/jcole75/8T/arc2026-runs/arc2_stateful_hostscore_v2_20261021T2258Z/HOST_SCORE_CANDIDATE_V2_1/MERGE_POLICY.json).

Missing boards must stay missing; accepted zero writes must remain real guesses. Unknown paid cost retains a known lower bound and a proof-bound upper bound. Do not report exact token efficiency when cost uncertainty prevents it. A partial native result must carry its attempted/unattempted coverage and must not become a completed full-model score.

R21's external freezer is [postgen_freezer_r21.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/POSTGEN_FREEZER_CANDIDATE/postgen_freezer_r21.py); its canonical-roster gate is [root_audit_canonical_roster.py](/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/root_audit_canonical_roster.py). Both require a cold terminal cohort. The existing root normalizer covers R11/R18 only and must not be mistaken for an R16/R21 adapter.

## Reserved confirmation tasks

The reserved second half is:

```text
64efde09 5961cc34 a25697e4 8698868d 136b0064
eee78d87 67e490f4 13e47133 d59b0160 981571dc
195c6913 db0c5428 5545f144 cbebaa4b e8686506
```

The current fifteen-task panel SHA-256 is `d9a8ca8c27d25534fac108010627cd0792eb2fe392b44a2404ad6e278701cce9`; its selection SHA-256 is `6b92f2bc163e9171a299fddb7fda2dbb848d7161098b0b28290f045a68c47d5a`. The challenge source is `/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json`, SHA-256 `e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8`. The selection excluded ninety earlier task IDs.

## Files and verification anchors

The main chronological design/evidence record is [arc2_stateful_game_design_20261021.md](/home/jcole75/arc2026/docs/plans/arc2_stateful_game_design_20261021.md). Its older present-tense entries are historical checkpoints; use the later timestamped sections and current receipts for live state.

Important roots:

```text
Archive base: /media/jcole75/8T/arc2026-runs
Active SSD base: /home/jcole75/arc2026-runs-active
Native R16 active: /home/jcole75/arc2026-runs-active/arc2_geometry_16k_eval15_20261021T2056Z/native_geometry_16k_eval15_v8_2
Luna R21 active: /home/jcole75/arc2026-runs-active/arc2_action_memory_luna_eval15_20261021T2258Z/luna_memory_eval15
R23 candidate: /media/jcole75/8T/arc2026-runs/arc2_native_memory_16k_eval15_20261021T2358Z/candidate_native_memory_v10_1_v1_2
R24 candidate: /media/jcole75/8T/arc2026-runs/arc2_training_analysis_v11_20261022T0040Z/candidate_training_analysis_v11
R25 staging: /media/jcole75/8T/arc2026-runs/arc2_training_analysis_luna_pilot3_20261022T0130Z/candidate_luna_analysis_pilot_v1
```

Key immutable hashes:

| Artifact | SHA-256 |
|---|---|
| R16 native execution plan | `cf41f4a1d9599ca6898f9dcb51d155f28d10cec791f7765e25b0ae0757ebc2eb` |
| R19 controller source manifest | `683f0fde7d6eb30a93b9224e4cf25c3279b532f6fff3a7fd4292b1d5543e6150` |
| R21 generator source manifest | `6a51c941fc621977d7367afd1149e6244ec7a486efa9a4051c75adbf04876619` |
| R21 underlying actor helper | `a242266c02ce8a6f279fda1eb92928e77016e2d456e961947bcfdd08bcc53925` |
| R23 v1.2 source manifest | `dd5b6034fedac913c298503253b75e1c3a89440ce3d0093956f6d57459fcf14d` |
| R24 analysis source manifest | `f28369108c437de05d2dec54bc1ca728c8b5b2b79762528ace6d538a598233fe` |
| R22 accepted v2.1 scorer manifest | `edd565ddc99a9d6f161796675f09ee62fe88c5602ed2d9805d581452eacf89c4` |
| This handoff's state snapshot | `17491f13123d5f0466ca2375b2e41c97addd671d339c4ed3b00c543ce24c2e27` |

The local viewer is [127.0.0.1:7891](http://127.0.0.1:7891/). Its detailed boards belong to the older completed matched comparison; they are not the newest R21 memory boards. Use the receipts and statuses above for current progress.

No Git commit, pull request, remote deployment or official competition submission was created for this handoff. Preserve unrelated dirty workspace changes and all frozen run artifacts.
