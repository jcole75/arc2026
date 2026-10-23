# Stateful ARC-2 game design and current evidence

The implemented prototype treats an ARC task as an editing game. A model receives the demonstrations, query inputs, current editable boards, compact saved notes and feedback on training examples. It returns a batch of editor actions. The host commits the actions, saves the state and starts a fresh model call for the next turn. Private reasoning from earlier turns is not carried forward.

```mermaid
flowchart LR
  T[Demonstrations and query inputs] --> O[Current observation]
  S[Boards and saved notes] --> O
  O --> M[Fresh bounded model turn]
  M --> P[Validate action JSON]
  P --> E[Deterministic board editor]
  E --> J[Persist action journal and state]
  J --> S
  E --> F[Training feedback and inspections]
  F --> O
  E --> D[Finish or budget stop]
  D --> R[Freeze and replay every answer]
  R --> H[Host scoring after all generation stops]
```

## Actions and memory

The editor supports copying an input, resizing, painting cells and rectangles, flood filling, selections, copying and pasting selections, grid transforms, and named checkpoints that can restore earlier board state. Object tools inspect boards, select objects or connected components, and paint a selection. Coordinates are explicit and deterministic. A batch contains at most 64 actions.

`remember` stores a short hypothesis or next step, up to 500 characters per note. The durable journal retains the full action history; each fresh observation supplies current state and bounded notes rather than an accumulating reasoning transcript. The runner can recover a recorded response after interruption without applying its actions twice.

An example of the action envelope is:

```json
{"actions":[{"op":"copy_input","board":"query/0"},{"op":"remember","text":"Input copied. Next turn: apply the shared transformation inferred from the demonstrations."}]}
```

Queries start blank, so the actor must request `copy_input` when it wants to edit a copy. Training outputs remain visible. Query outputs, expected query dimensions and query correctness are never supplied as feedback during generation.

## Prefix execution

Each valid action is committed in order. If an action is invalid, the host retains the valid prefix and rejects the failed action and suffix. For a response cut off by the output limit, only fully decoded action objects are eligible. Malformed envelopes fail closed. `finish` is deferred unless the response is complete and it is the final action. Atomic execution remains available as a control and rolls back the whole invalid or truncated batch.

This separates a short reasoning turn from the lifetime of the puzzle. A useful partial batch can change the board or save a hypothesis, and a later fresh turn can continue from that state.

## Macro actions and bounded turns

The current candidate combines the editor with `define_macro`, `verify_macro`, and `apply_macro`. A macro implements one `transform(grid)` function. The host verifies every training pair twice in the sandbox. Query application requires a repeatable, complete training pass from a prior turn and the same source that was visible at the start of the current turn. Successful application changes the actual editable board through compact row writes. A later fresh observation must read back the last board edit before the actor can finish.

| Current native macro setting | Value |
|---|---:|
| Maximum total output per reasoning call | 16,384 tokens |
| Default reasoning allowance / action reserve | 12,288 / 4,096 tokens |
| Mechanical apply or finish call | 4,096 total output tokens |
| Mechanical reasoning allowance / action reserve | 3,072 / 1,024 tokens |
| Total task output budget | 65,536 tokens |
| Maximum turns | 6 |
| Prompt cap | 24,576 tokens |
| Context per server slot | 32,768 tokens |
| Concurrent independent tasks | 3 |
| No-progress stop | 3 turns |

The actual output cap is the minimum of the selected turn cap, remaining task budget, and context space after the full counted prompt. No call starts with less than 256 output tokens available. A repeatable full training pass permits the smaller mechanical budget. An actual macro execution or output error returns the next turn to the larger reasoning budget. Private reasoning from earlier turns is never carried into the next prompt.

Each paid request is recorded before dispatch. The exact raw response is saved before parsing, usage must agree with independent server counters, and unknown paid usage blocks another request for that task. An interruption can recover an already saved response without paying for a reroll. External transport or resource stops preserve a snapshot of the current boards without inventing an actor finish or changing the editor journal.

## Completed evaluation evidence

The four completed native comparison panels are disjoint. Different panels have different difficulty, so this table is a record of local results, not a causal comparison between interfaces.

| Comparison | Qwen exact queries | Luna max reference |
|---|---:|---:|
| Board/program, 15 tasks / 26 queries | Both variants 0/26 | Board 6/26; hybrid 0/26 |
| Board/object tools, 15 tasks / 21 queries | Both variants 0/21 | Separate three-task pilot 1/3 |
| Atomic/prefix, 15 tasks / 21 queries | Both variants 0/21 | Full-panel prefix 7/21; 4/15 whole tasks |
| Prefix 16K/4K, 15 tasks / 19 queries | Both variants 0/19 | No Luna arm |

Six native variants completed overnight, covering 90 task runs on 45 distinct evaluation tasks. The later budget comparison brings the completed native total to eight variants, 120 task runs, and 60 distinct evaluation tasks. All exact query scores were zero. Increasing the output cap from 4K to 16K used 546,330 versus 132,434 output tokens, a 4.13 times cost with no exact solve gain.

Luna references are uncapped. Two individual reasoning responses in the full prefix reference exceeded 16K. Their accuracy does not establish a successful enforced-16K solver. The subagent interface has no output-cap parameter. Answers were frozen and generation stopped before host scoring; all results are local rather than official competition scores.

The [consolidated report](/media/jcole75/8T/arc2026-runs/arc2_prefix_budget_eval15_20261021T114817Z/OVERNIGHT_RESULTS.md) links the individual comparisons. The completed budget comparison is visible at [port 7889](http://127.0.0.1:7889/), and the completed full Luna prefix reference at [port 7888](http://127.0.0.1:7888/).

## Positive macro development pilot

On three unstratified ARC-AGI-2 training-split tasks, both Qwen and Luna solved 5/5 queries and 3/3 whole tasks. Qwen used 101,078 output tokens across 11 turns, with a largest measured turn of 13,034. Luna used 21,982 output tokens across 11 uncapped turns. Native output cost was 4.60 times Luna's on these tasks.

The native pilot needed a prospective prompt/context amendment before an unpaid follow-up turn; its original failure and same-state continuation are preserved. All six games passed replay and usage checks, and all captured native client groups stopped before labels were opened. This small development result supports testing the interface on harder tasks; it does not establish ARC-AGI-2 evaluation accuracy. The [pilot report](/media/jcole75/8T/arc2026-runs/arc2_prefix_budget_eval15_20261021T114817Z/MACRO_PILOT_RESULTS.md) records the conditions and evidence.

## Current harder evaluation

The completed matched comparison used 15 public ARC-AGI-2 evaluation tasks and 19 queries. Fresh GPT-6 Luna max macro sessions solved **5/19 exact queries and 4/15 whole tasks**, versus **1/19 queries and 0/15 whole tasks** for the row editor. Macro output cost was 371,402 tokens in 54 turns, versus 458,728 in 42 turns: 19.04% fewer output tokens. Total tokens increased from 3,693,725 to 4,692,816 because of the extra turns and input context. Both cohorts were uncapped, and their controllers and turn limits differed. This is a local development comparison, not a single-feature ablation or an official score.

Both complete Luna cohorts passed independent source, canonical actor, usage, replay, frozen-board, and stopped-process gates before host scoring. Several macro programs embedded demonstration outputs, so training passes alone are not trusted as proof of a general rule. One finish-turn sidecar was staged late; its original request/prompt and canonical action were preserved and the deviation is documented. The [matched report](/media/jcole75/8T/arc2026-runs/arc2_macro_game_eval15_20261021T1526Z/RESULTS.md) links all receipts; scores are shown at [port 7891](http://127.0.0.1:7891/).

The harder native Qwen arm was withdrawn after its own host RAM guard stopped it at 16:56:53 UTC. Twenty calls have verified usage of 216,034 output tokens; three paid calls lack final counters, bounding total output at 216,034–252,898. It is excluded from quality scoring and will not be resumed.

A separate compact-v4 training pilot uses three prospectively selected tasks and the same model on three concurrent 32K slots. It disables RAM/prompt/checkpoint caches, keeps the unchanged 4 GiB runtime memory floor, and uses SSD game files with byte-verified archives. The compact public prompt removes duplicate board data, preserves exact expansion, and includes bounded revision history and shared-rule guidance; all 38 controller tests passed. Native reasoning turns admit at most 16K output, mechanical turns at most 4K, and each task at most 64K. The positive synthetic define/verify/apply/finish check used 468 output tokens. Qwen quality generation is running; the equivalent Luna training reference froze all three games in nine turns and 22,734 output tokens. Its query labels remain closed.

A new first-15-of-30 confirmation panel with 23 queries was reserved before the matched evaluation labels were opened. Hard ARC-2 Qwen accuracy and the requested 16K reasoning target remain unproven.

## Concurrency evidence

With 32K context per slot, three requests were best among tested feasible settings: about 54.2 output tokens/s in the fixed-prompt benchmark, versus 36.4 for one and 40.3 for two. Four 32K slots failed allocation before any calls. Smaller context sizes at concurrency four have not been measured. The current run keeps three slots; throughput measured on other task mixtures is not directly comparable.


## Confirm15 live checkpoint (2026-10-21T19:08:08.224636+00:00)

The compact three-task training pilot is now independently host-scored: native Qwen 2/3 exact across 12 turns and 101,776 output tokens; uncapped Luna 3/3 across 9 turns and 22,734 output tokens. This is development evidence, not harder-evaluation validation.

The new 15-task / 23-query public evaluation confirmation study is running at `/media/jcole75/8T/arc2026-runs/arc2_macro_compact_confirm15_20261021T182050Z`. Three native 32K slots were simultaneously observed processing. The native policy preserves a 16,384-token reasoning completion cap and 65,536-token task budget, while successful-rule mechanical turns use 1,024 output tokens with thinking disabled. A raw-response-audited synthetic define/verify, apply, finish canary used 222, 28, and 9 tokens; the latter two had empty reasoning content. All initial prompts fit the full reasoning cap (5,093–9,687 input tokens).

The prospective first-three continuation gate is frozen in the native plan. An early stop records only attempted cases and leaves the other twelve unattempted with null costs/boards. It is never a full-panel zero score. Current query labels remain closed. The viewer at `http://127.0.0.1:7891/` derives native/Luna progress from current controllers and native process identity. `ROOT_LATEST_PROGRESS.json` and `RUN_STATUS.md` are the current status artifacts.

A separate source-only batched training-probe candidate is being prepared at `/media/jcole75/8T/arc2026-runs/arc2_macro_batched_probe_v6_20261021T190411Z`. It is excluded from this live study and has no quality result.


## 2026-10-21T19:41:42.240140+00:00: hard native gate stopped; action commitment staged

The R11 native first-three gate stopped normally: no current repeatable full training pass across three attempted tasks, twelve unattempted with null cost and board fields. All twelve paid calls, exact wire payloads, raw HTTP usage, saved controller responses, ledgers, strict replays, and archive copies passed the root audit. Attempted output cost: 148,919. All owned processes/groups are absent; no guard trip or GPU overlap was recorded. This is not a full-panel zero score. Query labels remain closed.

9 of 12 native turns contained only remember actions, using 110,259 output tokens (74.0% of the attempted total). Only 2 verification actions were executed. This is the training-only diagnostic behind the next interface change, not evidence of query accuracy. Root receipts are ROOT_NATIVE_PARTIAL_RAW_AUDIT.json and ROOT_ACTION_STAGNATION_DIAGNOSIS.json in the R11 study.

A separate R13 study is being prepared at /media/jcole75/8T/arc2026-runs/arc2_probe_action_commitment_20261021T1927Z. It reuses these input-only tasks, requires executable hypotheses through the native response schema, supports up to three training-only probes, and proposes an 8K completion cap with a 4K action reserve. It has no model result yet. The repaired probe parent v6b passed 48 independent CPU tests, exact source/location sandbox checks, and the finite oversized-UTF8 rejection check; source review receipt ROOT_REVIEW_v6b.json lives beside the candidate. R11 source and outputs remain frozen.


## 2026-10-21T20:48:49.986459+00:00: action trial audited; Swift comparison live

The R13 8K action-commitment trial stopped at its prospective first-three gate. All three tasks used six turns, and none ended with a full repeatable training pass. The 18 calls used 87,904 output tokens, with 34 training-only probes and three define/verify pairs. No turn contained only notes. This is 40.97% less output across the same three attempted task IDs than R11's 148,919 tokens, with different turn counts and a bundled controller/budget change. It is cheaper action-taking, not an accuracy improvement. The other twelve tasks are unattempted with null task costs and boards.

Root independently reran the post-generation auditor and accepted the attempted-three scope. All raw HTTP counters, exact wire payloads and native dynamic schema, v7 usage fields, exact-once charges, source-bound training state, strict replays and byte-exact archives passed. No paid usage is missing. All 66 owned identities and six process groups are absent; the phase finished without memory trips or GPU overlap. Evidence: [arc2_probe_action_commitment_20261021T1927Z/RUN_STATUS.md](/media/jcole75/8T/arc2026-runs/arc2_probe_action_commitment_20261021T1927Z/RUN_STATUS.md), [raw-audit acceptance](/media/jcole75/8T/arc2026-runs/arc2_probe_action_commitment_20261021T1927Z/ROOT_NATIVE_PARTIAL_AUDIT_ACCEPTANCE.json), and [action diagnostic](/media/jcole75/8T/arc2026-runs/arc2_probe_action_commitment_20261021T1927Z/ROOT_ACTION_EXPERIMENT_DIAGNOSIS.json).

R11's uncapped Luna reference is now frozen across all 15 tasks / 23 queries: 75 fresh actors, 150 provider responses, 776,143 output tokens, including 752,261 reasoning tokens. Its largest turn used 44,153 output tokens, so it provides no 16K compliance evidence. The candidate audit verified every strict replay, canonical actor/usage record, complete roster, and archival copy. The two original final-turn partial failures remain preserved. Root's independent rerun is in progress. Query labels remain closed.

R14 tests the already downloaded Swift-Qwen3.8 27B Q4_K_M with the same v7 controller and 8K completion / 4K action-reserve policy. It changes weights, quantization and temperature (1.0); this is a bundled development comparison on reused input-only tasks, not fresh confirmation or a clean model-only ablation. The full model checksum was independently verified. Its guard uses the default 16 GiB admission, 120 seconds quiet and unchanged 4 GiB runtime floor; it does not inherit the base model's 8 GiB exception. The four-stage live canary passed with 564 output tokens, including training-only probes that did not promote a source, explicit define/verify, then 1K no-thinking apply and finish. Three native 32K slots were independently observed processing after quality release. At 2026-10-21T20:45:51.177550+00:00, 3 turns had settled with 14,597 known output tokens and no full training pass yet. [Live R14 status](/media/jcole75/8T/arc2026-runs/arc2_swift_commitment_20261021T2018Z/RUN_STATUS.md) and [dispatch receipt](/media/jcole75/8T/arc2026-runs/arc2_swift_commitment_20261021T2018Z/ROOT_NATIVE_DISPATCH_CONFIRMED.json).

A separate source-only v8 candidate adds bounded training-pair geometry: shapes, color counts/bounds, component counts with explicit connectivity, and same-shape changes. It retains raw grids, editor state and v7 verification/application gates. Its geometry summary has an 8,192 UTF-8-byte cap; overflow omits complete trailing pair summaries and reports the omission. The 45 reported CPU checks passed, and a synthetic three-demo prompt grew by 1,772 bytes. These are bytes, not model-token measurements. An independent source review is underway; no model has used v8 and no quality gain is claimed. Source: [/media/jcole75/8T/arc2026-runs/arc2_training_geometry_v8_20261021T2030Z/candidate_training_geometry_v8/SOURCE_ONLY_HANDOFF.json](/media/jcole75/8T/arc2026-runs/arc2_training_geometry_v8_20261021T2030Z/candidate_training_geometry_v8/SOURCE_ONLY_HANDOFF.json).

The second fifteen reserved tasks remain untouched. The original goal is incomplete: useful harder-task accuracy under the smaller native thinking budget is still unproven.


## 2026-10-21T21:11:41.154879+00:00: Swift did not improve training fit; full-panel geometry study staged

R14 Swift stopped normally after the preset three-task gate: 18 settled calls and 95,173 output tokens, with no missing usage. Its 27 probes and five define/verify pairs did not match any training demonstration exactly. All three tasks exhausted six turns without a full training fit; twelve tasks remain unattempted, so this is not a 0/15 result. Output cost was 8.27% higher than R13's 87,904 on the same three IDs and turn caps. Root independently confirmed all 67 captured PID/start identities and seven process groups absent; the phase recorded no errors, memory trips, or GPU overlap. The independent raw audit is being adapted for this frozen partial. [Training diagnosis](/media/jcole75/8T/arc2026-runs/arc2_swift_commitment_20261021T2018Z/ROOT_SWIFT_TRAINING_DIAGNOSIS.json).

R11 Luna's complete 15-task reference passed the independent audit and root's separate rerun with equal results apart from timestamp/self-hash. All 75 turns, 150 provider responses, 912 archive entries and 837 active/export copies verified, with both original partial failures retained. Root additionally verified all 23 candidate files in both source locations. Usage is 776,143 output tokens, including 752,261 reasoning tokens; the maximum turn is 44,153, so this remains an uncapped reference. Query labels remain closed. [Root acceptance](/media/jcole75/8T/arc2026-runs/arc2_macro_compact_confirm15_20261021T182050Z/ROOT_LUNA_AUDIT_ACCEPTANCE.json).

The training-geometry persistence repair v8.1 is finalized as a source-only parent. Root verified all 48 files, the original v8's 38 unchanged files, and the exact controller diff: distinct persistence protocol plus a fail-closed error for old saved states. Root reran 47 tests successfully. This does not establish model accuracy. [Finalization](/media/jcole75/8T/arc2026-runs/arc2_training_geometry_v8_20261021T2030Z/SOURCE_FINALIZED_V8_1.json).

R16 is a prospectively fixed best-shot development run over all fifteen selected input-only tasks, with up to twelve turns per task and 131,072 output tokens per task. Reasoning responses have a 16,384-token completion ceiling, divided into 12,288 thinking tokens and a 4,096-token action reserve; mechanical turns remain 1K with thinking disabled. It returns to the original Qwen3.8 27B UD-Q4_K_XL and temperature 0.6, keeping three 32K slots, q8 KV, MTP2 and disabled caches. The first-three quality gate is removed for this full-panel assessment. Root found the v8.1 constructor rejects explicit turn limits above six, requiring an honestly manifested v8.2 capacity derivative. The separate guard copy will expose the previously hardcoded eight-hour server timeout as a validated parameter set to fourteen hours; ownership and memory protections remain. The original model bytes were freshly hashed and unchanged. No R16 model call or preload has occurred. [Prospective design](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_PROSPECTIVE_DESIGN.json), [capacity/timeout amendment](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_PROSPECTIVE_DESIGN_AMENDMENT_001.json).

The viewer now separates the stopped Swift trial from the source-staged full-panel trial and labels detailed boards as the completed matched comparison. HTTP/API and source compilation passed; rendered browser QA was unavailable. The second fifteen tasks remain reserved. Harder-task accuracy under the bounded native reasoning policy remains unproven, and the goal is active.


## 2026-10-21T21:40Z: full-panel bounded Qwen geometry run dispatched

R14 Swift's attempted-three raw audit is accepted after an independent root rerun: 18 calls, 95,173 output tokens, no missing usage, and no exact training-pair or full-task training fit. It is not promoted. R11 Luna's complete 15-task reference remains frozen, root-audited and unscored; its 776,143 output tokens and 44,153-token largest turn make it an uncapped reference.

R16 is now running over all 15 input-only tasks / 23 queries. Root verified all 126 execution pins and all 15 native count-only receipts before release; initial prompts use 4,166–9,160 tokens and admit the complete 16,384-token response allowance. The live four-stage synthetic canary passed with 1,010 output tokens: batched probes, define/verify, apply, finish; the last two stages had thinking disabled and empty reasoning. This verifies the workflow, not hard-task accuracy.

After the exact root readiness bytes were released, root verified the client's PID/start identity and three actual simultaneous server requests on three 32,768-token contexts. Each first request binds the original Qwen3.8 27B UD-Q4_K_XL, 16,384 completion cap, 4,096 action reserve, 12,288 thinking budget and prospective case/turn seed. All 15 tasks will be attempted with up to 12 turns and 131,072 output tokens each, with no first-three quality gate. The server wrapper has a 14-hour post-admission lifetime; each generation HTTP call has a one-hour timeout. Query labels remain closed.

The HTTP/API viewer row at http://127.0.0.1:7891/ reports the new running study; detailed boards remain the older completed comparison. A source-only full15 post-generation auditor is being staged during generation. No held-out accuracy improvement is claimed. Evidence: [live status](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/RUN_STATUS.md), [root dispatch receipt](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_NATIVE_DISPATCH_CONFIRMED.json), [synthetic canary audit](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_SYNTHETIC_CANARY_AUDIT.json).


## 2026-10-21T21:58:12.218879+00:00: negative primitive search and continuity-note experiment

The native R16 run remains live. At 2026-10-21T21:54:43.242463+00:00, 5 turns had settled with 64,518 known output tokens; 3 calls were still pending. No full training fit had been observed. The first three settled programs executed without runtime errors and used 12,418–13,218 output tokens each. Task 80a900e0 matched 920/1,000 training cells, exactly equal to copying its inputs, so that pixel statistic is not evidence of a useful rule. Root's new training diagnostic compares observed feedback with that identity baseline and never executes a candidate or query. [Training feedback](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_TRAINING_FEEDBACK_DIAGNOSIS.json).

R17's source-frozen 63-slot deterministic primitive library searched all fifteen training sets in 1.255 seconds total: 945 catalog slots considered, 930 programs executed, and zero full training fits. No query was executed and no model was called. Independent synthetic review also found that tile_2x2 can generate outputs larger than the controller's 30x30 limit. The library is preserved and not integrated or promoted. [Search completion](/media/jcole75/8T/arc2026-runs/arc2_operator_proposals_v9_20261021T2120Z/TRAINING_ONLY_SEARCH_COMPLETE.json), [disposition](/media/jcole75/8T/arc2026-runs/arc2_operator_proposals_v9_20261021T2120Z/ROOT_DISPOSITION.json).

R11 Luna's frozen public request feedback contains five tasks with observed full repeatable training passes. This is a lower-bound training-only diagnostic, not a query score; last-turn results without a following request may be absent. Root did not read actor thoughts or query labels. [Diagnostic](/media/jcole75/8T/arc2026-runs/arc2_macro_compact_confirm15_20261021T182050Z/ROOT_FROZEN_LUNA_TRAINING_FEEDBACK_DIAGNOSIS.json).

A separate R18 Luna reference helper is being source-staged at /media/jcole75/8T/arc2026-runs/arc2_geometry_luna_eval15_20261021T2147Z. It will use the v8.2 geometry source, twelve-turn bound, the same fifteen input-only tasks, and a separately bound v7 executable-action contract. Canonical actual provider costs and over-16K turns must be reported; no hard provider cap is claimed. No actor is released yet.

The v7 unverified native schema excludes remember, although the controller carries the last four 500-character notes. R19 is a source-only candidate that permits one such public rule/failure/next-experiment note alongside mandatory probes or define/verify. It still rejects complete note-only turns and preserves selected-source query gates. No core persistence change or model benefit is claimed. Root: /media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z.

Root's independent source review of the first R16 post-generation auditor found that its orphan scan would incorrectly count normal controller response.raw/receipt.json files as extra paid evidence. Root withheld approval and requested a separate preserved v1.1 derivative with a real synthetic controller-layout regression. Full fifteen-case roster alone must also not be equated with fifteen actually attempted tasks. No real post-generation audit or score was run. [Root source review](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_AUDITOR_SOURCE_REVIEW_v1.json).


### 2026-10-21 22:24 UTC progress

The native R16 full-panel run remains active with concurrency three on the local 3090. It has settled 15 turns (198,801 known output tokens; per-turn range 12,418–15,681), with three further calls outstanding, three of fifteen tasks attempted and no task finished. There is no observed full repeatable training pass. All completed output counts remain under the 16,384 cap. These are training-feedback observations; query labels remain closed and no new host score exists.

R17's fixed primitive search completed all fifteen training tasks: 945 slots considered, 930 executed, no full fit. It is not promoted. R18's matched Luna reference has no real puzzle actor calls yet. Root verified v1.1 source hashes and nine regression tests, but actual runtime preparation found two undefined constant references before controller preparation. A separate live synthetic Luna transfer canary verified exact prompt delivery and canonical usage (2,439 output tokens); its empty action response was invalid and preserved. This exposed an ambiguous failure instruction in the wrapper. A source repair and clearer raw prompt presentation are in progress before real-panel dispatch. Canary cost is separate from task-quality results.

The R16 post-generation auditor repair passed root offline checks. The compact host scorer is source-only and has not read real prediction bundles or solution data. The goal remains active; no accuracy gain or completion claim is made.


### 2026-10-21 23:05 UTC: first bounded Qwen training fit; Luna reference stopped partial

R16 has its first full repeatable training fit and normally finished game, on task 80a900e0. Root independently checked all twelve receipts, complete native output usage and caps, source-bound verification (2/2 training pairs, 1,000/1,000 cells), accepted query application and accepted finish. The task used 119,738 output tokens across twelve turns; its largest turn was 15,683, under the 16,384 completion ceiling. The first full probe passed on turn eight, the selected program was defined and verified on turn nine, and the query was applied on turn ten. The source computes ring/diagonal geometry rather than storing example grids, but uses fixed colors 0, 1 and 3; generalization remains unscored. Root did not execute the candidate again or read query labels. [First-fit receipt](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_FIRST_FULL_TRAINING_SUCCESS.json).

At 23:05 UTC R16 remains live with five of fifteen tasks attempted, one normally finished game, 33 settled turns and 392,295 known output tokens across 34 usage records; two calls are outstanding. These are moving counters and include one completed call awaiting settlement. The owned client identity still matches. Three 32K server slots are configured; two were processing at the instant sampled while the third was between requests. GPU utilization was 94 percent with about 23.4 GiB allocated. No new query accuracy score exists.

R18's first round actually dispatched all fifteen fresh Luna max actors and found three selected full training fits: 45a5af55 at 4,681 output tokens, 1ae2feb7 at 11,902, and 7c66cb00 at 9,934. The first-round total was 212,082 output tokens; five turns exceeded 16,384, so this remains an uncapped reference. Six second turns were dispatched. One actor returned a prompt-read failure without any recorded tool call, and the original global paid-failure policy stopped the cohort. There are 21 terminal actors, 20 settled action turns, zero finished games and 258,569 total output tokens including the failed actor's 2,398. This is a stopped partial, not a 0/15 accuracy result. Its independent raw audit and snapshot are in progress; no reroll or repair will be merged into it.

R19 public continuity notes passed root's source review: all 58 manifest files verified and nine focused synthetic integration/replay tests passed. It requires an executable probe or define/verify action before an optional final public note of at most 500 characters. The generic settle API is still permissive if schema validation is bypassed, so the Luna helper must enforce each prepared dynamic schema before settlement. Native converter/model compatibility is unverified. [Source review](/media/jcole75/8T/arc2026-runs/arc2_action_memory_v10_20261021T2154Z/ROOT_SOURCE_REVIEW_v10_1.json).

R21 is a distinct source-only prospective Luna memory run using R19 and task-local paid-failure stops, preserving failed-call cost and only actually materialized query boards. It has no real actors yet. R22 is a source-only scorer repair: hybrid efficiency must charge for generation from both source cohorts, including discarded and failed calls. Neither candidate has read real query solutions or produced scores. The second fifteen tasks remain reserved, and the goal remains active.


### 2026-10-21 23:46 UTC: second bounded Qwen training fit and live memory comparison

Since the 23:05 update, R16 Qwen has found a second full repeatable training fit, applied its query and explicitly finished task 45a5af55. This task used 12,944 output tokens across three turns (12,851 reasoning/action, 66 apply, 27 finish), compared with the first task's 119,738 across twelve turns. Root checked existing verification, independent native usage counters and accepted action receipts without rerunning the program or reading query labels. The second-fit receipt is `/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_SECOND_FULL_TRAINING_SUCCESS.json`. At 23:45 UTC the full fifteen-task run has attempted seven tasks, with two actor finishes, two host budget/turn stops, three tasks in progress, 51 settled turns and 566,984 known output tokens. Three calls remain outstanding. Every recorded turn is below its enforced cap; maximum observed output is 15,683. Three native slots remain active on the 3090. These are training-fit and generation counters, not query accuracy.

R21 v1.1 is now live on the same fifteen ARC-2 evaluation inputs, with twelve first-turn actors dispatched and nine action turns settled at 23:45 UTC. It has one selected full training fit (45a5af55, 4,628 output tokens), six accepted public continuity notes, and 158,959 known output tokens. Three settled turns exceeded the 16,384 reporting target, including one at 51,905; Luna remains an uncapped reference. Each next turn gets stored public state and training feedback, without prior private reasoning. The discarded v1 transfer canary and successful v1.1 canary remain separately charged, totaling 2,753 output tokens. A documented host wording deviation for case 12 is preserved in ROOT_DISPATCH_RECORD_CASES10_12.json; no reroll or free retry is authorized.

R18 is now independently audited and preserved as a stopped, unscored partial: 21 paid actors, 258,569 output tokens, one actually materialized query board and 22 missing query boards. All fourteen additional prepared requests were verified undispatched, so they are not unknown paid calls. R22 v2.1 host scorer passed root's source review and synthetic checks; it now charges all source generation, including failed/discarded calls, and represents partial known usage with explicit residual uncertainty. Real normalized cohort bundles and query scoring are still pending. R19's new action/note schema passed eleven checks through the actual local native C++ grammar converter and validator, using CPU only. It has not yet been tested with native model generation.

### 2026-10-22 00:25 UTC: memory reference has three training fits and its first finished game

Relative to the 23:46 update, R21 has dispatched all fifteen first turns and all fifteen second turns. Fourteen second turns settled; case 11's second actor failed its sole authorized prompt-read call by including trailing prose in its JavaScript. The saved prompt was intact. Its 1,800 output tokens remain charged, that task is terminal, and the other tasks continue without a reroll. The first and second rounds used 245,637 and 225,890 output tokens respectively. Third turns are in progress. The 00:25 observer snapshot recorded 35 settled turns and 540,773 known output tokens, with four dispatched actors still awaiting capture or complete usage. Those are moving lower-bound counters, not final totals.

Three R21 tasks now have selected full repeatable training fits: 45a5af55, 7c66cb00 and fc7cae8d. Task 45a5af55 applied its query and explicitly finished in three turns using 7,960 output tokens including prompt reads (4,628 + 2,090 + 1,242). Its root receipt is `/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/ROOT_FIRST_ACTOR_FINISHED_TRAINING_SUCCESS.json`. Luna remains uncapped; multiple other turns exceeded 16,384. This single economical finish does not establish overall efficiency or query accuracy.

R16 native Qwen has advanced from seven to eight attempted tasks and from 51 to 68 settled turns. It still has two full training fits and two normal actor finishes. Three tasks ended at host budget/turn limits, and three are running. Known output is 770,120 with three further requests outstanding; maximum recorded per-turn output remains 15,683 under the enforced 16,384 ceiling. The client is live with concurrency three. A separate GPU sample was 93 percent utilization, 23,435 MiB allocated, 279 W and 71 C. Query labels remain closed.

R22 has now normalized the accepted frozen R11 and R18 cohorts into actual unscored bundles. Root checked all 1,310 frozen files before and after normalization and reconciled all 75/21 paid actors and their costs. R11 contains eighteen actually written query guesses and five missing; stopped R18 contains one and twenty-two missing. Four new adapter tests and both scorer bundle validations passed. R16 and R21 must finish, freeze and pass their raw audits before their remaining adapters and the four-cohort score release can be accepted. No real query score has been computed.

The R21 external freezer source passed root review; a separate canonical-roster audit utility refuses to run on the still-live cohort. R23 stages the same public-memory action policy for native 16K Qwen while preserving R16's budgets and concurrency. Its first source candidate passed seven CPU tests, but root found that an explicitly accepted all-zero write_rows action was wrongly recorded as an untouched default. Generation acceptance is withheld, and a separate versioned receipt-based fix with actual-controller regressions is being prepared. No R23 model request or GPU change has occurred. Both live studies remain on the reused first-fifteen ARC-2 evaluation inputs; the reserved second fifteen are untouched.

### 2026-10-22 01:19 UTC: five Luna training fits; native run interrupted by host RAM guard

Since the 00:25 checkpoint, R21 Luna has increased from three to five selected full repeatable training fits: 80a900e0, fc7cae8d, 45a5af55, 20270e3b and 7c66cb00. Root checked each selected source against its training and repeatability reports without rerunning query inputs or reading solutions. Three games have captured explicit finishes, up from one. Task 80a900e0 has applied its query and returned a sixth-turn finish that is still awaiting host capture at this checkpoint. Task 20270e3b has applied both query boards. The other tasks continue under the original twelve-turn policy. Two prompt-read failures remain terminal and charged, with no rerolls. Luna remains uncapped; the 01:13 snapshot already contained 942,782 known output tokens and 24 turns over 16,384, with further fifth turns awaiting capture. The improved training-fit count does not establish token efficiency or query accuracy. Evidence: [five selected training fits](/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/ROOT_FIVE_SELECTED_TRAINING_FITS_CHECKPOINT.json) and [live status](/media/jcole75/8T/arc2026-runs/arc2_action_memory_luna_eval15_20261021T2258Z/RUN_STATUS.md).

R16 Qwen advanced from eight to ten attempted tasks and from 68 to 81 settled turns, with two full training fits and two explicit finishes unchanged. At 01:02:20 UTC the host-memory guard observed 3.969 GiB available, below its 4 GiB runtime floor, and stopped the owned server and client. This was a recorded host-RAM guard stop; the GPU still responds. Five tasks were never attempted. The preserved 84 requests contain 81 verified usage records totaling 896,568 output tokens; three interrupted requests have unresolved usage and a combined maximum of 49,152 additional tokens. The total output is therefore bounded by 896,568–945,720, with no fabricated zero usage. The largest verified turn remains 15,683 under the enforced 16,384 ceiling. Root independently confirmed all 198 captured owned identities and six process groups absent. The complete cohort freeze was not produced before shutdown, and a stopped-partial archive/audit is still required. [Process-stop review](/media/jcole75/8T/arc2026-runs/arc2_geometry_16k_eval15_20261021T2056Z/ROOT_NATIVE_STOP_REVIEW.json).

Root corrected the mutable R16 observer, which had incorrectly described the dead client as waiting to start because its old readiness file existed. It now reports stopped_partial_pending_audit, attempted/unattempted coverage and unresolved cost bounds. Its original source is preserved, and the observer is outside the frozen execution pins. No generator file or sampled response was changed. Available RAM remained around 4.9 GiB after shutdown, so no replacement native server has been admitted and no unrelated workload was stopped.

R23's separate v1.2 source repair has passed root's twelve CPU regressions and manifest review. It fixes accepted query-write accounting and strict candidate identity admission while retaining the native budgets and three contexts. It remains source-only pending native preflight, count receipts and an independent live synthetic canary; there is no quality result.

R24 now implements a bounded analyze_training action: execute Python on demonstrations, return an 8 KiB JSON result, and persist up to 4 KiB of public JSON memory for the next fresh turn. It permits at most two consecutive analysis turns before requiring an executable proposal. Analysis cannot select a verified transformation, write query boards or finish the game. The source candidate preserves the R19 post-fit behavior and uses a new saved-state protocol. Root verified all 29 manifested files and independently passed all eighteen synthetic tests, including actual Bubblewrap execution, separate-process memory persistence, reload/replay, failure preservation, query-container isolation and analysis-turn limits. The suite ran in 6.427 seconds; the full copied-source verification and test operation took 9.003 seconds. Candidate-specific schemas passed Python validation; the existing C++ test binary only supports its built-in corpus, so exact native-schema compatibility is still pending. This establishes source/test behavior, not model accuracy or a token reduction. [Root CPU review](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_v11_20261022T0040Z/ROOT_TEST_REVIEW.json).

The R24 design amendment preserves a corrected observation: Luna's expensive 45,077-token third turn on 20270e3b actually achieved a full training probe pass. The new computation tool is a prospective efficiency hypothesis, not a repair justified by calling that turn a failed fit. No query scores have been computed. The reserved second fifteen remain untouched, and the goal remains active.

### 2026-10-22 01:40 UTC: sixth training fit and five finished Luna games

R21 has selected and verified a sixth full repeatable training fit, 2b83f449, on turn six. Its six paid turns used 108,861 output tokens. Five games now have captured actor finishes: 80a900e0, fc7cae8d, 45a5af55, 20270e3b and 7c66cb00. The full run has exceeded one million known output tokens, remains uncapped and is still generating; there is no query score for this panel. Task 20a9e565's sixth actor returned a prompt-read failure and is awaiting task-local paid-failure capture. Its original response and cost will be retained without a reroll.

Root accepted R24's 29-file source for Luna preflight only after its independent eighteen-test CPU run and code review. Thirty additional cases exercised the exact dynamic schemas through the existing custom C++ converter and validator. Twenty-eight matched Python validation; the two failures allowed an 8,001-character analysis source despite its 8,000-character schema limit. Root traced this to llama-grammar.cpp, which deliberately converts repetition maxima above 2,000 into an unbounded repetition. The failed report and source diagnosis are preserved. The Python schema and host executor enforce the limit, and exact presettlement schema validation remains required. No native inference was admitted. [Source acceptance](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_v11_20261022T0040Z/ROOT_SOURCE_REVIEW.json), [native boundary report](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_v11_20261022T0040Z/ROOT_EXACT_NATIVE_SCHEMA_CPU_REVIEW.json).

R25 is a distinct source-staged first-three-task analysis pilot, using six fresh Luna turns per task at most. Its prospective quality and cost signals are fixed against the same three R21 tasks' first six turns, totaling 291,523 output tokens. It will require a five-stage synthetic model canary before real quality actors. Its helper replaces the fragile long SHA/marker code copied by actors with a pinned host reader and a checked JSON transfer envelope. Neither the canary nor quality pilot has started. R21's original helper remains unchanged. [Prospective pilot](/media/jcole75/8T/arc2026-runs/arc2_training_analysis_luna_pilot3_20261022T0130Z/ROOT_PROSPECTIVE_DESIGN.json).

A separate auditor is staging a stopped-partial R16 snapshot and full raw-request/cost reconciliation. Root has not accepted that audit. The native run remains stopped with ten tasks attempted, two selected training fits, five tasks unattempted and three paid calls with unresolved counters. Host available RAM has recovered to about 10 GiB, still below the 16 GiB admission gate. No unrelated workload has been stopped.

For today's actual query-scored evidence, the earlier completed matched Luna study remains 5/19 exact queries and 4/15 whole tasks for executable macros, versus 1/19 and 0/15 for the row editor. Output tokens fell 19.04 percent, while total tokens rose because of extra input context and turns. Those are results on a different panel and must not be substituted for R21's unscored training fits. Useful bounded-Qwen hard-evaluation accuracy and overall token efficiency remain unproven.
