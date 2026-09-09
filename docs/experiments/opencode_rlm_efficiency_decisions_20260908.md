# RLM/OpenCode efficiency decisions — 2026-09-08

The promotion target remains at least 6/15 official top-2 points on fixed random public-evaluation panels, with startup-inclusive completion time at most 1050.266 seconds (17.504 minutes), half the matched original OpenCode baseline. No current candidate demonstrates both requirements. Final held-out confirmation and practical L4 validation are still required.

## Evidence and decisions

| Observation | Evidence | Decision |
|---|---|---|
| Original matched random15: 3/15 points in 2100.533s. Text RLM: 7.5/15 in 7837.533s. | `opencode_matched_random15_final_comparison_20260908.{md,json}` | Text RLM improves this panel's score but fails the runtime target and scores fewer points/hour. |
| Vision finished15/15 with7/15 points in9820.391s. Its first6-point checkpoint was at6177.304s. | `eval_out/opencode_rlm_matched_public_vision_random15_20260908/FIRST_40_PERCENT_CHECKPOINT_AUDIT.json` | Vision finished slower and lower-scoring than text RLM in this comparison. Prefer text for the current efficiency configuration; one seed does not rule out vision generally. See opencode_matched_random15_vision_final_20260908.md. |
| Training-pass-to-stage-end delay is 0.205–0.374s for four long trajectories; source-write-to-host-checkpoint delays were about 3.6–17.2s. | `opencode_matched_random15_early_delivery_runtime_check_20260908.{md,json}` | Retract earlier first-pass-publication proposal as a speed priority: the runner already stops promptly on a verified source. |
| Native compaction generated 1,150,870 tokens, 36.8788% of assistant output, across 110 messages. | `opencode_rlm_random15_final_native_cost_20260908.json` | Continue the queued nonthinking-compaction ablation with root reasoning unchanged. |
| Real local9B helper diagnostic: 90s wall yielded 1/3 final answers; no helper wall yielded 2/3, with one8k length finish. | `opencode_local9b_helper_delivery_results_20260908.md` | A helper-specific wall cutoff can prevent delivery. Preserve failed/partial streams and distinguish timeouts from model mistakes. |
| New matched token waves, both no helper wall: 8192 tokens yielded 2/3 final answers in139.5s;32768 yielded3/3 in221.7s. The formerly truncated task consumed16611 output tokens and216.5s. | `opencode_rlm_local9b_helper_token_budget_20260908.md` | Make the cap explicit and opt-in. Check final hypothesis quality and native Bash outer-timeout compatibility before a public mixed-helper experiment. This is delivery evidence, not ARC score evidence. |

The larger-cap wave was warm-cache and its seeded trajectories differ from the control. Its timing is therefore diagnostic, not an isolated causal speed estimate. Both waves used the same expanded49152-token context per slot, c3, identical question/context per task, and query-free training fixtures. Every delivered final answer was verified in the actual REPL return.

## Execution priorities

The GH200 queue remains vision → all9B publicrandom15 → nonthinking-compaction publicrandom15 →27B pseudocode with matched27B/9B coders → confirmation15 → synthetic owned-server transport canary. Root owns dispatch and GPU lifecycle. Existing active/frozen settings remain unchanged; the new helper budget controls apply only to prepared experiments.

Shared task-slot backfill remains prepared, not an active ARC trial. Its real GPU transport canary is queued after the confirmation run. The current server is owned by a frozen reference; do not graft a second experiment onto it without its planned ownership/admission mechanism.

The full120 reference was deliberately stopped at117/120 by the user, retaining55.5/120 banked points. Do not resume it automatically despite stale goal text. Training panels are reserved for small integration/diagnostic checks; substantive score comparisons use public-evaluation panels. The random15 panel has known prior collection exposure for6tasks, so do not describe it as fully untouched. Separate confirmation remains necessary.

Vast spending is constrained to roughly$5/day going forward. The9/8 allowance has already been exceeded; no additional Vast rental is being started today. Local3090 helper diagnostics are finite and release their model service automatically. No local-model download was needed.

## Outer tool timeout follow-up

The installed local OpenCode binary contains `bashDefaultTimeoutMs ?? 120000` and exposes `OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS`. The measured216.5-second helper exceeds that default. CPU-only delayed-helper native canaries verified final delivery with an explicit 300-second host default while retaining training-only/relay restrictions. The passing native call omitted a per-tool timeout; its helper answer reached the parent after 132.586 seconds. No active solver settings have been modified from this finding. Binary provenance is retained in `eval_out/opencode_local9b_helper_token_budget_20260908/NATIVE_BASH_DEFAULT_AUDIT.json`.

The next mixed-helper pair is prepared separately in `opencode_rlm_helper_model_pair_preparation_20260908.md`. Both arms use the same 27B root and explicit 32k/no-helper-wall budget, changing the helper route only. Frozen argv and imports validated. Dual-server admission and lifecycle remain required, so it is not queued or running.

## Priority update from the completed reference

The fixed-trace sensitivity audit (`opencode_rlm_compaction_time_projection_20260908.md`) puts the first six points at35.02 minutes observed,32.51 minutes after subtracting half of each task's compaction durations, and30.00 minutes after subtracting all of them. Target17.50 minutes remains unmet even under this hypothetical removal. These are not forecasts: root behavior and shared GPU contention can change. Keep the all9B-root and pseudocode/coder comparisons as major efficiency tests; compaction savings are one component.

The metadata audit found only four depth-one helper calls in the completed text RLM reference, all at the90-second wall boundary and with no final content. Partial reasoning was retained; lack of final content does not establish that the root used no helper information. Cheap helpers therefore have little observed call-time share to replace, though successful delivery may change solver behavior. The prepared mixed-helper pair is a secondary hypothesis, not the leading expected runtime fix. The apparent two-stage/four-call mismatch was resolved by checking terminal records: the two-stage count came from an interim 11-task snapshot. Terminal records contain four unique stages matching all four journal calls (360.019 seconds total). This still does not establish a causal wall-speed bound.

## All-9B artifact-delivery failure and next ablation

The half-baseline checkpoint audit for the active all-9B random15 run banks zero points by 1050.266 seconds. This setting therefore misses the target; a final model score is still pending. In two completed native trajectories, permitted tools worked but the seeded `solver.py` was never changed. Both sessions received native compaction continuation text inviting clarification and subsequently ended with an interactive question. The ordering is confirmed in native session metadata, but it is not proof that the continuation alone caused failure: there was no write before compaction either. See `opencode_all9b_public_failure_trace_audit_20260908.{md,json}`.

A new opt-in autonomous artifact contract requires choosing the best supported hypothesis and saving a general solver instead of waiting for user instructions. Native CPU request capture confirms that an additive instructions file preserves OpenCode's provider system prompt and survives summarize/follow-up. A direct build-prompt override would replace the provider prompt and is avoided when no explicit override exists. The active run is unchanged. Prepare a one-factor public rerun plus a two-task local training integration smoke; neither preparation nor synthetic prompt continuity establishes accuracy.

## All-9B terminal result

The frozen all-9B root run is complete:0/15 official points in2832.251 seconds (47.20 minutes), eight unchanged stubs and seven written but training-failing solvers. All15 audits are protocol-clean. Reported usage is at least36,382,521 tokens. This is a failed efficiency configuration, not evidence that9B cannot work as a coder or helper. Prefer the queued27B compaction and pseudocode/coder tests while the isolated autonomous-contract ablation is validated. See `opencode_all9b_random15_final_20260908.md`.


## Live compaction ablation: half-baseline gate

The nonthinking-compaction public random15 arm has missed the joint target for this seed. Its second checkpoint banked 1/15 official top-2 points at 843.892 startup-inclusive seconds. A fresh remote observation at 1142.139 seconds still reported checkpoint sequence 2 and the same canonical submission hash, so it could not have banked the required six points by 1050.266 seconds. This is an immutable-checkpoint timing result, not a claim about final accuracy. Evidence: `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/HALF_BASELINE_GATE_AUDIT.json` and its remote checkpoint receipt. The frozen run remains active to measure final score and the actual compaction-cost change; its settings were not modified.

The next major efficiency comparison remains the already queued pseudocode teacher with matched 27B and 9B coders. The standalone autonomous-contract 9B ablation is staged and independently validated on the GH200, but not dispatched. Its corrected local smoke has one clean training pass; the other task has continued through three native compactions without a durable solver at the audit snapshot. Persistence alone therefore does not yet demonstrate efficient code delivery. See `opencode_local9b_autonomous_smoke_audit_20260908.md`.

The next budget-permitted L4 test is documented in `opencode_l4_next_test_readiness_20260908.md`: a small real-model RLM integration check closes the remaining gap between the proven model server and the model-free sandbox canary. An integration pass is not an accuracy promotion, and a later public15 comparison should use a candidate justified by GH200 score-per-hour evidence. No new Vast resource was launched today.


## Queue revision after the corrected integration gate

Current execution order is active nonthinking-compaction random15 → unchanged pseudocode/coder comparison → autonomous9B random15 → fresh owned-server transport canary. Only unstarted waiting controllers for the old plain-RLM confirmation and old canary were stopped after fresh command/child/marker checks. Their frozen experiment artifacts are preserved with explicit deferral receipts. The replacement controllers are live but wait on honest predecessor terminal evidence and GPU drain; no second model was launched into the active run.

The corrected local integration ultimately delivered two training-verified, protocol-clean solvers in1374.891 seconds startup-inclusive. This clears plumbing, not score or speed, and allows the single-factor public9B ablation to proceed. Both local services released their GPU allocation. Plain-RLM confirmation is deferred until candidate selection; independent confirmation of the eventual promoted configuration remains required.

Final archive transfers now preserve partial rsync progress, use a network-idle limit rather than a five-minute total-transfer cutoff, and write explicit final-archive receipts. The original all9B observer had restarted four times while archiving; it subsequently completed naturally and was not restarted by this change. The repaired observer is used by the newly queued public9B run. No live solver settings changed.


The live nonthinking-compaction arm crossed six points at checkpoint8: **6.5/15 with7tasks complete at 1949.458s (32.49minutes)**. This is about7.2% earlier than plain text RLM's first six-point checkpoint (2101.015s), while still exceeding the 1050.266s target. It is not a final completion-time comparison. The full frozen run continues without score-based stopping. Receipt: `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/FIRST_40_PERCENT_CHECKPOINT_AUDIT.json`.


## Nonthinking treatment verified on actual HTTP traffic

The live wire audit confirms the intended one-factor intervention. At remote Unix1788903361.187,39 captured compaction requests explicitly set `chat_template_kwargs.enable_thinking=false`; all finished naturally with HTTP200, usage and no reasoning deltas. They used1,314,528 prompt and51,112 completion tokens. The296 captured root/tool requests retained reasoning;285 finished with tool calls and11 reached the32000-token output limit. They used4,604,311 prompt and1,229,356 completion tokens. All32 observed post-compaction continuations resumed reasoning, with30 subsequently issuing tools. This verifies treatment plumbing and continued work, not final accuracy. The39 compactions'1040.44 summed request-seconds and root requests'21053.52 summed seconds overlap across concurrent tasks; they are not run wall time or GPU-seconds.

The largest remaining output cost is root reasoning. The11 length finishes are explicit truncation events despite the absence of task/run wall deadlines; do not describe the run as having unlimited output or all natural model finishes. Prioritize the already queued pseudocode/coder handoff for restructuring that work. Audit receipt: `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/TREATMENT_PLUMBING_AUDIT_20260908.json` (SHA256 `4bc194f9b92b950da52bf6c82f4bcd0d983d63aadb461fd3cf5f7a075d244012`).


## Local inventory-only diagnostic rejected before GPU launch

The completed d4c90558 local9B trace used no persistent REPL and no helpers:32 Bash calls launched fresh Python processes, with7 reads,1 glob and1 edit. It continued stateless shape/geometry/noise analysis after compaction. Therefore the proposed state-inventory-only paired diagnostic was prepared but not dispatched; there was no persistent namespace for it to recover. The next relevant intervention is a first-class persistent analysis tool with measured adoption, not merely a ledger prompt. Existing training integration remains2/2 clean but gives no public accuracy claim.

A fresh read of the4xL4 native-original records also requires a qualification to the readiness note: all15 task groups contain explicit timed-out stages,14 leave stubs, and the protocol had `stage_timeout=1200`, `no_task_timeout=false`. The1/15 banked score at2291.661s is a censored checkpoint, not a natural-completion throughput baseline. Further correction/receipt binding is in progress; do not compare that clock as an uncapped control against the GH200 runs.


## 22:38 UTC — native REPL diagnostic launched after environment correction

The original local native/control pair never reached model requests: systemd-parent Bubblewrap loopback setup failed with RTM_NEWADDR EPERM. Both runs are explicitly marked integration-invalid; zero evaluator exit codes are insufficient evidence. A detached Codex-parent launch passed a full CPU native tool canary without changing sandbox or security policy. The corrected finite pair is running from `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_pair_20260908_fixed`, controller PID 1036754, native generator PID 1038766. Its post-run gate now requires actual stage usage and rejects sandbox startup errors before advancing to the cold-server control.

The native arm uses two public-training tasks, Qwen3.5-9B Q4_K_M, c2, root context65536/out32768 with no task deadline. First task 332efdb3 completed and training-verified at 115.35 seconds; d4c90558 remains active. Early tool traces still used ordinary Bash/Python rather than the native REPL. These are adoption diagnostics, not public accuracy or a matched speed win. The new dashboard `/api/local9b-native-repl` exposes the corrected pair with null official scores and preserves current public-evaluation placement.

GH200's frozen nonthinking-compaction random15 remained at 10 completed tasks and 6.5/15 banked official top2 at the 22:36 observation; the runtime target has failed. Its active generator and downstream queue remain untouched. The stopped full120 reference remains stopped. No new Vast rental or Uno model download was launched.


## Native REPL interface clarification queued

The initial native arm's first task training-passed in115.35s using Bash-mediated REPL; no native tool calls appeared in the early two-task traces. A separate `--rlm-native-repl-prompt direct` ablation now replaces the conflicting Bash example with the native API, preserving the tool, budgets and protocol. Its finite controller1049606 is queued after the entire existing native/control pair1036754, then GPU drain. It remains a two-task public-training adoption check. See `opencode_native_repl_direct_prompt_20260908.md` for frozen hashes, controls and validation. The active experiments are unchanged.

The GH200 tail metadata audit found40 persistent cells and70 compaction messages across five unfinished tasks, all still seeded stubs at its snapshot. Several tasks had recent activity; quiet tails remain indeterminate. Input tokens dominated count, but that is not a latency estimate. A bounded semantic review is following to distinguish exploration from repeated analysis. The already-queued pseudocode/27B-vs9B-coder comparison remains the main larger efficiency intervention.


At22:55–22:58UTC, the dedicated GH200 server generated92,997tokens over181.138s (513.4aggregate tokens/s), with5active and0waiting requests at both endpoints and KV usage16.6–19.9%. These are server-wide root-plus-compaction counters, not a per-task speed benchmark. Prompt token counters include cache reads. This confirms active decode throughput; the five long-tail stubs are not explained by an idle GPU. Receipt: `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/LIVE_SERVER_THROUGHPUT_20260908.json`.


## Native diagnostic final and cache-inclusive accounting

The corrected native appended-prompt arm completed2/2training-verified in1632.636s (27.211min), with0native toolcalls. The firsttask diduse Bash-mediatedpersistentREPL. The matched disabled-toolcontrol isrunning; its firsttask training-passed at31.03s. The direct-interfaceprompt arm remainsqueued afterthewholepair. No matchedspeedwin orpublicaccuracyclaim exists. See `opencode_native_repl_appended_result_20260908.md`.

SQLite assistant-message accounting independently reconciles native totals at2,724,362 tokens:269,740uncachedinput+2,335,132cachedinput+119,490completion. The dashboardnowagrees andpreservesknowncachedcountswhen finalrecordsreplacepartialstreams. Prior record-only389,230 excludedcachedinput; rawstreams canomitcompaction. Metrics remaincompleted-message lowerbounds becauseinterruptedfinalgeneration canlackusage. Scoresandwallclocks areunchanged.

The queuedGH200 pseudocode/coder bundle passedremotehashchecks andread-onlypreflight. Its controller remainswaitingforthe current nonthinkingrun; reasoning/outputbudgets andlabelsafehandoff remainintact. The coder arms intentionallycompiletheteacherpseudocodeusingnormalcode-generationtools, without anadditionalRLMexternal-contextmode. This is documented; nofuturestageisclaimedinference-validatedbeforeactualdispatch.


## Matched local pair completed; direct-interface follow-up started

Both arms passed2/2public-training tasks. Native appended prompt took1632.636s versus536.784s for the matched disabled-tool control:3.04x slower, with119,490 versus38,693 measured completion tokens. It made0native toolcalls, so it is not promoted. Cache-inclusive completed-message totals were2,724,362 versus707,937. This is one paired diagnostic, not a public score comparison or replicated effect estimate. The direct-interface follow-up reached model readiness and started generator1063548 after the pair terminated; frozen settings and baseline artifacts were preserved. The GH200 reference advanced to12completed tasks and7.5/15bankedpoints, while still missing the runtime target.

## Fixed-budget checkpoint review, 23:22 UTC

The nonthinking-compaction arm has 13 of 15 tasks complete and 7.5 official top-2 points banked. Immutable checkpoints show 1.0 point by the 1050.266-second target, 6.5 points by the 2100.533-second original baseline completion time, and still 6.5 points at both one and two hours. It reached 7.5 points later. This supports reducing delayed artifact delivery and long tails; it does not meet the half-time goal. At the original baseline time the saved predictions contain more points than the original run (6.5 versus 3.0), but full-run completion remains pending.

The audit uses fixed reporting budgets, not a stopping rule chosen from public labels. Generation, selection, and scheduling were unchanged. Source receipts and hashes are in `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/FIXED_BUDGET_CURVE_AUDIT_20260908.json`.

## Direct REPL diagnostic completed; server metrics repaired

The direct native REPL prompt produced eight successful native cells across two public-training tasks; both tasks verified. Startup-inclusive wall was 429.354 seconds versus 536.784 seconds for the disabled-tool control, but 42.251 seconds of the difference came from readiness. Post-readiness wall improved by 13.346%, with mixed per-task results. Cache-inclusive completed-message tokens were 493,075 versus 707,937. This is an adoption diagnostic, not evidence of public-evaluation accuracy or a replicated causal speed gain. See `opencode_local9b_native_repl_direct_comparison_20260908.md`.

The local observer previously rejected single-arm public plans for server metrics, even though scoring supported them. Its existing attribution checks now also accept `public_eval_single_arm`; 22 focused tests passed and standalone GH200 probes returned attributed counters. Only local read-only observers were restarted. Intermittent remote probe failures remain explicitly unavailable rather than being reported as zero; counter data stays separate from completed-task token totals. Receipt: `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/METRICS_REPAIR_RECEIPT_20260908.json`.

## 27B autonomous artifact instruction queued

The matched 27B autonomous-artifact-contract follow-up is now actually queued as controller PID 197017. Its copied runner waits for the existing synthetic canary's `TERMINAL.json` and successful transport receipt, then for an empty GPU. Root review caught and corrected the predecessor marker mismatch before launch; the live predecessor controllers were unchanged. The remote frozen manifest passed verification, source server image/command/mounts matched, and the dashboard reports a valid queued dispatch. The active nonthinking run was preserved.

Treatment manifest: `87206ee1b57d9956bd92406480fc58a2af9bf10ca6bebdac1356d53366de92c0`. Plan: `777d360fcb825e264a911541a0b3228f765d1a52f4ec50da97e5c70a15378647`. Inference has not started for this treatment. The later confirmation panel is still required before promotion.

The user requested a bounded Uno diffusion-acceleration trial. A pinned released Qwen3-8B model/adapter download was started on 8T for a local 3090 smoke, with isolated runtime preparation. No Uno GPU inference or trained adapter result exists yet. The GH200 queue and Vast budget were preserved.
