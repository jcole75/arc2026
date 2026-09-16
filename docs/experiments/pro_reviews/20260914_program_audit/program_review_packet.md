# OpenCode ARC harness research: independent program review

Review date: 2026-09-14. The user requests GPT-6 Pro through the ChatGPT website to replace Luna subagents for trace audits, results analysis, and experiment recommendations.

Please independently audit this research program and the old goal below. We want useful criticism, not agreement or a generic checklist. The packet contains selected reports and an actual verifier implementation excerpt; it does NOT contain every raw trajectory. Do not claim to have audited all traces or independently rerun these results. Cite section/file and distinguish directly supported facts from inferences. You can request a bounded raw-trace batch if necessary.

Questions:
1. Are the audits productive and productively used? Identify real discoveries, mistaken interpretations, wasted review work, and missing decision links.
2. Is the current goal well designed for improving correct ARC test outputs per startup-inclusive hour on GH200 and then four physical Kaggle L4s? What should change now?
3. Rank at most TWO next experiments after the already frozen tool-visibility control/treatment pair. For each give the observed mechanism, exact minimal intervention and control, charged overhead, falsifying outcome, paired-seed/independent-confirmation plan, and what decision it enables. Check for ideas already tested.
4. Recommend a practical Pro review protocol that maintains trace/provenance quality without becoming an endless exhaustive-reading project. Distinguish an automatic census from genuine content review. Explain whether/when complete semantic review of every unique trace pays for itself.
5. Challenge the primary agent's analysis below. Point out selection bias, stochasticity, deadline/clock confounds, and statistical overstatement.

Current facts and primary-agent assessment (fallible; audit them):
- Active GH200 experiment: 30 public-evaluation tasks, 43 test outputs, c15 continuous admission, Qwen27B NVFP4/vLLM, startup-inclusive 3600-second budget; individual tasks are censored by the outer run budget. Separate 30-task exposed development panel and unexposed confirmation are essential. No test-answer labels are supplied to generation or live scheduling.
- Three paired admission seeds: challenge 9,10,9 correct outputs vs visible-size 11,10,8. Aggregate 28 vs29 over three one-hour runs: +3.6%, one win/tie/loss. The reported cluster interval conditions on those three seeds, not a seed-population CI. No promotion.
- Prompt c16 single-run results: short8/43, legacy repeat12/43, stripped-boilerplate repeat8/43. A first stripped attempt had an infrastructure timeout and is excluded as a complete-hour comparison. These do not prove longer/shorter is better; effective legacy system text is about9876 characters, not10000 tokens.
- c15 exact repetition guard: base9/43, guard12=10/43, guard24=8/43. A call-specific loop-recovery message then got11/43 vs guard12's10/43, same one-hour budget; six recovery stages, two eventual solves already correct in control, four censored. No replicated audit-led improvement yet.
- Actual trace work identified repeated no-write loops, reasoning omitted from event logs but present in SQLite/HTTP, truncated requests/helper calls, code left in reasoning instead of solver.py, and unused exposed tools. These are useful observations; many reports instead mainly enumerate hashes/row counts and still leave full semantic coverage open.
- An audit recommended a mandatory final model-facing test because all observed direct tests failed. Host execute_task_solver already restores protected fixtures and verifies FINAL source, then executes test inputs only if training passes. All9 correct outputs in the reviewed seed3 control were host-training-passing. The primary rejected a redundant mandatory model step; earlier failed-verifier feedback could still be useful. See code below.
- Reading archived SQLite evidence altered WAL/SHM files; sources were restored and checks now use disposable copies. This consumed recovery time without changing solver scores.
- One selected censored task had complete transform code inside saved reasoning about5min before cutoff. Offline training-only replay passed3/3, separate host-only score was1/1. It was NOT scored during the run. Five fenced candidates across12 selected run-task cases, only one training-valid. Candidate escrow at a tool/compaction boundary is a hypothesis, not proven gain.
- Generic Hodel DSL exposure showed no primitive invocation in available event scans; full HTTP/reasoning semantic audit incomplete. Library exposure alone did not establish use or benefit. Current compact ARC skill and native failed-verifier feedback prototypes exist but lack matched current-panel inference.
- Already frozen/active pair removes unused grep/skill/todowrite tool definitions, leaving bash/edit/glob/read/task/write; retains same9876-char system. Do not suggest changing the active pair. The control's startup overlapped copying an old archive for~225s, an explicitly recorded possible timing confound. No measured slowdown attribution. No more bulk remote copies during it.
- The primary's concern: review work is often larger than the interventions, adds unbounded coverage debt, duplicates observations, and lacks reviewer-cost accounting. Primary validation has stopped bad recommendations but does not itself demonstrate score gains. We need a finding-to-decision-to-measurement ledger, bounded review rounds, and empirical falsification.
- Keep GH200 useful with one queue owner and pre-frozen successors. Vast paused. Kaggle limited to2 hours total four-L4 wall time per Chicago day. Current ongoing tests must continue. September20 is a research decision checkpoint, not a verified competition deadline in this packet. No renewed broad training/DRM sweeps.

Provide your conclusions, not a restatement of this packet.



---
## Evidence 1: goal-objective.md
SHA256: 76421e1d03660b4cb25e2808e78aa72ca42e4db720eb8c5ce73294937e4d12bc

# OpenCode harness optimization: maximize correct ARC outputs per hour

Replacement goal requested September 13, 2026. The previous competition goal is preserved exactly in [the archive](goals/archive/arc_competition_goal_20260913_before_harness_rewrite.md), with a checksum receipt and the prior app-goal snapshot beside it. Read this full goal at each continuation. Preserve the current running and queued experiments and their immutable configurations.

Improve the OpenCode/RLM ARC harness so that it produces more correct outputs within a fixed wall-clock budget. The primary objective is **official top-2 correct test outputs per startup-inclusive hour on fixed hardware**, with top-1 and fully solved tasks reported alongside it. We expect the competition budget to prevent completing every item: choosing which tasks to start, continue, retry or defer is part of the solver. Optimize the entire pipeline, including selection, prompts, tools, skills, reusable code, reasoning, verification, scheduling and serving. Prompt shortening alone is not the objective.

Seek an initial replicated improvement of at least **25% more correct outputs at the same charged time**, or **20% less time to reach the same score**, over a fresh reproducible control. Pursue larger gains, including 2x throughput, when evidence supports them. Treat these as engineering targets, not evidence from one favorable seed. A smaller confirmed improvement remains useful if it adds net correct outputs to the full competition entry. The former 40%-at-half-time and gold-score targets are background ambitions rather than gates that prevent useful harness work.

1. **Establish and preserve the comparison.** Finish the short-prompt, legacy-repeat and stripped-boilerplate arms already queued. Use their actual captured prompts and effective runtime settings. Audit the historical c15 result and repeat its configuration when it is the strongest candidate control; do not treat the single best historical run as its expected score. Compare prompt or library changes with model, quantization, serving engine, concurrency, task order, panel, seed schedule and charged clock held fixed. Test concurrency and serving separately. Keep at most two active experiment families: solver interfaces/libraries, and task selection/compute allocation. Finish useful comparisons before proliferating variants.

2. **Research while experiments run.** Use GPU runtime to read primary empirical papers, official implementations and relevant negative results on agent interfaces, program synthesis, skill retrieval/library learning, test-time search, uncertainty, scheduling and adaptive compute. Maintain an evidence-to-experiment ledger: source and version; benchmark/model; isolated treatment and baseline; measured outcome; sampling/uncertainty; compute actually charged; leakage or oracle assumptions; relevance to our bottleneck; smallest useful experiment; acceptance/rejection criterion. Read methods and ablations before adopting a headline. Check existing project results before proposing a supposedly new idea. Turn promising findings into executable, bounded tests, then incorporate only improvements supported by our measurements. Keep a prepared successor while a GPU run is active; do not wait for the entire queue to finish before doing research or implementation.

3. **Audit every trace.** For every run in this program, review every available task trajectory, including successes, failures, errors, aborted attempts and incomplete tail tasks, plus their root/helper calls. Start with the current prompt arms and historical controls used in comparisons. Inventory trace files, sizes, hashes and truncations; record coverage by task, stage and request range. Read long traces in complete sequential chunks. Exact duplicated payloads may be read once with all occurrences linked; do not substitute a few sampled successes, token statistics or summaries for coverage of the unique trace content. Missing/truncated evidence is an explicit audit gap.

   The primary agent may use **Luna sub-agents** for parallel trace review, assigning disjoint, bounded task groups within available agent slots. They should inspect the actual model-facing system and task prompts, tool definitions, reasoning/output, tool calls/results, generated code, training-verifier feedback, repair/rescue, RLM calls, compaction, stopping behavior and timestamps/token usage. Each finding must identify concrete evidence, the suspected mechanism, affected frequency, estimated avoidable cost where measurable, a general fix and an experiment that can falsify it. Reviewers should look for repeated reads and environment discovery, redundant tests, reimplemented primitives, misunderstood APIs, overwritten useful candidates, misleading feedback, fruitless loops, premature stops, and useful late reasoning that a proposed timeout would destroy. The primary agent validates important findings against source traces and implementation, consolidates duplicates, and chooses follow-up tests. Record review cost separately from competition inference cost. Audit during a run as traces accumulate and complete it after termination. Already-frozen independent successors may proceed while the audit finishes; promotion or follow-ups based on audit findings require the audit evidence.

4. **Improve the model's working interface.** Give it a compact, accurate contract for available data, `transform(grid)`, saving candidates, running the training verifier and finishing a task. Measure repeated discovery before deciding what to preload. Test concise structured verifier feedback, persistent REPL state, combined write/test operations, cached unchanged observations, bounded output and compaction that retains hypotheses, candidate code and decisive feedback. Inspect the forwarded HTTP payload, not only the configured prompt. Avoid arbitrary reasoning ceilings or universal early-write/repair cutoffs unless paired score-time evidence supports them. Separate implementation defects from deliberate policy limits. Preserve candidate checkpoints before risky revisions and stops.

5. **Test skills and skill libraries explicitly.** Distinguish procedural guidance from executable helpers. Audit the existing ARC skill and its earlier evaluations, then compare a minimal contract, compact general skill guidance, and task-relevant retrieved skills. Use concise trigger descriptions, prerequisites, input/output contracts, failure conditions and examples. Test loading a small relevant subset versus no retrieval; account for retrieval latency, added prompt tokens and distraction. Mine reusable procedures only from designated development traces, with provenance and independent validation. Freeze the library and retriever before confirmation; prevent evaluated-task solutions or task-specific patches from entering them. Measure actual use, correct use, avoided code/tool work and downstream correct outputs. Plausible prose or frequent invocation is not proof of value. Prune or revise skills that cause negative transfer.

6. **Test callable ARC primitives and reusable programs.** Prioritize a controlled test of [Michael Hodel's ARC DSL](https://github.com/michaelhodel/arc-dsl). Pin the source revision/license and expose only generic primitives, required types/constants and concise API documentation with synthetic examples. Do not expose the repository's task-indexed solver programs or solved-task examples to held-out solvers. Start with an optional Python-importable library so ordinary Python remains available. Compare no library, primitive access with concise docs, and later a small retrieved library of higher-level compositions. Check grid/list/tuple/set conversions, coordinate conventions, background assumptions, ordering/determinism and sandbox imports before inference. Measure whether primitives reduce generated code, reasoning tokens, implementation errors or time to useful verification. Do not require the model to use an unfamiliar DSL or dump the entire API into every prompt without testing that choice.

7. **Identify tasks worth spending time on.** Optimize expected *new correct outputs* per incremental compute under the current model, harness, remaining budget and shared GPU capacity. Start with inexpensive visible features and compare them with brief model forecasts or bounded probes. Candidate features include grid sizes, numbers of examples/objects, output-shape evidence, transform-family or skill matches, candidate validity, training fit/progress and candidate agreement. Treat these as hypotheses, not trusted confidence measures. Compare against challenge order, seeded random order, visible-size ordering and uniform allocation. Charge feature extraction, model screening, probes, retrieval and resumption to the same clock. Evaluate selecting tasks, ordering them, deciding repair versus fresh samples, and deciding when to resume or defer work as distinct interventions. Preserve a measured exploration allowance so an overconfident screen cannot silently exclude whole task families. Never use runtime query correctness, task-ID lookup or knowledge of a historical solution to schedule the scored run.

   Fit and calibrate any learned selector only on designated development tasks and their historical outcomes; use task-disjoint folds and preserve the fixed holdout30 exclusion. No confirmation-task labels, outcomes or derived task-specific features may enter selector training. A censored or never-started task is not established unsolvable. Use survival/censoring-aware estimates or report the missing outcomes explicitly. Trace replay estimates are preliminary because a changed schedule changes queueing and token trajectories; confirm a promising policy with prospective inference. Report selection precision, missed solvable tasks, coverage and calibration, but promote on net score-time gain after screening cost.

8. **Use experiments that resemble competition admission.** Use fixed 30-task public-evaluation diagnostics with more tasks than slots and continuous admission. Keep all panel outputs in the score denominator even when tasks are skipped or unfinished. Use simpler ARC items only for API/mechanism smoke tests. Maintain task/content exposure records; the currently exposed diagnostic panel is development evidence, not fresh confirmation. Repeat promising comparisons on at least three paired seeds where feasible, interleave run order, show every seed, and use task-clustered uncertainty. Freeze the policy before a separate, genuinely unexposed confirmation15; audit the panel's history before calling it independent. If results remain dominated by one or two tasks or by seed variation, report inconclusive and add the most informative replication rather than declaring a winner. Do not restart the stopped full-120 experiment without a new instruction.

9. **Account for the complete clock and deployment.** Charge model startup/warmup, prefill/decode, selection, helpers, tools, verification, repair, queueing, switches and cleanup to one monotonic budget. Keep slots productively occupied while eligible work remains. Separate run-level queue wait before admission from within-run costs, and include the latter. Preserve valid predictions atomically as they arrive; test deadline cancellation, process-tree cleanup and final output integrity. Report total and per-task tokens, completed/censored coverage, time to first candidate/verification/correct output, tool/helper time, peak memory, preemptions and aggregate score-time curves. Fewer tokens or higher tokens/second is useful only if it improves the outcome under the charged budget.

   Prefer GH200 and the local RTX 3090 for development, with one GH200 dispatch owner and useful queued successors. Do not interrupt unrelated workloads or run filler just to show utilization. Use calibrated trace replay and resource constraints to approximate relevant L4 behavior; label projections and their error, and do not present GH200/MIG or a 3090 as four physical L4s. Vast remains paused. Kaggle testing is authorized for at most **two hours of total four-L4 wall time per America/Chicago calendar day**, including startup, failures and cleanup; record daily use before dispatch. Validate promising policies physically within that allowance. Preserve the 12-hour offline competition constraint and reserve cleanup time. Competition submission authorization is separate.

10. **Integrate and decide.** Keep the strongest reproducible existing entry and ongoing baseline recovery intact, without letting that work block harness research. When testing an OpenCode residual after the primary, prioritize incremental coverage and account for primary time displaced and model-switch cost. Compare a deployable top-2 merge policy with the protected primary at the same full budget; an oracle union is diagnostic only. Maintain the dashboard's current run/queue, loading/inference phases, official scores and score-time curves, provenance, actual prompts, boards, predictions, errors, tokens and audit status. Document the decision changed by each experiment, including negative results. Do not resume unrelated DRM, model-training or broad model/encoding sweeps without a concrete harness bottleneck and a bounded justified test. Retain the September 20 research checkpoint; assess the evidence then and explicitly propose continuation, a narrower direction or stopping. Claim success only after replicated harness gains, independent confirmation and measured four-L4 feasibility; distinguish those from an externally scored competition improvement.

Initial work order: finish the prompt comparisons; audit all their traces and the relevant historical controls with Luna assistance; establish the replicated baseline; prepare the generic-primitives/no-primitives comparison and a separate skill-retrieval comparison; develop task-selection baselines from disjoint historical data while those run; prospectively test the most promising combined policy. The [initial research ledger](opencode_harness_research_ledger_20260913.md) supplies starting sources and explicit caveats. Update it as evidence changes priorities.


---
## Evidence 2: opencode_visible_sjf_three_seed_decision_20260914.md
SHA256: 5c6c3c0eb7e730e45e7f16f035fcd358becea980ad047c2e4733156a8a8155a8

# Visible-size admission: three paired public30 development runs

The [fail-closed terminal receipt](opencode_visible_sjf_three_seed_terminal_20260914.json)
verified six sealed runs against one content-hashed 30-task/43-output panel,
each arm's own 3,600-second startup-inclusive cutoff, frozen plan identity,
local host-only scoring, and matching pre/post stop output hashes. This is
the **exposed public-evaluation diagnostic panel**, not an unexposed
confirmation or a Kaggle result.

| Seed | Challenge order top-1/top-2 | Visible-size top-1/top-2 | Returned tasks, challenge / size | Size minus challenge |
| --- | ---: | ---: | ---: | ---: |
| 20260910 | 9/43 · 9/43 | 11/43 · 11/43 | 12 / 15 | +2 |
| 20260911 | 10/43 · 10/43 | 10/43 · 10/43 | 15 / 12 | 0 |
| 20260912 | 9/43 · 9/43 | 8/43 · 8/43 | 21 / 13 | -1 |

Across three charged run-hours, visible-size order produced 29 versus 28
correct top-2 outputs (9.67 versus 9.33 per hour, +3.6%). It yielded 20
versus 16 fully solved tasks across runs, but official output-weighted score
remains the primary objective. The task-cluster bootstrap conditional on
these three seeds gives a mean +0.33 output per run with a 95% interval
[-4.67, +5.00]; it does not quantify across-seed uncertainty. One seed won,
one tied, and one lost.

The visible-size arms reached their paired control's final score at least
20% faster by conservative checkpoint bounds on the first two seeds. On the
third seed they never reached 9/43, so that speed result did not replicate.
At 40 minutes across all three runs the recorded checkpoints show 23 versus
19 correct outputs for size versus challenge; at 50 minutes 27 versus 23;
and at the full hour 29 versus 28. These are fixed-clock development
descriptives, not interpolated solve times or a new early-stop policy.

The first 15 planned admissions do not support a simple "small means more
solvable" story: size order yielded 7/22, 6/22, and 5 outputs on the three
seeds' first waves, compared with challenge order's 8/24, 7/24, and 5.
The earlier speed effect is consistent with turnover and later admission,
but the third seed had fewer returned tasks under size order. Censored or
unstarted tasks are not labeled unsolvable.

A separate [runtime association receipt](opencode_visible_size_returned_runtime_20260914.json)
compares visible cell count with observed task seconds within each sealed
arm. Spearman correlations span -0.21 to +0.12 across the six arms (12–21
returned tasks each), with no stable positive association. This is only a
returned-task diagnostic: selection and the one-hour cutoff hide durations
for censored tasks, and the six arms reuse the same task IDs. It does not
prove size is uninformative for all tasks or for a different solver.

**Decision:** retain challenge order as the control and do not promote the
visible-size heuristic from this evidence. Continue the already queued
tool-visibility interface pair unchanged. Audit the remaining order-run
traces to locate the third seed's lost coverage and decide whether a
different task-selection/compute-allocation mechanism merits a separate,
predeclared test. Any candidate still needs independent confirmation and
physical four-L4 timing before a competition claim.



---
## Evidence 3: opencode_c15_guard_terminal_comparison_20260914.json
SHA256: bb846c0f8094cd1bf8598f9f5bbdd9d721f78f348bcfa6179bfe742f388ff70d

{
  "budget_seconds": 3600,
  "caveat": "Three single stochastic executions; score differences are not estimated causal treatment effects. Guard24 had an observer gap after 2191 seconds, so exact time of its last hit is unknown.",
  "panel_queries": 43,
  "panel_tasks": 30,
  "runs": [
    {
      "actual_elapsed_seconds": 3722.579917907715,
      "complete_tasks": 12,
      "host_score_written_after_cutoff": true,
      "last_in_budget_host_checkpoint_seconds": 3599.495857000351,
      "last_in_budget_observed_top2_hits": 9,
      "natural_completion": false,
      "pre_post_cutoff_identical": true,
      "run_id": "opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1",
      "terminal_records_file_sha256": "c5626d854c4e26c60744443d4fc2b9f0bf67dc0941fba613a6776b551996b7ba",
      "terminal_status": "budget_censored",
      "terminal_submission_file_sha256": "68187a87eacd143dc828d7bf67555db90f32f14df65092e81963e49c7ad2a654",
      "top1_hits": 9,
      "top2_hits": 9
    },
    {
      "actual_elapsed_seconds": 3603.7959475517273,
      "complete_tasks": 13,
      "host_score_written_after_cutoff": true,
      "last_in_budget_host_checkpoint_seconds": 3048.0441193580627,
      "last_in_budget_observed_top2_hits": 10,
      "natural_completion": false,
      "pre_post_cutoff_identical": true,
      "run_id": "opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1",
      "terminal_records_file_sha256": "2fdb4d2c0148bd8f1557500af62dd894bab99660707469faf24e9be0da45fb31",
      "terminal_status": "budget_censored",
      "terminal_submission_file_sha256": "9397a7a66d08c7e42ac454cd76457a3178f945132b11a7a78f3c16004aba5909",
      "top1_hits": 10,
      "top2_hits": 10
    },
    {
      "actual_elapsed_seconds": 3603.5116646289825,
      "complete_tasks": 13,
      "host_score_written_after_cutoff": true,
      "last_in_budget_host_checkpoint_seconds": 1616.0839438438416,
      "last_in_budget_observed_top2_hits": 7,
      "natural_completion": false,
      "pre_post_cutoff_identical": true,
      "run_id": "opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1",
      "terminal_records_file_sha256": "92a2135369da6361387e24e3b2509f42afd532feca0ce31885dfc80fb1ac7ba2",
      "terminal_status": "budget_censored",
      "terminal_submission_file_sha256": "543b54aae2dd45239573e8599355bdf5c84a5f4d6f6f8fca2b93b4b365ca9f13",
      "top1_hits": 8,
      "top2_hits": 8
    }
  ],
  "schema": "opencode-c15-control-guard-terminal-v1"
}



---
## Evidence 4: opencode_c15_loop_recovery_terminal_20260914.md
SHA256: b5142f4e392b635fff194bebc325207edd46c892414141c3a54eea8ef3769334

# Call-specific loop recovery: terminal c15 diagnostic

The [sealed host-score receipt](opencode_c15_loop_recovery_terminal_20260914.json) compares the frozen guard-12 control with its call-specific recovery-message revision on the same exposed ARC-AGI-2 public30 panel (43 test outputs), seed, challenge order, NVFP4/vLLM server, 15 slots, and 3,600-second startup-inclusive limit. Both runs ended `budget_censored`. This is one development-panel seed, not independent confirmation.

| Arm | Top-1 outputs | Top-2 outputs | Tasks returned | Charged time |
| --- | ---: | ---: | ---: | ---: |
| Guard-12 control | 10/43 | 10/43 | 13/30 | 3,603.80 s |
| Call-specific recovery message | 11/43 | 11/43 | 13/30 | 3,603.74 s |

The +1 top-2 output is below the preregistered 25% same-budget gain. The checkpoint intervals do not establish a conservative 20% faster time to ten outputs: control crossed ten after 2,130.00 and by 3,030.38 seconds; treatment crossed ten after 2,213.33 and by 2,434.32 seconds. Exact crossing times within those intervals were not saved.

The completed-record summary alone showed two triggers, but a read-only [scratch inventory](opencode_c15_loop_recovery_scratch_20260914.json) found **six saved recovery stages**: two completed tasks and four censored ones. `a395ee82` finished 1/1 correct after a `solver.py` write in its recovery stage; `269e22fb` finished 2/2 correct after a recovery-stage write at its 21st deduplicated tool call. Both were also fully correct in the control, so neither accounts for the net gain. The four censored recovery stages (`271d71e2`, `35ab12c3`, `58f5dbd5`, `da515329`) show no completed `solver.py` write in those stages. `58f5dbd5` was 1/1 correct in the control and unreturned in the treatment; the recovery trace's long no-write continuation makes it a priority for causal inspection, but it does not prove the message caused the loss. The other task-level changes are `247ef758` improving 1→2 outputs and `7666fa5d` changing unreturned→1. Stochastic trajectories or capacity reallocation remain plausible.

The six copied task trees total 189 hashed regular files; the inventory preserves every path, size and SHA-256, stage-event line, tool-call ID deduplication, and incomplete `step_finish` reasons. This is structural coverage of the six recovery stages, **not** a full content audit of their reasoning, all stage files or forwarded HTTP root/helper traffic. The other 22 archived scratch tasks and two absent task trees also remain outside this focused inventory. No query labels were provided to the solver or used in the copied scratch review.

Focused content review sharpens the tradeoff. `58f5dbd5` entered recovery with a detailed training-derived square/pattern hypothesis and a one-cell anomaly, then spent roughly 964 saved stage seconds on re-reading and three bash probes; two probes raised Python exceptions, and no solver write followed. A [focused control/treatment trace comparison](opencode_58f5dbd5_control_recovery_trace_compare_20260914.md) found the trajectories had already diverged in the earlier ordinary rescue stage: control wrote a candidate on its one call, while treatment made 28 calls and wrote none before the new call-specific message appeared. This limits causal attribution; compact failed-probe feedback and candidate checkpointing remain hypotheses. Conversely, `269e22fb` continued through 20 tool calls after recovery began, discovered an orientation rule, and wrote `solver.py` on call 21 before its 2/2 host result. A short universal recovery deadline would have risked that useful late write. These are specific saved-stage observations, not a complete model-reasoning audit or measured time saving.

The frozen manifest differs only at `PLAN.json` and `src/modules/opencode_arc_efficiency.py`. The detector and threshold are unchanged, but the revised message both identifies the repeated call and omits the guard's older schema/REPL reminders. Thus even a replicated score gain from this bundle would identify the whole message revision, not call identification alone. Retain the original guard as the control, complete the censored recovery content audit, and do not add this message to a competition policy on this evidence. A future isolation test would keep the original contract sentences and add only the call identification, then compare paired startup-inclusive score curves.

The third admission-order seed is running/queued separately and remains the next scheduled scored comparison. No new GPU run was dispatched for this report.



---
## Evidence 5: opencode_challenge_seed3_trace_consolidation_20260914.md
SHA256: 55158ff41e4fb73838644ce657c39b6e0a869a0287b0a141f93a4ee3783abbcc

# Seed-3 challenge-order trace audit: primary-agent reconciliation

The sealed run `opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1`
returned 21 of 30 tasks and 9 of 43 official-equivalent top-2 correct test
outputs in its own startup-inclusive one-hour budget. This is an exposed
public-evaluation development panel, not an independent confirmation or a
Kaggle score. The [A](opencode_challenge_seed3_trace_a_20260914.md) and
[B](opencode_challenge_seed3_trace_b_20260914.md) reports assign disjoint sets
of 15 task IDs. They inspect the scratch event streams, persisted OpenCode
SQLite rows, and forwarded HTTP captures. Their machine-readable receipts
enumerate individual files, requests, hashes, partial bodies, and missing
tails. The sealed SQLite archive was checksum-verified again after the audit:
90 of 90 files still equal its original manifest. The archive recovery is
documented [separately](opencode_sqlite_archive_recovery_20260914.md).

## A crucial verifier distinction

The reviewers found 18 direct model-facing `tests.py` calls across the 30
tasks; each returned a training failure, and several final source edits were
not directly retested by the model. That finding is real, but it does **not**
mean the final outputs were accepted without training verification. In
`execute_task_solver` in `scripts/eval_opencode_precommit_reconcile_arc2.py`,
the host restores the protected fixture, executes `tests.py` on the final
`solver.py`, and only then executes the transform on the task's query inputs.
The evaluator records that result as `training_ok_final` and additionally
requires non-stub source for `training_verified`. The live dashboard's
"Training check" reports this host result, not the last model-facing tool
call.

For the sealed run, all nine correct outputs came from final host-training-
passing records. Group B's `7b5033c1`, `a395ee82`, `d35bdbdc`, and
`f931b4a8` each contributed one correct output and passed the host check;
none had a successful direct model-facing `tests.py` result. A forced final
test *inside* the model session would add tool and inference time and has no
demonstrated safety benefit here. We should not bundle that change with a
loop guard or candidate checkpoint and call the resulting score a verifier
improvement. A distinct experiment could test whether earlier model-visible
feedback improves repair enough to offset its cost.

## Reconciled HTTP coverage and helper cost

The 924 archived HTTP request directories are fully accounted for: A joined
268 task-session requests, B joined 654, and the two missing from those joins
are sequences 141 and 196. Both use Python `urllib` without an
`x-session-id` header and have no tool schema. Their user-message SHA-256
hashes, respectively
`c9007f152ea4ff73e8615434faffb061981f9686b08c55dbf2f90ef1e56b67e6`
and
`87ba734ab530bf1fc26617b66d6c34d2198cd8d255ecfb33a243b6f9f6b60bd8`,
exactly match the two `cbebaa4b/rlm_calls.jsonl` helper prompts. Both helper
calls ended in `TimeoutError` after approximately 90 seconds, with no useful
content returned. The global count is therefore 922 session-attributed root
or child requests plus two matched standalone RLM helper requests. Four
result receipts are missing (895, 896, 908, 919); partial/missing response
tails remain audit gaps, not presumed failures or successes.

## Findings that survive the correction

- The reviewers found repeated identical bash observations and no-write
  trajectories. The root independently checked `71e489b6`: 66 exact command
  repeats under B's canonical-event scope, and the final file remained the
  starter stub. This is plausible avoidable work, but the already sealed
  call-specific recovery arm did not meet the score-time promotion gate, so a
  new loop intervention needs one isolated mechanism and a paired test.
- Final rewrites after failed model-facing tests are common. On `d35bdbdc`,
  the scratch events show two failed direct tests and a later edit without a
  direct retest. The host did test the final source, marked training passing,
  and the task yielded one correct output of three. The right next question
  is whether feedback timing improves *generalization* or throughput, not
  whether a host verifier exists.
- Two standalone helpers on `cbebaa4b` consumed approximately 180 seconds
  and returned no answer. Their cost belongs in the task and run clock. This
  is concrete evidence for bounded helper routing or timeout calibration,
  subject to a separate prospective comparison.
- The event, SQLite, and HTTP layers identify truncated/incomplete tails.
  Unknown model output after those cutoffs cannot justify a score or a
  proposed stop rule. Retain exact capture gaps in any future replay.

No new solver treatment is promoted from this audit alone. The next queued
interface comparison is tool visibility; the third admission-order pair must
seal before its three-seed score-time comparison. A later isolated helper
timeout or no-progress experiment should compare official top-2 correct
outputs per charged hour, including candidate losses and task admission.



---
## Evidence 6: opencode_58f5dbd5_control_recovery_trace_compare_20260914.md
SHA256: 8d831cfabcf91cbb240efdfffafdb9ec778d0bad3a4025e29328204e76ae5246

# `58f5dbd5`: guard control versus call-specific recovery

This is a focused trajectory comparison for one task on the exposed ARC-AGI-2 public30 diagnostic. The sealed host score has guard control **1/1** and call-specific recovery **unreturned**. It is not a causal estimate of the recovery message and is not a complete audit of all unique reasoning content in either run.

The guard control's completed record was copied read-only from GH200 `text/pilot/records.json` to `/media/jcole75/8T/arc2026-runs/trace_audit_20260914_control_treatment_58f5dbd5/opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1.json` (SHA-256 `a3b116fad2957fd4adefbfd25eda217b9a54187849814237da381785598034d5`). Its three stages were: initial solver 725.9 s / 7 tool calls / no write; `no_write_rescue` 55.1 s / one `solver.py` write; and first-candidate thinking repair 164.8 s / a failed training test followed by a second write. The final candidate passed the training verifier and returned a correct 19×13 test grid. The first written candidate included a large, irrelevant `BG_EXTRACTION` constant and failed every training pair with `ValueError: min() arg is an empty sequence`; the repair replaced it. A write alone would not have preserved the solve.

The treatment has no completed record for this task. Its archived stage events are at `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1_trace_archive/recovery_scratch/scratch_58f5dbd5/.sandbox/`:

| Stage event file | SHA-256 | Events / completed tool calls | Saved event span | Solver writes |
| --- | --- | ---: | ---: | ---: |
| `solver.events.jsonl` | `45a92c96c4d5e65a828eb4e0e18f5712969bfb9f0e2872860c5c733443be5b73` | 20 / 5 | 576.3 s | 0 |
| `no_write_rescue.events.jsonl` | `d5867f01151a0aabf62411cf2a925377ad0434c2b8701867f2e05fa6ba0536fe` | 80 / 28 | 297.6 s | 0 |
| `no_write_rescue.literal-recovery-1.events.jsonl` | `5968f6d8e1fbfcd558c59530ebbcc773477b66272fd7c403b2cee6aeb57b019f` | 22 / 5 | 963.9 s | 0 |

Both initial solver stages began with workspace discovery and training-board analysis. They diverged before the call-specific literal recovery stage. In the treatment's ordinary `no_write_rescue`, the model made 28 completed calls, mostly increasingly specific Python probes of the training patterns; one probe raised an exception, and the stage ended without a candidate. The guard control wrote its first candidate on the only call of the corresponding stage. The added call-specific recovery message was therefore **not sufficient to explain the pre-existing divergence**. Its later stage added another 963.9 seconds of saved events, including re-reading `tests.py` and `solver.py`, three Python probes (two raised exceptions), and no write; the final event is `step_start`, so the stage tail was censored. The saved event spans do not include all between-stage overhead and should not be summed as an exact charged task time.

This task illustrates a possible prompt/compaction problem, but it does not justify an early-write deadline. The control needed a failed first candidate and a repair; a different recovered task (`269e22fb`) wrote a useful candidate on its 21st recovery-stage call. The immediate next test remains the already queued, isolated tool-visibility pair. Do not promote the call-specific message from one stochastic seed. A future recovery-message isolation test should retain the original schema/REPL reminders and change only the call identification, then compare paired full-budget score curves and candidate timing.

The archived OpenCode SQLite database with WAL also holds reasoning omitted by the treatment's event logs. All 11 saved reasoning parts (141,869 characters) were read in sequence from a derived transcript at `/media/jcole75/8T/arc2026-runs/trace_audit_20260914_control_treatment_58f5dbd5/treatment_reasoning.txt` (SHA-256 `6d220cdc189d5c78aa42cfe7ed2d15c7639a02561e159db707b7504dbd6904a2`). The model spent much of that text repeatedly rechecking apparent one-cell mismatches by hand, even after deriving an 8-connected-object/complement/layout algorithm. It wrote that algorithm as a fenced Python `def transform(grid)` in its reasoning but never saved it to `solver.py`. The fenced source has SHA-256 `815f0dda9f51d52fc8ac4197ebd8310b946628519b6c21249279bc987b94db38`; its reasoning part was persisted about 3,298 seconds after the run's startup marker, leaving roughly five minutes in the one-hour budget.

The [offline training-only replay receipt](opencode_reasoning_fence_58f5dbd5_20260914.json), produced by the [isolated audit script](../../scripts/audit_opencode_reasoning_code_fences_20260914.py), parses that **exact model-authored source** and executes the existing `tests.py` with only the three training pairs in a network-disabled Bubblewrap workspace. It passes 3/3; no query input was executed in this replay. A separate [offline host-score receipt](opencode_reasoning_candidate_offline_score_58f5dbd5_20260914.json) executed the training-verified candidate on the one public test input inside Bubblewrap and compared its output with the label *outside* the sandbox: 1/1 exact, prediction SHA-256 `35c9e1a7130881f8ee609236f69c9f4c4631fbd284341879d77e6d9699712ab4`. The model never returned that output during the timed run.

Across all six archived call-specific recovery scratch databases, the audit found four fenced `transform` candidates in three tasks: this is the only candidate that parsed and passed training; the other three censored recovery tasks had no fenced `transform` candidate. A separate scan of six selected no-write trajectories from the earlier generic-DSL run found one fenced candidate, also on `58f5dbd5`, but it returned `None` on all three training pairs; the other five had no fenced `transform` candidate. The per-task receipts are `opencode_reasoning_fence_generic_dsl_<task_id>_20260914.json` under this directory, with source DB/WAL hashes and parser or verifier outcomes. Across these 12 run-task cases, there were five fenced candidates, only one training-valid and subsequently query-correct. This narrow, selected sample does not estimate population salvage rate.

This is evidence of one potentially recoverable *uncommitted* candidate, not evidence that an online escrow policy would have saved a point within the charged clock. A bounded, default-off candidate-escrow prototype could read persisted reasoning at a tool/compaction boundary, syntax-check a fenced transform, and verify it on training pairs before the deadline; prospective comparison must measure parser false positives, latency, candidate overwrites and top-2 score-time.

Audit boundary: this note checked stage chronology, tool-call inputs/results, all saved treatment reasoning parts and the exact fenced candidate. The control's long reasoning, treatment's full unique tool output text and any uncaptured final reasoning tail still require sequential content review under the full trace-audit goal. Query labels were used only by host scoring; the replay's isolated workspace contained training pairs only.



---
## Evidence 7: opencode_sqlite_archive_recovery_20260914.md
SHA256: 67f77794ee218614ffcf8ec1f00f709b5cf25528fdf36161e562274efde61992

# SQLite trace archive recovery — September 14, 2026

The terminal OpenCode scratch archive intentionally excludes `.local`; a
separate targeted archive preserves each task's `opencode.db`, `-wal` and
`-shm` files. SQLite connections can alter those copied sidecars even when the
SQL issued is read-only. The first archive script hashed files **before**
running `PRAGMA integrity_check` in `mode=ro`, which updated local `-shm`
content. During the seed-20260912 challenge trace audit, a reviewer opened
15 copied databases with SQLite's default read-write connection and ran only
SELECT/integrity queries; SQLite checkpointed their WAL and removed their
sidecars. Another review opened its 15 databases in `mode=ro`, which could
still update `-shm`. These were mutations of the **local copies**, not the
terminal remote runs, host score or model-facing experiments.

The original `SQLITE_SHA256_MANIFEST.json` for each archive predates those
local mutations and records every file's byte hash. The exact terminal GH200
sources retained the original DB/WAL/SHM sets. We checksum-resynced the local
trees from those pinned sources and verified every restored file against its
preexisting manifest, with no missing or extra files:

| Run | Restored and verified files |
| --- | ---: |
| Seed-20260912 challenge order | 90/90 |
| Seed-20260911 challenge order | 90/90 |
| Seed-20260911 visible-size order | 81/81 |

The three archive trees are now filesystem-read-only. The corrected
[`archive_opencode_prompt_sqlite_20260914.py`](../../scripts/archive_opencode_prompt_sqlite_20260914.py)
checks database integrity on a disposable copied set, hashes the untouched
archive afterward and makes it read-only at seal time. The reproducible
[`restore_opencode_sqlite_manifest_20260914.py`](../../scripts/restore_opencode_sqlite_manifest_20260914.py)
fails if any restored file differs from the original manifest. Future semantic
audits must query a *separate writable copy* of each DB/WAL/SHM set and keep
the sealed archive untouched. The trace reviewers will disclose the transient
local mutation and which transcript/metric extracts predate restoration.

The disposable integrity-check path now has a focused WAL regression test:
`python3 -m pytest -q tests/test_archive_opencode_prompt_sqlite_20260914.py`
passed on September 14. It keeps a source connection open with live DB, WAL,
and SHM files, runs the check, and verifies all three source hashes remain
unchanged. This checks the corrected implementation mechanism; the manifest
hash audit above establishes the already sealed evidence state.

This recovery proves current archived bytes match the recorded terminal
source; it does not by itself complete the required semantic review of every
unique model request, reasoning part and tool result.



---
## Evidence 8: opencode_tool_visibility_control_resource_overlap_20260914.md
SHA256: 637660574b3a71d387b00f3b17a57b8c0ee70e5a3782f2a6b57c44dd4a0b5d1a

# Tool-visibility control: concurrent archive I/O caveat

The frozen tool-visibility control began its own charged clock at
2026-09-14 08:35:41 America/Chicago (`started_unix=1789392941.1901646`).
During its startup/loading phase, a separate terminal generic-DSL trace
archive copied prior-run HTTP files from the same GH200/NFS source to the
local 8T disk. The local HTTP archive directory was created at 08:33:23 and
its completed manifest was written at 08:37:42; that operation therefore
overlapped approximately the first two minutes of the control's run.
Subsequent SQLite and scratch archive manifests were sealed at 08:39:03 and
08:39:26. Those later copies also overlapped the control's loading phase.
The old DSL run was terminal and the copying did not modify its source or
any active model configuration, but the I/O could have competed for NFS,
network, CPU or cache and increased the control's startup time.

This overlap was recorded before either tool-visibility arm returned a task.
It is a **timing confound** in the single prospective pair, not proof of a
measured slowdown. Preserve the run, its score, and the actual forwarded
payloads, but do not promote a tool-pruning speed effect from this pair
alone. A promising result would need a clean paired replication under
equivalent background load. No further bulk archiving should run while
the pair's charged inference is active.



---
## Evidence 9: opencode_challenge_seed3_trace_b_20260914.md
SHA256: 66fd8e26002e17a92220f5514c0f60b5b5c91600e6357476b45673beaba26191

# Seed-3 challenge-order trace audit (assigned 15 tasks)

This is a bounded, read-only audit of the assigned tasks from
`opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1`:

`71e489b6`, `7666fa5d`, `78332cb0`, `7b0280bc`, `7b5033c1`, `80a900e0`,
`89565ca0`, `8b7bacbf`, `a395ee82`, `c4d067a0`, `c7f57c3e`, `cbebaa4b`,
`d35bdbdc`, `da515329`, and `f931b4a8`.

The machine-readable receipt is
[opencode_challenge_seed3_trace_b_20260914.coverage.json](opencode_challenge_seed3_trace_b_20260914.coverage.json).
It retains the file and payload hashes needed to reproduce the joins without
putting long bodies into this report. No active run configuration, queue,
remote state, or solver workspace was modified. Query gold labels and held-out
labels were not read or used as solver feedback.

**Primary-agent correction:** "No successful final training verifier" below
refers only to `tests.py` calls made by the model. The host harness later
reruns `tests.py` against the final source and records `training_ok_final`.
Four correct outputs in this assigned group passed that host check despite
no successful model-facing `tests.py` result. Requiring an extra model-issued
test is not yet supported by a score-time comparison. See the
[consolidation](opencode_challenge_seed3_trace_consolidation_20260914.md).

## Evidence coverage

The sealed HTTP manifest contains 3,693 files and 265,664,433 bytes. Its
integrity receipt reports 924 requests, 920 result captures, 859 complete
results, 61 incomplete results, and no archive issues. Four result captures are
missing globally: `000895_post_2e3b96fc12`, `000896_post_2e3b96fc12`,
`000908_post_2e3b96fc12`, and `000919_post_2e3b96fc12`. The assigned session
join covers 654 HTTP requests: 650 root requests (619 complete, 29 partial,
2 missing) and four helper requests (three complete, one partial). The assigned
partial/missing root sequences are:

`86, 103, 106, 109, 113, 240, 245, 260, 266, 328, 353, 451, 463, 526,
531, 570, 572, 585, 607, 641, 771, 775, 828, 845, 850, 896, 903, 905,
908, 910, 922`; helper sequence `904` is partial. The two assigned missing
results are 896 (`da515329`) and 908 (`89565ca0`). Partial HTTP bodies are
retained by size and SHA-256 in the receipt; their unrecorded tails are not
treated as semantically observed.

The scratch subset contains 354 files and 13,521,645 bytes across the 15
tasks. The original scratch manifest excludes `.local` (as well as standard
cache/config/vendor directories), so OpenCode SQLite was audited from the
separate sealed `sqlite_all30` archive. That archive contains all 30 task
DB/WAL/SHM sets, 90 files and 161,002,504 bytes, all integrity checks `ok`;
the assigned 45 files total 87,997,840 bytes. The SQLite rows were read in
session then `time_created,id` order. Across the assigned tasks this gives 820
messages, 2,693 parts, 9,082 event rows, 203 reasoning parts (1,614,244 raw
text bytes), and 631 tool parts. Reasoning was read in full in sequential
chunks; 65,536-byte chunk hashes and per-part hashes are in the receipt.
Event aliases were SHA-deduplicated before counting. The canonical event files
contain 1,715 lines, 342 bash calls, 228 unique bash commands, and 114 exact
repeat occurrences.

During pre-audit handling, a transient local WAL checkpoint was observed in a
copied SQLite tree. The audit generator itself opened the copied databases
with SQLite URI `mode=ro` and did not write or checkpoint them. The parent
restored the archive from the terminal source and verified that all 90 files
now exactly match the original manifest, with no extras; the final archive is
filesystem-read-only. The receipt records the sealed manifest hashes and the
ordered read-only pass; its generation preceded that final restore. The other
scratch-excluded directories were not audited,
so this report makes no claim about their contents.

## Main findings

### No assigned task reached a successful final training verifier

There were nine direct `tests.py` invocations, covering eight tasks because
`d35bdbdc` was tested twice. Every invocation completed with a `FAILED on
training pairs` result. Seven tasks had no direct `tests.py` invocation at all:
`71e489b6`, `7666fa5d`, `7b0280bc`, `7b5033c1`, `80a900e0`, `a395ee82`, and
`f931b4a8`.

The failing invocations were `78332cb0` (shape mismatch), `89565ca0` (shape
mismatch), `8b7bacbf` (training accuracy failure), `c4d067a0` (three pair
accuracy failures), `c7f57c3e` (official test failure), `cbebaa4b` (two pair
accuracy failures), `d35bdbdc` (both invocations failed), and `da515329`
(shape mismatch). These are training-label verifier results only. A custom
scratch diagnostic in `c7f57c3e` printed `MATCH`, but the official
`tests.py` invocation failed; the custom diagnostic is therefore not evidence
of a passing candidate.

The direct verifier gate should be mandatory before finalization: save a
candidate, run the official training verifier, retain the candidate and its
feedback, then require a bounded repair/retest or mark the task censored.
A paired run with this gate, the same prompts/order/seed/model, and the same
startup-inclusive budget can falsify whether it improves correct outputs per
hour.

### Large no-write and repetition cost was measurable

`71e489b6` spent 3,818,334 event tokens across 130 bash calls, with only 64
unique commands and 66 exact repeats. Its repeated REPL probes revisited ring
and neighbor hypotheses; the final `solver.py` remained the 212-byte starter
stub. `7666fa5d` spent 3,631,304 event tokens across 130 bash calls, with 86
unique commands and 44 repeats, plus two invalid tool events; it also ended at
the 212-byte stub. `80a900e0` performed analysis of a checkerboard/diagonal
hypothesis but never wrote a candidate. Across the canonical event streams,
342 bash calls included 114 exact repeat occurrences. The SQLite totals are
483 bash commands, 364 unique, and 119 repeat occurrences when helper/stage
rows are included.

The mechanism is an unconstrained analysis loop with no source-progress or
verifier-progress requirement. A practical falsifiable fix is a repeated
command/no-source-change watchdog that forces a candidate-plus-verifier step
or a bounded stop while preserving the best source. Compare the watchdog
against an otherwise identical run and charge its own control overhead.

### Several final rewrites were never retested

The ordered SQLite writes and verifier rows show a recurring late-write gap:

* `78332cb0` wrote a first candidate, failed `tests.py`, then wrote the final
  2,189-byte solver with no subsequent official test.
* `c4d067a0` wrote a 5,134-byte candidate, failed the verifier, then wrote the
  final 4,630-byte solver without retesting.
* `c7f57c3e` failed the official verifier, continued scratch diagnostics, and
  ended with the 3,258-byte solver without an official post-final test; one
  step also ended by length.
* `cbebaa4b` failed after its first 5,078-byte solver and later wrote the
  final 4,755-byte solver without a retest.
* `d35bdbdc` failed twice, then edited the final solver without a third test.

For `89565ca0`, `8b7bacbf`, and `da515329`, the tested candidate itself
failed and no successful repair followed. The general fix is an atomic
write/test checkpoint: the file called final must be the exact file tested,
or the task is explicitly marked unverified. A paired replay can measure
whether this costs more time than it recovers in valid outputs.

### Reasoning and helper behavior varied by task

The complete ordered reasoning shows several useful but unfinished lines of
attack:

* `78332cb0` eventually isolated all-6 separator rows/columns and a block
  ordering rule, but the corrected extraction code was not retested.
* `7666fa5d` developed a plausible flood-fill/interior hypothesis for closed
  color-4 shapes but looped without writing.
* `7b0280bc` analyzed colored components and graph-like routing, then wrote a
  4,218-byte candidate without a verifier run. `7b5033c1` wrote a
  component-count flattening candidate after long analysis, also without a
  verifier.
* `89565ca0` inferred frame/noise summaries but its final 1,213-byte solver
  failed. `8b7bacbf` explored several wall/connectivity hypotheses and ended
  with a 1,195-byte ring/fill heuristic that failed.
* `a395ee82` wrote a 2,466-byte component/mini-map placement solver without a
  verifier. `f931b4a8` wrote a 1,301-byte quadrant/tiling solver without a
  verifier.
* `da515329` spent 177,843 reasoning bytes on hollow-plus/pinwheel paths but
  its 1,449-byte candidate still produced shape mismatches.

The `71e489b6` root session launched a child/helper session to resolve the
ring rule. The child is present in SQLite and has four joined HTTP requests
(897–904), but ended with an empty final reasoning part and no returned answer.
The `cbebaa4b` RLM call log records two helper calls timing out at about 90
seconds with empty content and `TimeoutError`; those calls did not provide
usable solver feedback. These helper costs are retained in the SQLite/event
receipts and should be included in any future score-time accounting.

## Per-task terminal state

Reasoning bytes below are raw SQLite reasoning text bytes, not model output
token counts. Solver hashes and sizes are the final `solver.py` files in the
scratch capture.

| task | reasoning parts / bytes | final solver (bytes, SHA-256 prefix) | writes / tests | terminal evidence |
|---|---:|---|---:|---|
| `71e489b6` | 10 / 18,498 | 212, `aac52ca3…` | 0 / 0 | no-write loop; child helper incomplete |
| `7666fa5d` | 6 / 10,087 | 212, `aac52ca3…` | 0 / 0 | repeated REPL; two invalid tool events |
| `78332cb0` | 23 / 217,165 | 2,189, `4bf3a166…` | 2 / 1 | verifier failed; final rewrite untested |
| `7b0280bc` | 6 / 6,226 | 4,218, `0aaa07bd…` | 1 / 0 | graph/component candidate, unverified |
| `7b5033c1` | 5 / 68,744 | 2,856, `e1f8a069…` | 1 / 0 | flatten candidate, unverified |
| `80a900e0` | 6 / 56,025 | 212, `aac52ca3…` | 0 / 0 | analysis stopped before write |
| `89565ca0` | 18 / 184,232 | 1,213, `01406842…` | 1 / 1 | verifier failed; no repair |
| `8b7bacbf` | 31 / 272,279 | 1,195, `25247587…` | 3 / 1 | verifier failed; no repair |
| `a395ee82` | 6 / 10,468 | 2,466, `048e7059…` | 1 / 0 | candidate written without verifier |
| `c4d067a0` | 9 / 72,841 | 4,630, `a6424251…` | 5 / 1 | verifier failed; final rewrite untested |
| `c7f57c3e` | 30 / 209,837 | 3,258, `c39bf469…` | 15 / 1 | official verifier failed; scratch diagnostic disagreed |
| `cbebaa4b` | 10 / 112,754 | 4,755, `a42eace0…` | 2 / 1 | verifier failed; two RLM timeouts; final rewrite untested |
| `d35bdbdc` | 14 / 128,555 | 2,198, `020c86cc…` | 3 / 2 | both verifier runs failed; final edit untested |
| `da515329` | 24 / 177,843 | 1,449, `4f6504da…` | 1 / 1 | verifier failed on shapes |
| `f931b4a8` | 5 / 68,690 | 1,301, `e2ec0b33…` | 1 / 0 | quadrant candidate without verifier |

The writes column counts SQLite write/edit/todowrite rows for the task,
including scratch analysis files; it is not a count of distinct `solver.py`
versions. The final solver hash/size column identifies the terminal source
captured in the task workspace.

The full hashes, exact write/edit paths, verifier-output hashes, timestamps,
event counts, training journal errors, stage aliases, and per-request HTTP
joins are in the coverage JSON. This table deliberately shortens hashes only
for readability.

## Audit limits and next experiment

The HTTP archive is complete at the archive level, but 30 assigned root/helper
responses are partial and two assigned result files are missing. Long complete
bodies were hash-inventoried rather than copied into this report; semantic
claims for those bodies come from the event and SQLite records. The separate
SQLite archive closes the scratch `.local` gap, while other excluded scratch
directories remain outside scope. No conclusion is made about unobserved
tails or excluded files.

The strongest next bounded test is a paired challenge-order replication with:
(1) a progress watchdog for repeated/no-write loops, (2) candidate checkpoints,
(3) mandatory official training verification after every final rewrite, and
(4) explicit accounting for helper timeout and queue cost. Keep the task panel,
model, seed, order, serving, prompt, and startup-inclusive budget fixed, and
compare correct outputs per hour rather than token reduction alone.



---
## Evidence 10: opencode_visible_sjf_seed2_trace_a_20260914.md
SHA256: 0394bf60efc6e1d8a47cfdd892d8427469e06168246076340638fbfb7b78379b

# Visible-SJF seed-2 OpenCode trace audit — assigned lexicographic first 15

This is a bounded, read-only audit of the lexicographically first 15 IDs from the frozen 30-task panel: `135a2760, 136b0064, 247ef758, 269e22fb, 271d71e2, 31f7f899, 35ab12c3, 38007db0, 446ef5d2, 45a5af55, 4c3d4a41, 53fb4810, 58f5dbd5, 62593bfd, 6ffbe589`. It does not make a score, hidden-test, or promotion claim.

The run is `budget_censored` with `natural_completion=False`, `completed_marker_observed=False`, and `3603.4959468841553` startup-inclusive seconds against a 3,600-second cutoff. The missing assigned tree is `62593bfd`, which is position 14 of this lexicographic audit but rank 30 in the frozen visible-SJF order; its absent scratch, SQLite, and completed record are recorded as a censored never-admitted artifact gap, not a failed task.

## Frozen scope and provenance

- Run: `opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1`; model Qwen3.8-27B NVFP4 (`qwen38-nvfp4`), root context 65,536, output limit 32,768, concurrency 15, `qwen27_nonthinking_matched`, solver-tool-first, visible-size SJF.
- Panel: `disjoint_public_eval30_seed20260912`; task-order seed `20260912`; challenge SHA-256 `c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2`; plan SHA-256 `2524b41e97a9c68eb61776b113b70a22c7c15081969ae82877cd8433a9aa10ff`.
- Archive resolution receipt: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_archive_20260914.md`; the visible-size row and its missing-task statement resolve this run and archive family.
- Assigned visible-SJF ranks from the frozen plan: `4c3d4a41=r4, 136b0064=r5, 31f7f899=r7, 247ef758=r9, 271d71e2=r10, 53fb4810=r11, 446ef5d2=r12, 45a5af55=r13, 135a2760=r14, 6ffbe589=r15, 58f5dbd5=r16, 35ab12c3=r19, 38007db0=r22, 269e22fb=r24, 62593bfd=r30`.
- HTTP archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1_capture_archive/http_capture`; manifest SHA-256 `24ab92e801e369c75cedfd99fecd0e34fc9f604d7a664e1c3d564b2f33764a7c`.
- Scratch archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1_capture_archive/scratch_all30`; manifest SHA-256 `a912615e8e1697aa32e272d3e568cd53450218d11c9e156f864926371bafc434`.
- SQLite archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1_capture_archive/sqlite_all30`; manifest SHA-256 `1b55b5c692740960f05f468959c6f998abafdb23b0eca1e7f3e9fc818eacbeb5`.

The sealed SQLite archive was never opened. For each of the 14 present assigned DB sets, the DB, `-wal`, and `-shm` files were copied to a writable disposable temporary directory, hash checked against the sealed manifest before SQLite access, checked with `PRAGMA integrity_check`, and queried there. The temporary copies were disposed after extraction. This avoids the sidecar mutation risk documented in `opencode_sqlite_archive_recovery_20260914.md`.

HTTP rows below are joined by exact root `x-session-id` to event/SQLite sessions. The one assigned helper journal is joined by its recorded start time to Python-urllib request metadata. Request, forwarded-request, response, and result hashes come from the sealed HTTP manifest and result receipts; raw prompt/response payloads are not copied into this report. Partial prefixes and missing `result.json` rows remain explicit gaps.

The audit read `459` assigned root HTTP rows and `1` assigned helper rows. Among them, `426` have complete responses, `29` retain incomplete prefixes, and `5` have no result receipt. The global capture has `1490` request directories and `5948` files.

## Per-task coverage

`S/F/T` counts step starts, step finishes, and tool calls after exact byte-identical event-file deduplication. Direct tests are model-facing `tests.py` calls over training labels only. Host checks are harness metadata from `records.json` and are reported separately; a host `training_verified` flag is not substituted for a saved model-facing verifier output.

| task | artifacts | HTTP | S/F/T | reasoning chars | writes/edits | model-facing tests | final solver | host final check |
|---|---|---:|---:|---:|---:|---|---|---|
| `135a2760` | scratch+SQLite | 20 (17/2/1) | 18/17/21 | 233401 | 5 | none captured | 3715 B `fd87138ece31` | no row |
| `136b0064` | scratch+SQLite | 15 (12/3/0) | 12/12/14 | 74949 | 4 | training_fail=1 | 1852 B `44b13ccc683e` | 1 rows; verified=1 |
| `247ef758` | scratch+SQLite | 22 (19/3/0) | 19/19/23 | 70779 | 5 | training_fail=2 | 3421 B `7719ca57151e` | 2 rows; verified=2 |
| `269e22fb` | scratch+SQLite | 114 (112/1/1) | 112/112/108 | 12620 | 2 | none captured | 212 B `aac52ca38db0` stub | no row |
| `271d71e2` | scratch+SQLite | 27 (24/2/1) | 25/24/24 | 302439 | 5 | training_fail=2 | 5473 B `fa578c2ee03b` | no row |
| `31f7f899` | scratch+SQLite | 13 (11/2/0) | 11/11/12 | 57145 | 3 | none captured | 1931 B `0c4d032a5892` | 1 rows; verified=1 |
| `35ab12c3` | scratch+SQLite | 71 (70/1/0) | 70/69/72 | 67335 | 2 | none captured | 212 B `aac52ca38db0` stub | no row |
| `38007db0` | scratch+SQLite | 10 (9/1/0) | 9/9/12 | 63645 | 5 | training_fail=1 | 2152 B `8dafaab4bd21` | 2 rows; verified=2 |
| `446ef5d2` | scratch+SQLite | 53 (50/2/1) | 51/50/49 | 206546 | 4 | none captured | 2436 B `db7becdd7405` | no row |
| `45a5af55` | scratch+SQLite | 7 (6/1/0) | 6/6/9 | 14349 | 2 | none captured | 1319 B `6e6295d5f217` | 1 rows; verified=1 |
| `4c3d4a41` | scratch+SQLite | 26 (23/3/0) | 23/23/27 | 141567 | 6 | none captured | 2319 B `a4813c0e4c64` | 2 rows; verified=2 |
| `53fb4810` | scratch+SQLite | 33 (29/4/0) | 29/29/32 | 138064 | 9 | training_result_unclear=1 | 5384 B `8f36b4bec0e5` | 1 rows; verified=1 |
| `58f5dbd5` | scratch+SQLite | 20 (17/3/0) | 17/17/19 | 58429 | 4 | training_fail=1 | 2948 B `4fb691802385` | 1 rows; verified=1 |
| `62593bfd` | missing scratch/SQLite; censored never-admitted artifact | 0 | — | — | — | no artifact | — | no record |
| `6ffbe589` | scratch+SQLite | 29 (27/1/1) | 28/27/30 | 218998 | 5 | training_fail=2 | 3590 B `67d786e268c0` | no row |

## Evidence findings

- Scratch and SQLite coverage is `14/15`; the only assigned missing artifact is `62593bfd`. The coverage JSON retains the exact scratch file inventory and the three-file SQLite manifest entries for each present task.
- Event files are retained at every occurrence and parsed once per unique content hash. Persisted SQLite message/part rows retain chronological raw hashes; reasoning and text parts retain character counts and text hashes, while tool parts retain input/output/call-signature hashes. Distinct call IDs are not collapsed merely because payloads match.
- Generated code is represented by every observed solver write/edit hash plus the final `solver.py` byte/hash/syntax record. A final implemented source file is persistence evidence only; `solver_done.json` and a post-write model-facing verifier pass are separate conditions.
- Direct model-facing tests contain training-only diagnostics. Host final checks, where present, are harness records extracted without prediction or score fields. This distinction matters because host `training_verified` can be true even when the saved model-facing event trace contains a failed or absent `tests.py` result.
- Helper evidence is present only where the assigned scratch tree contains `rlm_calls.jsonl`; its journal hashes, timeout/error metadata, and timestamp-linked HTTP rows are preserved in the coverage JSON. No helper content is treated as a solver result unless a saved response exists.
- Incomplete HTTP responses, absent result receipts, unclosed event steps, missing `solver_done.json`, and excluded runtime home/cache/config directories are audit gaps. They are not silently classified as successful or failed solves.

## Scope limits

The plan records `query_labels_deployed=false` and `query_outputs_on_remote=false`. This audit does not read query gold labels, prediction values, score files, or hidden-test outputs. It uses only training-pair verifier observations saved in model-facing traces and host training metadata with prediction/score fields omitted. No active run, server, bundle, task data, or prediction file was changed, and no promotion decision is made.

Report: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_a_20260914.md`  
Coverage: `/home/jcole75/arc2026/docs/experiments/opencode_visible_sjf_seed2_trace_a_20260914.coverage.json`



---
## Evidence 11: actual execute_task_solver source, lines3173-3270

```python
3173: def execute_task_solver(
3174:     scratch_dir: Path,
3175:     *,
3176:     bwrap_bin: str,
3177:     sandbox: bool = True,
3178:     sandbox_network_mode: str = "isolated",
3179:     proot_bin: str = "/usr/bin/proot",
3180:     proot_lib_dir: str | Path | None = None,
3181:     sandbox_python_bin: str | Path | None = None,
3182:     sandbox_python_prefix: str | Path | None = None,
3183:     host_fixture: dict[str, Any] | None = None,
3184:     test_inputs: list[Any] | None = None,
3185:     timeout_s: float = 120,
3186: ) -> dict[str, Any]:
3187:     """Verify one transform on training pairs, then apply it to all task tests.
3188: 
3189:     When supplied, ``host_fixture`` is restored before this host-only execution.
3190:     That makes the task projection and training verifier immutable to the agent
3191:     while retaining a writable ``solver.py`` for executable induction.
3192:     """
3193:     fixture_restore = restore_host_fixture(scratch_dir, host_fixture) if host_fixture is not None else None
3194:     python_bin = _solver_python_bin(
3195:         sandbox=sandbox,
3196:         sandbox_network_mode=sandbox_network_mode,
3197:         sandbox_python_bin=sandbox_python_bin,
3198:     )
3199:     tests = _run_solver_command(
3200:         scratch_dir,
3201:         [python_bin, "tests.py"],
3202:         bwrap_bin=bwrap_bin,
3203:         sandbox=sandbox,
3204:         sandbox_network_mode=sandbox_network_mode,
3205:         proot_bin=proot_bin,
3206:         proot_lib_dir=proot_lib_dir,
3207:         sandbox_python_bin=sandbox_python_bin,
3208:         sandbox_python_prefix=sandbox_python_prefix,
3209:         timeout_s=timeout_s,
3210:     )
3211:     if tests.returncode != 0:
3212:         return {
3213:             "candidates": None,
3214:             "training_ok": False,
3215:             "error": (tests.stdout + "\n" + tests.stderr).strip()[-6000:],
3216:             "protected_fixture_restore": fixture_restore,
3217:         }
3218:     if test_inputs is None:
3219:         input_loader = "data=json.loads(Path('arc_data.json').read_text())\ntest_inputs=data['test_inputs']\n"
3220:         expected_count = len(json.loads((scratch_dir / "arc_data.json").read_text())["test_inputs"])
3221:     else:
3222:         encoded_test_inputs = json.dumps(test_inputs, separators=(",", ":"))
3223:         input_loader = "test_inputs=json.loads(" + repr(encoded_test_inputs) + ")\n"
3224:         expected_count = len(test_inputs)
3225:     runner = (
3226:         "import json\n"
3227:         "from pathlib import Path\n"
3228:         "from solver import transform\n" + input_loader + "values=[]\n"
3229:         "errors=[]\n"
3230:         "for test_index,test_input in enumerate(test_inputs):\n"
3231:         " try:\n"
3232:         "  value=transform(test_input)\n"
3233:         "  value=value.tolist() if hasattr(value,'tolist') else value\n"
3234:         "  values.append(value)\n"
3235:         " except Exception as exc:\n"
3236:         "  values.append(None)\n"
3237:         "  errors.append({'test_index':test_index,'error':f'{type(exc).__name__}: {exc}'})\n"
3238:         "print('FINAL_SOLVER_OUTPUTS='+json.dumps(values,separators=(',',':')))\n"
3239:         "print('FINAL_SOLVER_ERRORS='+json.dumps(errors,separators=(',',':')))\n"
3240:     )
3241:     result = _run_solver_command(
3242:         scratch_dir,
3243:         [python_bin, "-c", runner],
3244:         bwrap_bin=bwrap_bin,
3245:         sandbox=sandbox,
3246:         sandbox_network_mode=sandbox_network_mode,
3247:         proot_bin=proot_bin,
3248:         proot_lib_dir=proot_lib_dir,
3249:         sandbox_python_bin=sandbox_python_bin,
3250:         sandbox_python_prefix=sandbox_python_prefix,
3251:         timeout_s=timeout_s,
3252:     )
3253:     candidates = None
3254:     solver_errors: list[dict[str, Any]] = []
3255:     for line in result.stdout.splitlines():
3256:         if line.startswith("FINAL_SOLVER_OUTPUTS="):
3257:             with contextlib.suppress(json.JSONDecodeError):
3258:                 value = json.loads(line.split("=", 1)[1])
3259:                 if (
3260:                     isinstance(value, list)
3261:                     and len(value) == expected_count
3262:                     and all(grid is None or valid_grid(grid) for grid in value)
3263:                 ):
3264:                     candidates = value
3265:         elif line.startswith("FINAL_SOLVER_ERRORS="):
3266:             with contextlib.suppress(json.JSONDecodeError):
3267:                 value = json.loads(line.split("=", 1)[1])
3268:                 if isinstance(value, list):
3269:                     solver_errors = value
3270:     error = None
```
