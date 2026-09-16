# Native continuation: executable-delivery bottleneck, 2026-09-09

## Final disposition: external stop, 19:38 UTC

The treatment retained **9.0/15 official top-1 and top-2 points (60%)** after the stagnant final task, `faa9f03d`, was explicitly stopped. Fourteen tasks completed naturally; all 15 remain in the score denominator. The controller finalized after **16,182.73 startup-inclusive seconds (269.71 minutes)**. This is the external-stop duration, not a natural completion time or a frozen budget comparison.

The stop was an ad hoc intervention based on the unchanged 212-byte solver stub and prolonged tool activity without executable delivery. Query labels or scores were not used in the stopping decision. The final submission was independently scored host-side. The next budgeted development pilot started after the predecessor's real terminal markers appeared. Earlier observations below remain historical snapshots.

Evidence is archived under `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_native_continue_random15_20260909_importfix1/`: `EXTERNAL_TAIL_STOP.json`, `FINAL_CENSORED_SUBMISSION.json`, `FINAL_CENSORED_RECORDS.json`, and `FINAL_HOST_SCORE_CENSORED.json`. This result supports a quality gain on the exposed research panel; it does not establish the matched twofold speedup or independent confirmation required by the goal.

The final raw-event audit records **25,510,860 tokens**: 19,789,102 input and 5,721,758 output. This includes the censored task, whose **6,159,826 tokens** were omitted from the earlier completed-task dashboard subtotal of 19,351,034. That task accounts for 24.1% of observed total tokens and 30.6% of output tokens, with its solver still the original stub. These are deduplicated completed-step lower bounds, not a complete reconciliation of HTTP, helper, and compaction usage; zero reported cache counters do not establish absence of server caching. Evidence and reproducible aggregation: `FINAL_EXECUTION_OBSERVATION.json`, `FINAL_TOKEN_AUDIT.json`, and `summarize_final_tokens.py` in `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/`.

All 14 naturally completed tasks passed the visible training verifier, yet their final submission earns 9 task-equivalent query points. Training verification is therefore a useful artifact milestone, not proof of query correctness. The 15 unique task records report **zero helper calls**: this arm exercised the RLM-style external context and tools but supplies no evidence for a recursive helper-model benefit. The queued early-hypothesis arm directly tests earlier executable delivery; mixed-model helpers remain a separate hypothesis.

At 2026-09-09T16:06:34.765849+00:00, the active treatment had consumed 57.67 startup-inclusive minutes, but 8 of 15 tasks still had the exact original 212-byte solver stub. The plugin is executing: these eight tasks had each received 5–7 distinct synthetic continuation messages. The primary observed bottleneck is delayed executable delivery; changing the continuation wording alone has not resolved it.

This is an interim execution observation, not a final treatment result. No query answers were read for the execution analysis, and no active solver, prompt, timeout, queue order, or candidate selector was changed.

## Measured execution behavior

| State at observation | Tasks | Completed root steps: input tokens | Completed root steps: output tokens | Tool calls |
|---|---:|---:|---:|---:|
| Original solver stub remains | 8 | 5,716,780 | 1,509,285 | 338 |
| Solver has been implemented | 7 | 2,286,336 | 529,233 | 155 |
| Total | 15 | 8,003,116 | 2,038,518 | 493 |

The tasks still on the stub account for 74.0% of recorded completed-step output tokens. Individually, they have consumed 171,159–196,301 output tokens across 23–50 completed steps and 23–52 tool calls. This does not establish that their analysis is useless or that they cannot eventually solve; it establishes a large delay before producing a runnable solver artifact.

Counts of lines in `compaction-continuation.jsonl` are **not** compaction counts. The plugin reapplies its transformation when historical messages are processed. This analysis deduplicates by message ID and part ID. The exact seed-stub SHA-256 is `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`.

Token values are lower bounds from completed root `step_finish` events. They exclude in-flight generation and may exclude helper or compaction usage. Input tokens include repeated context; they are not unique task-text tokens. Repeated tool-input hashes are retained in the artifact but are not automatically classified as waste, since repeated calls can observe changing state.

## Score context, kept separate from generation

Existing immutable host-scored **completed-task** checkpoints show first attainment of at least 6 official top-2 points at 2,416.30 seconds for control (6.5 points) and 2,408.46 seconds for treatment (6 points). The approximately eight-second difference is not a material early speed improvement. This comparison does not use an oracle across candidate history and does not substitute the separate early-candidate selector curve.

The control eventually completed at 7.5/15 points in 14,881.21 startup-inclusive seconds. Treatment is still running. This exploratory panel has prior evaluation history and known training/collection overlap. Neither this control nor its early checkpoint replaces the pending usual-original baseline or establishes held-out confirmation.

## Decision

Keep the frozen active comparison intact. The already queued early-runnable-hypothesis arm directly targets the observed delivery delay: it asks the model to implement a concrete hypothesis and use training feedback to refine it. The two bounded development solver runs before it will supply outcomes for the existing cheap-screen forecasts. Do not spend another model run on a new screening prompt before those outcomes are available.

Evaluate the early-hypothesis arm on time to first non-stub solver, time to training verification, official score versus the same total wall-clock budget, and total token cost. If wording alone again leaves prolonged stubs, test an explicit draft-and-revise phase boundary that preserves reasoning state and candidates, rather than simply shortening output limits. That would be a new frozen experiment, not a mid-run intervention.

## Evidence

- Live metadata observation and per-event tokens: `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/OBSERVATION.json`.
- Compact per-task summaries: `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/SUMMARY.json`.
- Reproducible read-only remote extraction: `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/collect_remote.py`.
- API snapshot (captured earlier than the execution observation): `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/DASHBOARD_SNAPSHOT.json`.
- Immutable score-checkpoint paths and hashes: `/media/jcole75/8T/arc2026-runs/opencode_native_control_final_20260909/PAIRED_INTERIM_THRESHOLD_COMPARISON.json`.

The remote trace files are live append-only observations, not terminal archives; their byte lengths and SHA-256 hashes are recorded at collection. No final run completeness is implied.

## Completed-control cross-check and cheap task-size baseline

The separate all-15 control execution audit confirms the same target: median time to the first explicit solver write was 1,938.75 seconds, while median additional time after the first training pass was only 0.255 seconds. No helpers were called. Speed work should concentrate on getting an executable hypothesis and useful training feedback earlier, rather than trimming post-pass work that is already absent. See `docs/experiments/opencode_native_control_execution_efficiency_20260909.md` for the per-task evidence and measurement limits.

A single retrospective baseline counts all visible grid cells: training inputs, training outputs, and query inputs. It uses no query outputs or fitted parameters. Across these 15 completed control tasks, Spearman correlation with task runtime was **0.0214**, essentially no ranking signal in this sample. Correlation with final official task points was **−0.3194**, a modest descriptive tendency that is not independently validated.

The largest visible task (8,100 cells) completed in 634 seconds; the second smallest (1,408 cells) took 14,586 seconds. These examples and the near-zero runtime correlation argue against treating grid size alone as a reliable difficulty or cost estimator. They do not prove that every inexpensive structural feature is unhelpful. Preserve the cell-count baseline for the forthcoming development comparison, where the existing model forecasts can be assessed against actual budget outcomes.

This analysis does not simulate a speedup from task reordering: all 15 tasks were admitted concurrently. Runtime is affected by the shared evolving batch. The full-panel denominator remains 15, and no task is removed from an evaluation because of the retrospective result. Evidence: `TASK_SIZE_BASELINE_PLAN.json` and `TASK_SIZE_BASELINE_RESULT.json` in the observation directory above. The analysis is explicitly retrospective, not a preregistered confirmation test.

## Later interim curve: neither arm dominates

At fixed startup-inclusive horizons, completed-task official top-2 points were:

| Minutes | Control | Native continuation treatment |
|---:|---:|---:|
| 20 | 3.0/15 | 3.0/15 |
| 40 | 5.5/15 | 5.0/15 |
| 60 | 6.5/15 | 6.0/15 |
| 80 | 6.5/15 | 7.0/15 |

The 40% threshold is crossed just after the 40-minute row in both arms: control at 40.27 minutes and treatment at 40.14 minutes. Treatment later reaches at least 7 points at 73.28 minutes; control reaches that threshold at 140.05 minutes, jumping from 6.5 to 7.5. This threshold comparison involves different attained scores and is retrospective. It is not a matched final-score speedup or evidence that the goal has been met.

The half-point treatment advantage at 80 minutes is only 3.33 percentage points on this 15-task panel and can turn on one query. Both source snapshots are preserved; no task was stopped or prioritized using query correctness. The appropriate decision is to let the frozen comparison finish and retain both score-versus-time curves, rather than declaring continuation uniformly helpful or uniformly ineffective. The usual-original baseline and independent confirmation are still required.

Evidence: `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/PAIRED_HORIZONS_1788972017.json` records the exact selected checkpoint paths and hashes for all four horizons and threshold crossings.

## Serving-pressure check

A later live check found **0 vLLM preemptions** since the dedicated treatment server started, with **20.1% KV-cache occupancy** at observation and **50.9% cumulative prefix-cache hits**. Five requests were generating at the earlier pressure check, and the GPU remained around 90% utilized. The high reserved GPU-memory reading alone does not establish KV pressure. There is no observed cache-preemption explanation for this tail, so increasing KV allocation is not the next justified experiment. The earlier executable-delivery diagnosis remains the useful direction.

Dedicated-server counters include all requests, so they must not be represented as per-item billed usage or as a GPU-time breakdown. Evidence: `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/SERVER_PRESSURE_1788972101.json`.

## Later quality gain, still no target speedup

At the 18:19 UTC observation, treatment had completed 14/15 tasks and banked **9.0/15 official top-1 and top-2 points (60%)**. Its controller was independently verified live; this is an interim full-denominator score, not a completed-run result. The completed control remains 7.5/15.

Immutable checkpoints place treatment's first 8-point observation at 111.48 minutes and its first 9-point observation at 156.99 minutes. Control first reached 7.5 points at 140.05 minutes. These later quality gains do not change the nearly identical time to the goal's 6-point threshold: 40.27 minutes for control versus 40.14 for treatment. This supports retaining continuation as a quality candidate while prioritizing the budgeted, early-implementation, and matched original experiments for efficiency. It does not justify claiming a twofold speedup or selecting a deployment cutoff retrospectively.

Evidence with exact source checkpoint paths and SHA-256 hashes: `/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/PAIRED_SCORE_THRESHOLDS_20260909T1824.json`. The filename is an analysis identifier; the JSON observation timestamp is authoritative.
