# Public efficiency tests before reference confirmation

The matched random15 RLM reference had banked 7/15 official top-2 points
at the 16:53:50 UTC observation, with 13/15 tasks complete. Its startup clock
began at 15:18:02 UTC. This is above the accuracy threshold but far beyond
the measured 17.50-minute runtime target. Repeating this configuration on
the confirmation panel before testing improvements would delay more useful
experiments. No success claim follows from the interim score.

The serialized GH200 order is now:

1. Finish the active matched random15 reference without changing its settings.
2. Public random15 with vision.
3. Public random15 entirely on 9B.
4. Public random15 with thinking disabled only for native compaction summaries.
5. Public random15 pseudocode handoff, with matched 27B and 9B coders.
6. The existing reference comparison on the separate confirmation15 panel.

Only two waiting controllers were replaced: confirmation 4122494 became
4144118, and all9B 4060068 became 4144126. Both exact process commands were
verified, with no children, no run STARTED/TERMINAL/COMPLETED markers, and
nonterminal old predecessors. Source bundles and prior receipts remain intact.
New bundles change predecessor/runtime paths only; model settings, task inputs,
seeds, output allowances, inference code and failure policies are unchanged.
Frozen-parser preflights and remote manifest verification passed. All six
current controller handles were verified live after replacement.

The 27B public-training15 panel is now reserved for small implementation
checks, normally 1–3 tasks. It is not evidence for public-evaluation promotion.
The local 9B training comparison remained at 6/15 in both arms, so saturation
of the selected 27B panel should not be generalized to every model or the
entire training dataset. Substantive comparisons use fixed public-eval panels;
learning experiments must exclude their validation tasks.

The full120 reference remains intentionally stopped at the user's request.
No new Vast instance was started; the approximately $5/day policy remains.

## Token accounting deployment

The host observer now records bounded, read-only vLLM counter snapshots tied
to the active arm, explicit model port, container identity and server start.
These counters include preflight, native summaries and active work. They are
separate from completed-task receipt totals and are neither billed tokens nor
per-item usage. Failed probes report unavailable data without changing scores
or declaring a run failed. Task completion requires all expected query indices;
banked partial answers can still earn their proper task-macro fraction.

Nineteen focused observer/readiness tests passed, including actual execution
of the remote probe source against fake Docker and HTTP services. Four host
observer services were restarted; no model or generation process was restarted.
The live 16:53:49 UTC sample reported 13,246,780 processed prompt tokens,
2,874,723 generated tokens, two active requests and no queued requests.

Receipts:

- `eval_out/opencode_rlm_matched_public_pairs_20260908/QUEUE_ORDER_CURRENT.json`
- `eval_out/opencode_rlm_matched_public_pairs_20260908/EFFICIENCY_PRIORITY_DISPATCH.json`
- `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/OBSERVER_METRICS_DEPLOYMENT_20260908.json`
- `eval_out/opencode_rlm_matched_public_pairs_20260908/METRICS_DASHBOARD_DEPLOYMENT_20260908.json`

The dashboard server was subsequently restarted with a separate arm-level
counter table. Ninety-five dashboard tests and a JavaScript syntax check passed;
the primary agent verified the served HTML and live API identity binding. This
was not a browser visual check. At 16:58:12 UTC the reference had 14 completed
tasks and 7.5/15 points; the server reported one running request and no waiting
requests. These are interim observations, not a completed-run result.

The future shared-server backfill adapter is being prepared separately. It is
not deployed into these frozen comparisons. Shared-resource throughput trials
must disclose contention and cannot substitute for isolated matched timing.

## Native compaction evidence and next decision

The read-only native SQLite audit at 17:07:46 UTC found 101 compaction messages
across the 15 task sessions. Compaction contributed 1,021,280 output tokens
(34.66% of assistant output) and 13,484.194 summed message seconds (31.91%
of summed assistant message time). These overlapping durations are not the
run's wall clock. See
[the native follow-up](opencode_rlm_current_public_random15_native_sqlite_followup_20260908.md).

Reducing summary cost is justified, but the remaining build/solver work is
substantial. A faster summary does not by itself demonstrate the required
score at 17.50 minutes. Vision, model size and explicit handoff remain important
tests because they can change how much solver work is needed, not only its
accounting overhead. The retired mixed-helper admission smoke remains retired
and is not part of the current six-run queue. Helpers were sparse in this
reference, so deploying two resident models is a lower priority until the
single-model efficiency tests report results.
