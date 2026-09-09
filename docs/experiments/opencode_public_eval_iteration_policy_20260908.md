# Public-evaluation iteration policy

The selected 27B training15 panel is nearly saturated: the completed summary
comparison scored 14/15 and 15/15. It can expose runtime or infrastructure
problems, but it is insufficient evidence for public-evaluation promotion.
This does not establish saturation of the full training dataset or of the 9B
model. Existing frozen runs are preserved.

Future routine checks should use 1–3 training tasks for prompt/tool/output
smoke tests, followed by substantive comparisons on the frozen public random15
panel. Use the separate confirmation15 panel before promoting a winner.
Do not select or schedule solver work using query correctness. Labels and
scoring stay host-side; generation receives only demonstrations and test inputs.
Learning experiments must remain task-disjoint from their evaluation panels.

The random15 panel has 15 tasks and 23 queries. Its six documented prior
training/collection IDs remain disclosed; it is not historically untouched.
The confirmation15 panel has 15 tasks and 24 queries and no known overlap with
our training/collection IDs. Model pretraining exposure is unknown for both.
Repeated experimentation on random15 makes it a research validation panel,
not independent confirmation evidence.

The completed matched original OpenCode random15 arm scored 3/15 official
macro-averaged top-2 points in 2100.5326447486877 seconds including startup.
Thus the numerical candidate target on that panel is at least 6/15 points in
at most 1050.2663223743439 seconds. The original arm's no-code failures were
audited as documented below; successful controller exit alone does not validate the protocol.
A banked score checkpoint at the time threshold is distinct from full-run
completion, and neither replaces separate-panel confirmation.

Reference: eval_out/opencode_rlm_matched_public_pairs_20260908/random15/MEASURED_TARGET.json.
The dashboard now computes each pair's runtime threshold only from a completed,
successfully exited original arm with a finite positive startup-inclusive clock.
For a running candidate it reports elapsed time as of the host observer's
snapshot, so a stale observer does not create a continually advancing clock.

The user's later instructions keep full120 stopped at its preserved partial
result and cap Vast spending around $5/day. No new Vast allocation is part of
this change. Public-evaluation jobs remain serialized on the GH200 until a
validated shared-server scheduler is integrated; the CPU supervisor prototype
is not evidence of deployed cross-experiment backfill.

The still-running local 3090 early-source pair is a separate 9B training
experiment. Its immutable score receipts use the shared server's original
launch time, so the second arm's reported global-clock duration includes the
control arm's preceding work. An interpretation receipt is saved at
`eval_out/opencode_rlm_local9b_early_source_pair_training15_20260908/ARM_TIME_INTERPRETATION_20260908.json`.
It separates arm generation time and a reconstruction with the measured shared
startup. That reconstruction excludes preflight/setup and is not a matched
end-to-end measurement or a basis for promotion. Runtime settings and original
checkpoint receipts were not changed.

At the random15 half-baseline threshold (1050.266 seconds), the latest banked
RLM checkpoint held 3/15 points from three completed tasks. A coherent host
observation after the threshold still showed that same frontier. This setting
has not demonstrated the 6-point target by the required time. The uncapped
reference continues unchanged. Evidence and the exact observed score snapshot
are preserved in the random15 control directory as
`HALF_BASELINE_CHECKPOINT_AUDIT.json` and
`HALF_BASELINE_LIVE_SCORE_SNAPSHOT.json`.

The completed baseline audit (`opencode_original_random15_baseline_audit_20260908.md`
and its JSON receipt) verifies that the current original/RLM pair shares the
random15 panel, model/server configuration, seed20260910 and c15. Their policy
differences are intentional. The older 6/15 c4 result uses a different, smaller
panel and is not directly comparable. The audit found no fatal server outage;
12 tasks without committed candidates were associated with training failures
and the original policy's configured stage/rescue censoring. Query-row counts
can repeat task-level stage metadata and must not be interpreted as independent
model-call counts. Historical runner-version equivalence remains a limitation.

The2026-09-08 16:08UTC live observation has9 of15 RLM tasks terminal and
6.5/15 official top-1/top-2 points banked (43.33%) at2998.415 seconds including
startup. This is an interim full-panel-denominator score, not9/9 accuracy or
a completed run. The earlier6-point checkpoint was reached around35.02 minutes,
already beyond the17.504-minute target. More later solves cannot retroactively
satisfy that runtime gate.

The local9B dashboard timing correction was deployed at16:07UTC. Unlike the
earlier interpretation receipt, its standalone projection charges measured
server startup, shared preflight before the first arm, and the selected arm's
own setup and generation interval. Shared preflight is charged once per
standalone comparison; the second arm's wait for the control is excluded.
Both the shared sequence clock and this reconstruction remain visible, and
the reconstruction is explicitly provisional while either arm or its final
host scoring is unfinished. It is not an independently measured cold start.

The subsequent16:24UTC deployment passed142 focused tests and live API checks.
The local dashboard now defaults to the running early-source arm, while an
explicit arm selection remains supported. Its completed control now has a
final host score of6/15 top-1 and top-2 from the last immutable early-selection
checkpoint, with predictions available for9 of15 queries and the full-panel
denominator retained. The final receipt binds successful producer/consumer
termination, complete task/query records and the selected checkpoint hashes;
interim receipts remain unchanged. This is the final early-selection result,
not a substitution of the separate mutable pilot submission. Treatment and
pair timing are still incomplete. No training-panel result is promoted to the
public-evaluation goal.
