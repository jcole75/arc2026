# RLM helper-call metadata audit

Correction after source review: the pseudocode row below inspected an obsolete
prepared bundle, not the actual checkpointed teacher run. The actual public
teacher `opencode_rlm_pseudocode_crossmodel_random15_checkpointed_20260908`
finished with 14 valid handoffs and one failed task. Its per-task records use a
different schema and the local archive inspected here contains handoff artifacts,
not a complete helper journal collection. **Helper-call counts for that actual
teacher are unverified.** The original receipt remains preserved as evidence of
what the extractor inspected; its teacher row must not be interpreted as the
current teacher lifecycle. The five timeout observations from the text27 and
nonthinking27 journals are unaffected.

As of 2026-09-09T02:02:31Z, this read-only audit inspected only task-record
metadata, `rlm_calls.jsonl` journal metadata, lifecycle markers, and the
current helper defaults in `scripts/arc_rlm_support.py`. Prompts, responses,
solver source, query inputs, host scores, and labels were excluded from the
reported data.

The machine-readable receipt is
`/media/jcole75/8T/arc2026-runs/opencode_rlm_helper_call_audit_20260909/HELPER_CALL_AUDIT_RECEIPT.json`
(SHA-256 `eba8c77a6faa04b5158f00834d4b183221333bc6903bbd5fc20f6526b35ad0d7`).
The bounded extractor is beside it at
`audit_helper_calls.py` (SHA-256
`9dea717103034faa36c7f5f0c0959ce26f8a1ed83a4b937ac736ae021d15795a`).

The current helper defaults in
`/home/jcole75/arc2026/scripts/arc_rlm_support.py` (SHA-256
`371f14976cc4a4fd54d3c9ea77512e13d61612dfc2146936065d7fb521da05d7`) are a
90-second helper wall deadline, 8,192 requested output tokens, at most two
calls per task, and an independent 1,800-second transport idle ceiling.

## Observed journals

| reference | task records | tasks with helper calls | finished helper calls | timeout at 90s | natural finish | configured max tokens | usage-complete events |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| text27 public random15 | 23 raw / 15 unique | 4 | 4 | 4 | 0 | 8,192 | 0 |
| nonthinking27 public random15 | 23 raw / 15 unique | 1 | 1 | 1 | 0 | 8,192 | 0 |
| obsolete prepared pseudocode bundle (not the actual teacher run) | none | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| current all9B autonomous random15 | 1 raw / 1 unique, active | 0 observed | 0 | 0 | 0 | unavailable | unavailable |

The text27 journals are under
`/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/pilot/scratch/`
for task directories `2d0172a1`, `aa4ec2a5`, `dd6b8c4b`, and `faa9f03d`.
Each has a started and finished event. The finished durations were
90.004858, 90.006375, 90.006303, and 90.001801 seconds, respectively, for a
mapped helper-stage sum of 360.019338 seconds. Every finished event has
`TimeoutError: timed out`, `finish_reason=null`, `usage_incomplete=true`, and
an empty usage object.

The nonthinking journal is
`/media/jcole75/8T/arc2026-runs/opencode_rlm_nonthinking_summary_random15_20260908/text/pilot/scratch/scratch_4c7dc4dd/rlm_calls.jsonl`.
Its single finished call lasted 90.007164 seconds and has the same timeout,
empty-usage, and incomplete-finish metadata.

The obsolete pseudocode bundle inspected by this extractor was prepared but never dispatched:
`eval_out/opencode_rlm_pseudocode_crossmodel_random15_20260908/PREPARATION_RECEIPT.json`
records `status=prepared_not_dispatched`. It does not represent the actual
checkpointed public teacher run; see the correction above.

The current all9B autonomous run is still marked `QUEUED` and `STARTED`
without `COMPLETED` or `TERMINAL`. Its current one-record snapshot reports
zero helper calls, and a bounded search under
`/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908`
found no `rlm_calls.jsonl`. This is an observation of the current archive,
not evidence that no future helper call will occur before the run completes.

## Interpretation

Among the five helper calls that actually started and wrote journals, all five
hit the 90-second wall deadline; none naturally completed and none supplied
usable token-usage metadata. The configured 8,192-token limit is an allowance,
not an observed completion count. Since usage is absent and incomplete, the
auditable generated-token lower bound is zero; no stronger token claim is
justified from these journals.

The wall cap clearly clips every observed helper that was invoked, but helper
invocation itself was sparse: 4/15 text27 tasks and 1/15 nonthinking27 tasks
started a helper. The data therefore support “90 seconds clipped all observed
calls,” not “most tasks used a clipped helper.” The zero-call tasks cannot be
used to estimate helper usefulness. A longer or uncapped helper arm would need
to be matched on the same runtime and panel and retain the existing transport,
task, and token limits; this metadata audit makes no quality or causal-speed
claim.
