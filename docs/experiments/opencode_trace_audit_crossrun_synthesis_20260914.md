# Base c15 and Swift/vLLM trace-audit synthesis

This is a primary-agent reconciliation of the six ten-task audits for the
30-task/43-query exposed ARC-2 public-evaluation diagnostic. It is a diagnosis
of saved traces, not an independent confirmation panel or a causal comparison.
The two runs differ in model weights and runtime details; their outcomes cannot
isolate a single prompt or guard effect.

## Coverage and direct checks

The [base first](opencode_trace_audit_base_c15_first10_20260914.md),
[middle](opencode_trace_audit_base_c15_middle10_20260914.md), and
[last](opencode_trace_audit_base_c15_last10_20260914.md) reports assign ten
disjoint IDs each. Their machine-readable receipts account for 534 + 1,157 +
248 = 1,939 root HTTP requests. Two separately reconciled helper requests
bring this to the archive integrity receipt's 1,941/1,941 request/result rows.
The [Swift first](opencode_trace_audit_swift_first10_20260914.md),
[middle](opencode_trace_audit_swift_middle10_20260914.md), and
[last](opencode_trace_audit_swift_last10_20260914.md) reports cover the same
30 IDs in disjoint groups. They account for 623 + 619 + 137 = 1,379 root
requests; two helper requests bring this to the archive's 1,381 requests.
Swift has 1,371 result captures, so ten missing results remain an explicit
audit gap. The reports inventory incomplete response prefixes and absent
scratch trees; a task without a capture is not inferred to have failed.

I checked the six receipt ID partitions directly against each other and the
two `CAPTURE_INTEGRITY.json` totals. I also replayed the implemented active
deque detector against two original, unchanged rescue event logs. Base
`271d71e2` has 143 completed tools and no solver write: six-in-12 never
triggers, while six-in-24 first triggers at event line 86/tool 29. Swift
`269e22fb` has 320 completed tools and no solver write: both windows first
trigger at event line 41/tool 14. These checks match the corresponding
ten-task audit receipts. The six reports supply the wider per-request content
review, hashes, model-facing payload and event coverage; this synthesis does
not claim a second independent reading of every unique payload.

## What the traces support

Repeated **tool observations across model requests** are a large measurable
cost for a subset of tasks. The base audit finds exact repeated no-write
rescue observations in `d35bdbdc`, `446ef5d2`, `da515329`, `271d71e2`,
and `35ab12c3`. The Swift audit finds large no-write loops in `cbebaa4b`,
`269e22fb`, `71e489b6`, `31f7f899`, `da515329`, and `89565ca0`.
Thresholds differ by task and window; neither list is a count of tasks a
guard would solve. A prompt-only request-level repetition penalty is an
unverified intervention for these cross-request tool loops. In four sampled
Swift captured request bodies (sequences 1, 101, 789, and 1381), no explicit
`repetition_penalty`, `frequency_penalty`, or `presence_penalty` is forwarded.
That sample establishes the request fields, not the server's effective
defaults or the effect of adding a penalty.

The guard is not the whole bottleneck. Swift `271d71e2` produced very long
reasoning/length-limited responses with only nine nonrepeating tools and no
write. `78332cb0` made two malformed RLM helper calls (unsupported
`max_tokens`, then missing `context`). Several other tasks wrote source and
received training-only verifier errors or imperfect feedback; suppressing
read loops does not repair those programs. The model-facing helper contract,
candidate checkpoint, verifier feedback, and compaction state therefore
remain separate interface targets.

The live guard experiments constrain the next choice. The frozen unguarded
c15 repeat scored 9/43 official top-2 outputs in the charged hour, guard-12
10/43, and guard-24 8/43. These are single stochastic runs, with no promoted
guard policy. The guard-24 recovery on `247ef758` and `269e22fb` made novel
training probes and eventually wrote training-valid solvers; both tasks were
2/2 host-scored. The latter recovery took about 724 seconds before writing,
but its probes discovered the decisive shared-template/dihedral rule. A hard
stop or a universal immediate-write demand would risk that solve. The
[broader read-only replay](opencode_repeated_evidence_replay_20260914.json)
also found three late writes after an output-only repeat signal, so widening
the detector and stopping on it is not justified.

## Decision for the next interface treatment

Keep the running optional-DSL arm and both queued selection replications
immutable. Do not add a server repetition penalty or promote a broader
hard-stop guard from these traces. The next loop treatment should retain the
existing exact-call trigger and same-session recovery, preserve the latest
solver and training feedback, and change **only** how recovered work handles
unchanged observations versus novel probes. It should identify the exact
flagged observation, allow different evidence gathering, and record repeat
recurrence, first subsequent write, verification, charged time and final
host-scored outputs. Test against the exact-guard control on matched seeds
under the full clock, rather than treating fewer repeated calls as success.
The separate helper-API defect has already been corrected in the **local**
`scripts/arc_rlm_support.py`: `context` is optional and an explicitly capped
`max_tokens` is accepted and forwarded. The 14 focused helper-cap tests pass.
The current DSL and both queued seed-2 bundles retain the **old frozen**
`llm_query(question, context)` signature, so these tests do not establish a
fix in those runs. Preserve them for their comparisons. The
[prepared helper-signature treatment](opencode_c15_helper_signature_seed2_preparation_20260914.json)
copies the frozen seed-2 challenge-order control, patches only its helper
interface file, and passes a fake-HTTP functional smoke plus manifest and
generation-command checks. It is **not dispatched or scored**; any changed
helper cost must be charged to the same clock in a prospective comparison.

The prior [focused guard audit](opencode_guard24_recovery_deep_audit_20260914.md)
and [research ledger](opencode_harness_research_ledger_20260913.md) retain the
source hashes, exact trigger/recovery evidence, experimental caveats and
acceptance gates. Query labels were not deployed in the audited model
workspace; this synthesis uses task IDs only to locate traces, never as an
inference policy.
