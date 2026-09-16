# Native continuation: running one-hour public30 comparison

A frozen control/treatment bundle pair was staged and dispatched for a
single exposed-development diagnostic. Both use the same 30 tasks/43 test
outputs, Qwen3.8-27B NVFP4/vLLM, seed 20260910, challenge order, c15 continuous
admission, and 3,600-second startup-through-cleanup budget as the current
feedback control. Neither arm enables inline training feedback or passive
candidate capture. The existing passive candidate disclosure is identical in
both. Treatment alone adds `--native-compaction-continue`; the source code,
including the pinned plugin generator, is otherwise byte-identical. The
[preparation receipt](opencode_native_continue_pair_preparation_20260914.json)
contains both manifest hashes and generated commands. No query labels are in
the bundles. The [remote stage receipt](opencode_native_continue_remote_stage_20260914.json)
records both frozen bundle hashes.

This is **not a new mechanism**. The earlier random15 native continuation
[exploratory run](opencode_native_treatment_execution_efficiency_20260909.md)
ended at 9.0/15 task-macro top-2 points after an external stop at 269.7 minutes,
versus 7.5/15 in 248.0 minutes for its control. They reached approximately six
points at nearly the same 40-minute mark. That result indicated possible
quality improvement on an exposed panel but did not establish faster charged
throughput at a fixed hour; its 15 tasks were admitted together, so it did not
test replacement-task admission. The current prepared public30 pair addresses
those limitations if it is selected after the feedback pair is adjudicated.

The predecessor inline-feedback pair sealed at 8/43 versus 8/43, with only
nine distinct model-facing failure diagnostics, so this interface pilot took
the next GH200 slot. A one-seed win will still require paired replication and
independent confirmation.

The local isolated-sandbox smoke passed without GPU calls. Its
`compaction-continuation.jsonl` recorded one exact marked-continuation
replacement, and the subsequent fake-provider request contained the
replacement text and not the default text. The receipt is
`/media/jcole75/8T/arc2026-runs/opencode_compaction_continue_sandbox_20260914_preflight1/RECEIPT.json`
(SHA-256 `ced58e1b4b96511892081ef4d5214086b1ef2d3f32748aeb8d7f0f7996a1e099`).
The local OpenCode binary was 1.18.21; the GH200 binary currently reports
1.18.23. The [remote version-matched smoke](opencode_native_continue_remote_smoke_20260914.json)
also passed: the hook journal recorded one exact marked replacement and the
subsequent fake-provider request contained the replacement text, with no GPU
calls. On 2026-09-14 the control service
`arc-c15-native-continue-control-20260914-v1.service` started and treatment
service `arc-c15-native-continue-treatment-20260914-v1.service` queued behind
it. Both have `RuntimeMaxUSec=infinity`; the frozen budget wrappers charge
their own one-hour clocks after predecessor admission. Host scoring observers
are active and the dashboard shows control as running, treatment as queued.
The [dispatch receipt](opencode_native_continue_dispatch_20260914.json)
records observed unit states and bundle hashes. A [sealed-only wire auditor](../../scripts/audit_opencode_native_continue_wire_20260914.py)
and [pair collector](../../scripts/seal_opencode_native_continue_pair_20260914.py)
are prepared; the collector refuses to inspect capture archives while either
service is active.
The first *real* eligible compaction and forwarded-request check remains a
mechanism validation task for the treatment. The nested `arms[0]` metadata
retains a historical false flag, while the top-level plan flag drives the
verified generation command; the frozen treatment command has exactly one
`--native-compaction-continue` and the control has none.

The post-seal wire audit now separates an exact standalone synthetic
continuation text part from a request that only quotes the same words. The
mechanism gate requires a completed HTTP-200 treatment request with the exact
replacement and no exact default continuation in treatment. Journal part IDs
and downstream artifact timing remain a separate causal check; a score
difference without real exact exposure is not evidence for this hook. The
auditor and collector operate only after both services seal.
The auditor was copied to `/tmp` on the GH200; its SHA-256 matches the local
source (`8cea4097ec121c1f127e8c68147e3945b50199cf78c930dbcc1f4fcc4a93a355`),
and a no-bytecode import under the frozen bundle's Python path passed while
the control ran. The first `py_compile` attempt could not write to the
shared `/tmp/__pycache__`; this was a cache-directory permission issue, not
an inference or import failure. No active capture archive was read.

A second [sealed-only storage/wire auditor](../../scripts/audit_opencode_native_continuation_storage_20260914.py)
is prepared to join the hook journal's part ID to OpenCode's persisted marked
default part in a disposable SQLite backup, then to an exact forwarded
replacement in the same session. Eight focused hook/wire/storage tests pass,
and the SQLite part lookup was checked against the completed native synthetic
smoke database. The real treatment still needs this post-seal check. Because
provider requests omit native part IDs, a unique same-session prior journal
entry supports linkage but cannot prove an entire byte-for-byte pre/post
request diff or beneficial model behavior.

At the control's sealed cutoff on 2026-09-14, local mirrored records passed
the collector's stable pre/post submission and records hash checks. Control
scored **10/43 top-1 and top-2 outputs**, with 13/30 returned groups and
seven fully solved groups, in 3,606.91 charged seconds (9.98 correct outputs
per charged hour). Its returned groups recorded 23 distinct native synthetic
compaction part IDs and 5,583,614 input / 575,789 output completed-step
token counters. Those counters omit unfinished groups and interrupted turns;
reasoning was not separately reported. The treatment started after the
control terminal marker and has its own clock. No paired conclusion is
available until treatment seals and both wire/storage audits run.
