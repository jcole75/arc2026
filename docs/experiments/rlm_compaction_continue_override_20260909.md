# Native compaction continuation override

The current autonomous 9B traces contain the native OpenCode continuation that
permits stopping to request clarification. In the final retained content,
`4c7dc4dd` asks whether to implement and `2d0172a1` asks which approach to pursue.
This contradicts the intended unattended artifact-delivery workflow. It does
not prove the model had a correct general transformation ready to deliver.

The deployed remote binary reports version 1.18.23. Its
[pinned compaction source](https://github.com/anomalyco/opencode/blob/v1.18.23/packages/opencode/src/session/compaction.ts)
creates the continuation as a synthetic user text part with the
`compaction_continue` metadata marker. Wrapper compaction disabled does not
disable this native compaction path.

`scripts/arc_opencode_compaction_continue.py` prepares a project-local plugin.
It replaces only the exact default continuation when all of these match:
user role, text part, synthetic true, compaction_continue true, exact text.
Manual user messages, summaries, tool output and media-overflow notices remain
untouched. The replacement asks the solver to continue autonomously, save a
general transform and training-verify it, retaining the query-execution boundary.
The plugin records only time, part/message IDs and the intervention name.

Two Node-backed tests exercised the real JavaScript hook, including negative
cases and repeated invocation. Both passed. OpenCode auto-discovers `.js`/`.ts`
plugins; the staged file uses `.js` and has no external package imports.

## Native provider proof

`scripts/smoke_arc_compaction_continue_native.py` ran local OpenCode 1.18.21
against a loopback fake provider, with separate configuration/cache/data paths.
The native summarize endpoint generated an automatic continuation. The hook
changed it before the subsequent actual provider request. A later follow-up
also received the changed continuation. Four provider requests were captured
as metadata: initial solver, compaction, automatic continuation and follow-up.
The last two contained the replacement and excluded the original continuation.
The additive artifact contract and built-in system prompt remained present.

Receipt: `/media/jcole75/8T/arc2026-runs/opencode_compaction_continue_native_20260909/RECEIPT.json`.
Plugin SHA: `8280284be152a337175822fe2037aece1ebcc691e415a2d1d03059cec3ed627a`.
No GPU, ARC data or correctness scoring was involved. The native process stopped
after the smoke. Journal entries may repeat for the same part across requests;
they count hook applications, not distinct compactions.

## Isolated sandbox proof and remaining experiment gate

The runner now accepts an explicit `native_compaction_continue_plugin_sha256`
opt-in, restricted to the isolated bubblewrap backend. It checks the staged
plugin hash, rejects additional configured plugins, mounts the plugin read-only,
and omits `--pure` only for this treatment. Defaults retain `--pure`.
Root verification: 58 tests passed, 1 skipped across the backend and plugin tests.

`scripts/smoke_arc_compaction_continue_sandbox.py` used the production sandbox
builder and Unix-socket model relay with the real local OpenCode 1.18.21 binary.
A small controller inside the isolated namespace drove native `serve` and
`summarize` instead of the ordinary `run` command. All three fake-provider
requests completed. The automatic continuation contained the replacement,
excluded the default text, and retained the built-in system and additive artifact
instructions. One distinct native continuation was transformed.

Receipt: `/media/jcole75/8T/arc2026-runs/opencode_compaction_continue_sandbox_20260909/RECEIPT.json`.
This fresh sandbox passed without staging a node_modules tree; an initially slow
startup was not a dependency failure. A separate runtime-staged check is only a
compatibility diagnostic. No GPU, ARC inputs or query answers were involved.

The evaluator and fallback CLI now expose `--native-compaction-continue`.
They stage the exact source before freezing the workspace, bind the digest in
run identity, pass it to the backend, and reject non-isolated modes. Root ran
the full evaluator/fallback suites after integration: 103 passed. The option is
independent of terminal artifact recovery and remains off by default.

The matched ARC experiment remains pending. No frozen remote bundle was changed.
Native hook execution does not prove
improved correctness, fewer compactions, or faster completion.

## Native event audit and recovery admission

A separate audit of direct native event fields confirmed 46 distinct marked
continuations in three completed tasks: 1 (`7b3084d4`), 7 (`4c7dc4dd`),
and 38 (`2d0172a1`). See `rlm_native_compaction_continuation_audit_20260909.md`.
The new normal-stage admission check accepts all three retained stage receipts:
returncode zero, timed_out false, no stop reason and no artifact-triggered stop.
This only proves that the future terminal-recovery mechanism can recognize the
observed termination pattern. It does not prove that a continuation will recover
a correct program. Current records and native sessions were not resumed or altered.

## Fresh matched public pair prepared

The preparation under
`/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_native_continue_random15_20260909`
contains a fresh `control_bundle` and treatment `bundle`, with no dispatch.
Both inherit the random15 challenge hash, seed 20260910, concurrency 15,
65536-token root context, 32768-token output limit, nonthinking compaction and
autonomous artifact contract. Terminal artifact recovery remains off.

Root independently rehashed the 24 common source files and four common input
files. Effective solver argv agree after normalizing run-specific paths and
the capture port and removing the treatment's single
`--native-compaction-continue` flag. `ROOT_REVIEW.json` records this review.
The copied driver also passes the shared seed through
`ARC_OPENCODE_SAMPLING_SEED`. Remote runtime preflight remains required.

The historical dispatch is not a matched control: the current evaluator,
fallback and backend have substantial intervening changes. `SOURCE_DRIFT.json`
records those differences, and `PREPARATION_RECEIPT.json` explicitly rejects
the historical match claim. The historical bundle was preserved. This prepared
pair is separate from the already queued autonomous 27B and recovered-coder runs.

## GH200 native 1.18.23 preflight passed

The frozen seven-file synthetic bundle ran through the production isolated
sandbox builder on the GH200 while the existing 27B evaluation continued.
The native binary was version 1.18.23 (SHA256
`ef8514274321679d97f1c7f2ad251890d7f073f2fca743859f379bff55085ac8`). All three fake-provider requests completed.
The native automatic continuation reached the provider with the replacement,
without the default clarification instruction, and with the system prompt and
autonomous contract preserved. One distinct marked continuation was transformed.
No GPU or ARC data was used; the sandbox process exited zero.

Local evidence: `/media/jcole75/8T/arc2026-runs/opencode_compaction_continue_cpu_preflight_20260909/remote_evidence/RECEIPT.json`.
Root independently checked the captured message flags and saved
`ROOT_REMOTE_PREFLIGHT_REVIEW.json`. This clears the native-runtime preflight
for the prepared fresh ARC pair; it does not dispatch the pair or prove score
or runtime improvement. The active evaluation and recovered-coder queue were
not modified.
