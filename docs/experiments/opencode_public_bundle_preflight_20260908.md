# Public bundle preflight and queue

The public-evaluation preparations exposed two interface errors before inference:
the first all9B draft retained the training-panel empty baseline, and the first
compaction draft used an arm output name the single-arm observer did not accept.
Both original drafts are preserved. Corrected bundles supersede them through
explicit receipts; no running experiment was modified.

`scripts/preflight_opencode_public_bundle.py` now checks the frozen manifest,
challenge hash, exact task IDs, query counts, canonical empty slots, and the
host observer's arm schema. An isolated Python child imports the frozen runner
and actual generation argument parser, checks model/context/output/concurrency,
and verifies challenge, baseline, submission and records paths. Imported
runtime modules must reside in the bundle and appear in its manifest. The
preflight performs no inference, host scoring, SSH or GPU actions.

The matched random15 and confirmation15 bundles, corrected all9B bundle, and
corrected compaction bundle pass. Both superseded drafts are rejected. The
older all9B parser lacks a configurable compaction-policy CLI field; this is
reported as unavailable rather than causing a false preflight failure. Its
existing default-compaction generation command remains unchanged.

The compaction follow-up uses `bundle_text_arm`, manifest
`275135aabe6b0963eb761ca4db74298a2fb62ceadd4d00b72e7da4e76ce7f938`.
Its normalized generation command differs from the frozen public RLM reference
only by `--rlm-compaction-policy qwen27_nonthinking_matched`. It preserves root
thinking, output budgets, seed20260910, public random15/23 queries, 27B NVFP4,
concurrency15, and the server configuration. It is a later sequential run, so
cache/order and stochastic variation remain comparison limitations.

Controller4070092 was dispatched to wait for the all9B run's terminal marker,
then independently requires an empty GPU. Its receipt and host-only scoring
artifacts live under
`eval_out/opencode_rlm_nonthinking_summary_random15_20260908`.
The read-only managed observer is
`arc-rlm-nonthinking-random15-observer-20260908.service`.
Queued status is not evidence of inference or a score. No additional Vast
spend was initiated.

Current sequence: matched random15 original/RLM, public vision random15,
matched confirmation15 RLM/original, all9B random15, compaction-treatment
random15, then public pseudocode teacher27/coder27/coder9. The later dispatches
and corrected runtime identities are documented below. The earlier
full120 run remains intentionally stopped at117 completed tasks, per the
user's later instruction.


Host-observer integration check: the first compaction observer launch failed
because the control directory lacked its local `challenges.json` copy. The
remote queue/model was unaffected. The exact frozen challenge file was copied
locally and the observer restarted; successive queued snapshots now succeed.
`--control` in the reusable preflight additionally verifies byte-identical
PLAN/challenge copies before starting a host observer. The receipt explicitly
reports whether this host-control check was performed.


The dashboard was restarted after the public compaction card passed the
focused observer/UI tests. Both 9B and 27B compaction APIs were checked live:
queued, valid bound dispatch receipts,15 tasks/23 queries, c15, correct models,
and no completed inference claimed. Verification receipt:
`eval_out/opencode_rlm_nonthinking_summary_random15_20260908/DASHBOARD_DISPATCH_VERIFICATION.json`.

At the initial preflight, public pseudocode teacher27 -> coder27/coder9 was
prepared but not dispatched. Its handoff, serial queue dependency and
task-by-task host scoring were subsequently reviewed before the dispatch
documented below. The new shared-server
supervisor is likewise a CPU prototype, not a deployed GPU scheduler. Neither
is reported as a scored experiment.

## Public pseudocode dispatch and host integration

The corrected checkpointed pseudocode run was dispatched at Unix
1788882286.506352 with controller PID4098264. Its exact run ID is
`opencode_rlm_pseudocode_crossmodel_random15_checkpointed_20260908`, plan hash
`3166c0534e695f08ade03b077b8bad5ea6cc8c1f783c7df55dd6f68553a23b06`,
and manifest hash
`4c678e80f53729452d2ea5c9a523ef59810d10b1c4f0ddb7d4fcceb2e0b35550`.
Remote `--validate-only` checked the actual source container identities and
all frozen runtime files; independent input checks confirmed 15 tasks,23 query
inputs, canonical empty submission slots and no solution-file transfer.

A direct process check confirmed PID4098264 live and waiting for the named
compaction predecessor, while the existing matched random15 RLM process and
GPU workload continued. This is queued work, not completed inference.

The existing managed summary observer now includes this explicit public queue
through its receipt-bound `DASHBOARD_SYNC.json`; no additional periodic monitor
was created. The observer removes a stale pending checkpoint journal only
after a successful remote absence check and otherwise retains the last coherent
checkpoint. Live clocks read the frozen queue's nested STATUS.clocks schema;
terminal clocks and pipeline timestamps stop advancing after completion.
Startup-inclusive stage time is retained separately from generation-only time.
Teacher time still must be charged to each coder comparison; whole-pipeline
elapsed includes both experimental coder arms and is not either standalone time.

The dashboard and observer services were restarted after133 focused tests,
Python compilation and JavaScript syntax checks passed. Live API verification
showed the public crossmodel as queued with a valid receipt and15/23 denominators,
and the matched random15 target as6 points within1050.266 seconds. The observer
logged a successful sync and continued updating the local3090 run. Browser
visual inspection was not part of this verification.

Evidence is in the corrected run's `ROOT_REMOTE_VALIDATION.json`,
`ROOT_INDEPENDENT_REVIEW.json`, `DISPATCH_RECEIPT.json`, and
`DASHBOARD_DEPLOYMENT_VERIFICATION.json`. The earlier preparation-only review is
preserved as historical evidence and superseded in launch status by the dispatch
receipt. Public vision was still awaiting its own review at that point; the
later dispatch and admission correction are documented next.

## Public vision dispatch and image admission correction

The later reviewed public vision run is now queued as
`opencode_rlm_matched_public_vision_random15_20260908`, controller PID4106657,
dispatched at Unix1788883020.6260872. It waits for the public pseudocode queue
to finish and then requires an empty GPU. The authoritative runtime is
`bundle_public_vision_admission12`, plan hash
`1a7d1fd707c846aae71e6acbd619e375963b5fec06412d67ab427b7d887c8aa1`
and manifest hash
`4fc87e7794e22792a6c64390e97117d2caf4969cbc164316289cfa99e95e1a7c`.
Earlier preparation bundles are retained and were not dispatched.

Rendering every public-panel task exposed an admission error in the original
draft: three tasks need 10, 11 or 12 images, exceeding its nine-image limit.
The corrected server admission is12. All rendered images fit its1024-pixel
dimension limit (observed maxima984 pixels wide and1020 high, including labels
and margins). The frozen runner now checks the entire panel before queue/GPU
admission. Tests reject both insufficient image count and oversized rendered
dimensions, as well as query outputs in the generation input.

The normalized vision generation command matches the actual current public
text RLM command except the vision flags and necessary paths/ports. It retains
c15, seed20260910, root thinking, client context65536, output32768, and the
27B NVFP4/MTP2 server settings. The public random15 panel remains15 tasks and
23 queries, with its six known prior training/collection IDs disclosed.

Remote CPU validation and a live process check passed. The managed read-only
vision observer is syncing queued state; this is not evidence of inference.
Dashboard deployment on2026-09-08 at16:07UTC passed157 focused tests plus
JavaScript syntax checking. Its live public vision API reports the corrected
plan, valid dispatch,15/23 denominators, c15 and six overlap IDs. Evidence:
`ROOT_REMOTE_ADMISSION12_VALIDATION.json`, `DISPATCH_RECEIPT.json`, and
`DASHBOARD_DEPLOYMENT_VERIFICATION.json` under the public vision control folder.
Only the dashboard service was restarted for this deployment; active solver
and server settings were preserved. No Vast allocation was made.

## Queue priority revision at16:22UTC

Vision was moved directly after the active text reference, rather than waiting
until the end of every other experiment. Before replacing the two affected
waiters, remote process checks verified their exact command lines, absence of
children, and absence of STARTED/TERMINAL/COMPLETED generation markers. Only
waiting controller PIDs4023059 and4106657 were terminated. The active reference
PID4039838, model server, local3090 run and three other waiters were preserved.

The replacement vision controller is PID4122493, using
`bundle_public_vision_admission12_priority`, plan hash
`734f265deec6618789e798d0c6e43145e492670047b01a4e6c969ffdb74d9b16`,
manifest `de1bd291ccf346a49a5dacdaf660787cb053df404b2403df0ad376d15a070244`.
Its predecessor is the current matched random15 reference. The replacement
confirmation controller is PID4122494, using `bundle_after_vision`, plan hash
`0fca70ddc22df3383df7098a7f5307d5a59563dac3c7a241ee5c357ecb43e3e5`,
manifest `e62868eb58d405cd37b1b00f7c52b9b2923446628d2881e1fbc6d970370321ca`.
Its predecessor is the public vision run. This forms an acyclic serial queue;
all remaining predecessor paths are unchanged.

Both original bundles and dispatch receipts are retained. Plan differences
are limited to predecessor and, for vision, its new remote bundle path.
COMMANDS.json changes only embedded bundle paths. All inference settings,
inputs, policy code, image admission, seeds and denominators remain identical.
Local actual-parser preflight and remote frozen-manifest checks passed for
both replacements; the full vision parser/render preflight also passed remotely.
Both replacement processes were verified live after dispatch. The read-only
observers use the updated control plans and unchanged scoring/archive paths.
Per-control evidence is saved in `QUEUE_PRIORITY_CHANGE.json`,
`PRIORITY_PREFLIGHT.json`, `PRIORITY_REMOTE_VALIDATION.json`, and the current
`DISPATCH_RECEIPT.json`. This priority revision supersedes the earlier queue
order and controller identities, not any completed experimental result.
