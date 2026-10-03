# ARCsmith notebook integration validation

September 24 follow-up: the ensemble's admission handoff is repaired and saved
as version 4 without a GPU run. Its 26 CPU tests and exact remote source check
are documented in [the admission audit](arcsmith_admission_repair_and_confidence_20260924.md).
The physical-GPU results below apply to the earlier tested versions.

The approach was named **ARCsmith** on September 24. The existing Kaggle entries
were renamed **ARCsmith L4x4** and **NVARC + ARCsmith L4x4**, preserving the tested
version 2 and version 3 runs and their outputs. Local notebook markdown and the
builder use the new name; executable code cells are unchanged. The completed
Kaggle versions retain their original notebook-body text until the next source
upload. No extra GPU run or unexecuted replacement version was created for naming.

Scope: finish the standalone OpenCode and NVARC plus OpenCode notebooks with
project Python in ordinary, editable notebook cells. Model weights, binary
runtimes and offline package wheels remain attachments. No competition
submission is authorized or made by this validation work.

Final status: both exact uploaded notebooks completed their physical four-L4
integration tests. Standalone version 2 scored 4/4 test outputs in 14.42 minutes;
ensemble version 3 scored 3/3 in 22.18 minutes. These are deliberately easy
training canaries, not public evaluation or competition results. All 20 local
regression tests passed. Both Kaggle sessions ended with `COMPLETE`.

User budget constraint: preserve 10 Kaggle GPU-hours. Launches use a 40-minute
startup-inclusive public notebook budget and request a 45-minute Kaggle session
limit. Four L4s are accounted for as four GPU-hours per wall hour. The launcher
checks quota immediately before upload and allows an additional safety margin.
The API session limit is not treated as proof of termination: live sessions
and account quota are checked externally too.
Tests are serialized by default. A new launch requires at least 13.25 unreserved
hours (10-hour floor, three-hour maximum four-GPU run, and 0.25-hour margin).
An explicit paired validation is allowed only with at least 16.25 unreserved
hours, accounting for both complete three-hour caps before launch.
The external watcher checks every 45 seconds and requests cancellation at
10.25 actually unused hours. Kaggle's temporary session reservations are
tracked separately from consumed hours; they must not be counted twice.
The standalone watcher uses a larger 10.6-hour margin while the pair is active.

## Repairs

- Removed the standalone notebook's leftover exception refusing hidden reruns.
- Enabled real visible model execution in the ensemble; previously its visible
  path stopped after structural checks.
- Started the shared clock before setup, and made the NVARC training deadline
  respect it. Normalized false-valued rerun environment flags.
- Removed shadowed legacy runtime function definitions.
- Added a fixed, blind public training integration panel: `67a3c6ac`,
  `3c9b0459`, `0d3d703e`. NVARC attempts the first task; the other two remain
  genuine unattempted slots for OpenCode. Hidden reruns ignore this panel and
  retain full competition inputs and production policy.
  Standalone version 2 replaces `0d3d703e` with the real two-test-input task
  `25ff71a9`, exercising shared-solver publication and multi-test-first order.
- Added post-execution scoring and explicit acceptance checks. Completion
  requires a model-written, training-verified solver, full submission coverage,
  successful runner exit, and the public deadline. The ensemble additionally
  requires real primary answers to be preserved and an empty slot to be filled.
- Kept public label reading out of the ensemble's intermediate publisher;
  final host scoring occurs after model/sandbox shutdown.
- Confirmed NVARC `save_strategy="no"`: these notebooks do not accumulate TTT
  training checkpoints.
- Replaced the old readable-notebook launch scripts, which used a two-hour
  timeout and an 8-hour quota floor, with the current reserve-aware launcher.
- Added hidden-run recovery for an optional OpenCode failure. The final
  submission must still be structurally valid and preserve every retained
  NVARC answer. Public integration checks continue to fail if either model
  does not execute successfully. This recovery change is included in ensemble
  version 3; the failed version 2 did not contain it.
- Fixed a real version-2 handoff failure: `atomic_write_json` appended a newline
  to the 196-byte primary submission, so the strict 197-byte-file checksum no
  longer matched the successful primary receipt. Answers were unchanged.
  Handoff now atomically copies the original bytes into the primary backup and
  root submission. The strict checksum gate remains; changed answers still fail.

## Evidence and current state

Evidence directory: `work/opencode-inline-validation-20260923/`.
The final `VALIDATED_NOTEBOOKS.json` index binds both notebook checksums to their
exact Kaggle versions, downloaded acceptance reports, verified diagnostic archive
hashes, successful session completion, and the final quota snapshot.

Local focused regression suite: 20 passed. Both notebook sources compile;
source manifests and the actual embedded runner CLI contract validate without
starting GPU processes. This is not physical L4 acceptance.

Standalone target:
<https://www.kaggle.com/code/jcole75/arcsmith-l4x4>

Ensemble target:
<https://www.kaggle.com/code/jcole75/nvarc-arcsmith-l4x4>

Standalone version 1 was launched at 00:03 UTC September 24 (September 23 local)
with source SHA-256
`2ea5ac0d67f953d8ed4821b066dd1d8bb0fe4ee0f7ac513b054768c99428b67d`.
This version was canceled before model readiness; it did not produce a solver.
The uploaded standalone source was downloaded again: all 32 cell types and
contents match the local candidate exactly. The normalized source checksum is
`9ff7fa8753cca65d6a9e6c3813bafb5da59b0af04bc647466ba34103c3df92e7`.

Ensemble version 1 was briefly launched, then canceled when Kaggle unexpectedly
reserved about 9.97 GPU-hours, reducing unreserved quota below 10. The remote
state was verified as `CANCEL_ACKNOWLEDGED`; only an empty log was returned.
This canceled version provides no model-execution or accuracy evidence. The
reservation was released, restoring 19.89 unreserved GPU-hours. Subsequent GPU
tests are serialized by default, with the explicit paired exception and quota
checks described above.

Standalone version 1 was also canceled conservatively after another temporary
reservation. Its downloaded artifacts distinguish the long provisioning wait
from notebook execution: the first cell began at 00:26:14 UTC, about 23 minutes
after upload. During roughly four executed minutes it confirmed four 23,034-MiB
L4s and passed the CUDA linker, PRoot Python/native-tools/RLM-bridge, and
compaction-route checks. The server was still starting when canceled. Its
placeholder submission is not an inference or accuracy result. These two early
cancellations were unnecessary once the reservation accounting was understood.

Ensemble version 2 was launched at 00:33:37 UTC September 24, with 19.74
unreserved GPU-hours and source SHA-256
`d38c6b7bbad2d1fcf0779faf97807308978265a06a827de927735304ec01a62d`.
It executed from 00:49:35 UTC after about 16 minutes of provisioning. NVARC
completed at 00:53:25 UTC (230.8 seconds from the first cell), with successful
starter/wrapper exit, seven decoded samples, one real retained candidate, and
a full three-task submission. The actual CUDA cached-attention check reported
zero maximum absolute error. The notebook then failed at the byte-checksum
handoff issue above, before OpenCode or final scoring. Artifacts are in
`ensemble_v2/`; this proves NVARC execution, not combined acceptance.

All 43 uploaded ensemble version-2 cell sources match the preserved local
snapshot exactly (`ensemble_v2_remote_source_check.json`). After the handoff
repair and hidden recovery checks passed, ensemble version 3 was uploaded at
00:57:59 UTC, with 19.065 unreserved GPU-hours. Its source SHA-256 is
`3d1c776224e25cc219dd2f60c07f6316435e5f2bb19a13038e9581b954d4df85`.
The repaired strict primary handoff passed on the physical L4 run.

Standalone version 2 was uploaded at 01:02:02 UTC with 18.933 unreserved
GPU-hours; the launcher required 16.25 because the ensemble was already active.
Its notebook SHA-256 is
`9967f70f4c8c38fd5b9d70f4685c61df074a302ba7ad3dd4765f6915b5ab9cc8`.
The combined maximum GPU allocation of these two 45-minute tests is six
GPU-hours, preserving the user reserve. Both are externally watched. Neither
notebook has been submitted to the competition by this work.
Standalone version 2 completed successfully. Its downloaded `INLINE_ACCEPTANCE.json`
passes every integration check and reports 4/4 top-1 and top-2 test outputs across
three tasks, including both outputs of `25ff71a9`. All four records have
`source_written=true` and `training_ok_final=true`; the two-test task uses one
shared solver. The general programs perform horizontal reflection, 180-degree
rotation, and cyclic row shifting. No direct-grid candidate requests or no-write
rescues were needed. Per-task elapsed time was 87.03, 87.72, and 94.53 seconds.
The competition runner started at 734.6 seconds; startup-inclusive notebook
completion was 865.24 seconds (14.42 minutes), with successful runner exit and
server shutdown recorded. Kaggle reported `COMPLETE` at 01:21:39 UTC. Artifacts
are in `opencode_v2/`, including the final submission, records, model-written
source, receipts, and a 69,311,797-byte diagnostic archive.

Ensemble version 3 reached model readiness at 955.6 seconds and started its
OpenCode runner at 999.5 seconds from the first cell. It completed in 1,331.00
seconds (22.18 minutes), with every `INLINE_ACCEPTANCE.json` check passing and
3/3 top-1 and top-2 test outputs. NVARC attempted only `67a3c6ac`, retaining its
actual attempt 1. OpenCode filled attempt 1 for the two genuinely unattempted
tasks, `3c9b0459` and `0d3d703e`; all three returned solver records are
model-written and training-verified. Per-task times were 74.05, 82.82, and
295.90 seconds. No direct-grid fallback requests ran.

Downloaded `nvarc_submission.json` and `nvarc_last_valid_primary_submission.json`
both retain the original 196 bytes and SHA-256
`6a4e99c8c0dd3c53e9e822a77dbc9333b10c4dcc240fd851ba568eb33225e71f`,
matching the successful NVARC receipt. A separate local comparison confirms the
kept primary answer is unchanged in the final submission. The final file hash is
`8f704c4cb88f103f798ec008b02b3ba6d15152a514436bd19008e3663f1600bb`.
The model server shutdown is recorded, and Kaggle reported `COMPLETE` at
01:29:43 UTC. Artifacts are in `ensemble_v3/`.

At that completion check, Kaggle reported 17.8218 GPU-hours unused and zero
reserved hours. The 10-hour reserve was preserved. No further GPU tests are
queued for this notebook validation.

The actual notebook-level Python and all embedded Python files also pass an
undefined-name check (`ruff --select F821` on extracted source). A future
CPU-only correction can be uploaded with the launcher's `--quick-save` option,
which explicitly uses Kaggle's `QUICK_SAVE` execution type and creates no
additional GPU validation run. Do not present a quick-save as new physical GPU
evidence.

The engineering panel is deliberately easy. Its scores establish integration
behavior only, not ARC-AGI-2 evaluation quality or hidden competition score.
