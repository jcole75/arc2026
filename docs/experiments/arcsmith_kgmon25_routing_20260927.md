# ARCsmith routing to the lowest KGMon quartile

The candidate implements the user's September 27 routing change: prioritize
the lowest-scoring 25% of test items with two retained answers and replace only the second
answer when ARCsmith returns a verified result different from both existing
answers. Failed, missing, invalid, or duplicate results retain the original pair.

## Source and scope

- Candidate: `notebooks/arc2026-nvarc-arcsmith-kgmon25-20260927.ipynb`.
- Reproducible builder: `scripts/create_arcsmith_kgmon_targeting_20260927.py`.
- Base: immutable Kaggle v13 source at
  `work/arcsmith_score625_audit_20260925/inference_repl_repair_20260926/uploaded_source.ipynb`.
- Base SHA256: `f45e8623fa97befe78790b3cb4f9e5d555372972079b99013a75f00364e2d94e`.
- V13's official submission 56593108 scored 29.44. This is a historical control,
  not a score for the changed routing.
- Uploaded as private/offline L4x4 Kaggle **version 14** on September 27,
  2026 at 23:23 UTC using QUICK_SAVE. Remote source, dependencies and both L4
  selectors were verified. No new GPU run or competition submission was started.

## Admission and ordering

After NVARC finishes, reload its decoded sidecars with the existing ArcDecoder.
Apply the actual `getter_kgmon` to the samples matching each retained first-answer
grid. KGMon is higher-is-better: occurrence count minus the mean of per-sample
mean augmentation losses. Rank eligible answered test items in ascending order
and admit `ceil(0.25 * N)`, with deterministic task-ID/test-index tie breaking.
An item missing either answer is excluded from this ranked population and
remains in the later missing-answer phase, regardless of its remaining score.
The unit is a test item, not a whole multi-test task.

Missing, nonfinite, sentinel, or inconsistent score metadata is reported and
excluded from the ranked population. The frozen slot report must match the
current baseline, and the first answer must agree with the highest-scoring
decoded candidate. Neither test solutions nor scored outcomes enter admission.

Tasks containing selected items run first, ordered by their lowest selected
KGMon score. Missing-only tasks start in a separate phase **only after all
selected tasks have finished**, including all in-flight workers, and only if
the existing deadline leaves time. Spare workers do not start missing-only
tasks while selected tasks are running. If the selected phase consumes the
remaining budget, no missing-only task starts.

A multi-test task runs one shared solver, so a selected parent task may fill a
missing sibling output without a separate search. An answered sibling outside
the selected quartile cannot be replaced. Checkpoint resume removes completed
tasks before phase partitioning; pending selected tasks still block new
missing-only work. Failed selected attempts count as finished, preserving their
original answers rather than forcing retries.

## Merge contract

Selection never clears either NVARC answer or turns a retained answer into a
hole. Both remain in the fail-safe submission while ARCsmith runs. A selected
row with two retained answers has an explicit `replaceable: ["attempt_2"]`
annotation, separate from its unchanged `kept` and `empty` fields.

Replacing that slot requires a source-written, training-verified solver,
clean protocol, explicit execution provenance, and a valid returned grid.
The grid must differ from both original answers. Duplicate results, errors,
timeouts, invalid grids, and absent results leave both originals unchanged.
A genuine verified `[[0]]` grid remains valid. Ordinary missing slots retain
the established hole-filling behavior.

The final publication guard protects all first answers and every unselected
retained second answer. Any changed selected second answer must exactly match
the merge recomputed from the saved ARCsmith execution records.

## Unchanged compute settings

NVARC model/training/inference/rescoring source is unchanged from v13. Hidden
reruns retain 32 training examples, 16 inference views, and 8 rescoring views.
The existing public integration panel remains 8/2/2 with four tasks and five
outputs. ARCsmith retains 16 concurrent workers and one four-L4 tensor-parallel
server. No new reasoning cutoff or forced code-delivery stage is introduced.

## Evidence

The notebook embeds the admission helper and amended merge/scheduling code as
readable source. Its manifest binds all 21 inline files. Routing receipts include
scores, exclusions, selected IDs, the cutoff, input-only challenge and baseline
digests; merge receipts record replacement counts and protected-slot checks.
Dispatch receipts record planned, started, and completed task IDs for each
phase. The resume manifest includes the barrier policy so an older checkpoint
cannot silently reuse the previous scheduling semantics.

Validation completed: **102 CPU tests passed** (91 routing and 11 upload-format checks), Ruff passed, notebook schema
validation passed, the saved notebook exactly reproduces from the builder,
all eight NVARC source gates passed, and the actual embedded fallback CLI
accepted its arguments. No GPU process was started.

Candidate SHA256:
`59d737a526367800f8a04eb948962eed1c0e0e0591a02bb2403169707c67ff2a`.
Final candidate hashes and CPU verification results are recorded in
`work/arcsmith_kgmon_routing_20260927/validation_receipt.json`.
The small public panel can exercise ordinary holes; CPU regressions explicitly
exercise replacement of an already populated second answer. A subsequent
Kaggle run is still required to validate the changed routing in that runtime.

## Kaggle source-size repair

Kaggle rejected the initial 1,065,457-byte quick-save payload because it exceeded
its 1 MiB source limit. No version was created by either rejected request.
Reducing indentation in the largest embedded ARCsmith module saved 24,478 bytes;
its parsed AST and all string constants remain identical to the immutable v13
module. All eight NVARC sources remain byte-identical. The complete readable
source remains inline. The successful payload was 1,040,979 bytes.

Upload and remote verification receipts are in
`work/arcsmith_kgmon_routing_20260927/upload/size_repair/`.

## Authorized GPU validation

The user authorized one bounded GPU test after the v14 quick-save. A fresh
preflight found exact v14 unchanged, COMPLETE, no active validation, and
46.566737 unreserved GPU-hours. The launch gate will recheck these values;
the planned 4-L4, 4500-second provider cap costs at most 5 GPU-hours and
requires 15.25 available hours including the 10-hour reserve and margin.

The inherited v13 public panel had zero rows with two retained NVARC answers,
so running it unchanged would leave the new replacement path unexercised.
The validation candidate therefore adds an isolated public-only synthetic
routing canary, using the live GPU model and the same production fallback
runner, admission helper and merge implementation. Eight explicit fixture
answer pairs and fixture confidence values select two rows at the production
25% fraction. A novel returned grid must replace only attempt 2; a duplicate
must preserve the pair. A missing-only task must start after both selected
tasks reach terminal status, as verified from actual dispatch receipts.
Absent/error/duplicate merge replays are recorded separately from live
model evidence.

The canary has at most 600 seconds within the existing 4200-second public
clock. It cannot publish into or alter the real NVARC/final submission files.
Its synthetic tasks have no test-output labels in the model-visible challenge
file; fixture scores and baseline grids are explicitly test data, never
claimed as NVARC measurements or ARC accuracy results. The same four real ARC
tasks still run, train and infer with public 8/2/2 settings and are scored
separately after execution. The hidden-mode guard bypasses the canary before
any fixture creation or execution. Hidden 32/16/8 settings, real admission,
16-worker concurrency and merge policy remain unchanged.

Candidate builder: `scripts/create_arcsmith_kgmon_gpu_validation_20260927.py`.
Preflight, immutable source and launch receipts will be kept under
`work/arcsmith_kgmon_routing_20260927/gpu_validation/`.

Launched **version 15** on September 27 at 23:56:44 UTC; wrapper success at
23:56:53 UTC. Exact v15 source, private/offline settings and both L4 selectors
were re-pulled and verified at 23:57:04 UTC; status **QUEUED**, so execution and
GPU acceptance remain pending. No competition entry was submitted.

Immutable candidate SHA256:
`a94536d8c18f52a24b8621144a83ba19bd48ef13c48ae37be0c3d66f7323704e`.
The launch receipt records 46.566737 unreserved GPU-hours, no active validation,
and the unchanged 15.25-hour gate for this five-GPU-hour maximum run.
All 67 rerun routing/source regressions and 10 new canary/notebook checks
passed, including execution of the actual uploaded KGMon getter, the private
guard and failure-report preservation. The complete 22-file source manifest,
eight immutable NVARC source gates, actual fallback CLI, notebook schema and
all Python cells passed verification. Further indentation-only reduction of
`opencode_arc_runner.py` preserves its full AST and string literals; serialized
upload payload is 1,046,488 bytes.

The existing paused monitor was resumed for exact v15 at ten-minute intervals,
with terminal source/output audit, independent scoring and a stop after that
audit. It cannot launch another run or submit an entry. Completion is required
before claiming GPU validation passed.

### Remote rename and version reconciliation (September 28)

At 02:08 UTC the original slug returned 404. The authenticated kernel listing
resolved the same kernel ID, `135588004`, to
`jcole75/nvarc-arcsmith-l4x4-lower-quartile-kgmon`, with current metadata version
16. A fresh pull at 02:12 UTC confirmed that every cell type and source matches
the immutable v15 upload, and private/offline settings and both L4 selectors
remain unchanged. The latest session is **QUEUED**, with no output files or log.
This monitor did not upload or launch v16.

The CLI wrappers parse but do not transmit a version suffix. The underlying
SDK request classes do support `version_label="v15"` and `"v16"` for source,
status and outputs. Exact requests at 02:14–02:15 UTC resolved both versions,
confirmed matching cell source and returned **QUEUED**, empty logs and no
output files for each. This does not establish whether saving v16 started a
separate execution; the API exposes no run-history endpoint. The original v15
dispatch receipt remains authoritative for the authorized launch. Monitoring
continues exact v15 using the renamed slug and explicit request version labels.
Evidence is saved under `work/arcsmith_kgmon_routing_20260927/gpu_validation/`
in `exact_version_reconciliation.json`, `renamed_exact_v15_source.ipynb`,
`renamed_exact_v16_source.ipynb` and `status_latest.json`. No GPU result is
available.

### V15 terminal audit and separate v16 submission (September 28)

Exact v15 remained QUEUED through 10:48:54 UTC, then returned
`CANCEL_ACKNOWLEDGED` at 10:58:53 UTC and again at 10:59:51 UTC. Kernel ID,
version, source cells, private/offline settings and L4 selectors still matched
the authorized dispatch. The output endpoint returned no files, no next page,
an empty log and no failure message. The monitor did not request cancellation;
the endpoint supplies neither its actor nor its reason.

Dispatch to the first cancellation observation was 39,729.082091 seconds
(11:02:09). No RUNNING state was observed. That wall time includes queueing;
actual execution time, provisioning time and GPU consumption are not measured.
The complete terminal audit is `gpu_validation/terminal_audit.json`, with exact
source and status in `terminal_source_v15.ipynb` and
`terminal_status_confirmation.json`. `output/output_availability.json` records
the empty output response; `output/kernel.log` is the empty API log, not a
runtime trace.

All required runtime acceptance, synthetic canary, training/inference, solver,
submission and replay artifacts are absent. Synthetic routing integration,
all-eight-view execution, finite training, candidate coverage, empty searches,
primary preservation, real ARCsmith hole filling, NVARC/final top-1/top-2,
and added/lost solves are therefore **unmeasured**, not zero or passed. V15
GPU validation was not achieved. Its terminal audit is complete and the
ten-minute monitor was deleted; no replacement run was launched.

The user separately submitted v16. The authenticated competition API confirms
entry **56625906**, `scriptVersionId=353456223`, created at
2026-09-28 02:02:54.987 UTC, status COMPLETE, official **publicScore 28.89**.
The exact `version_label="v16"` source pull matches every immutable v15 cell.
Its visible session also returned `CANCEL_ACKNOWLEDGED` with no files or log.
Those visible-session observations are separate from the scored hidden rerun.
V13 entry 56593108 remains the historical 29.44 result (a 0.55-point difference).
The user reports that v16 finished unusually quickly, consistent with ARCsmith
not contributing after NVARC. The submission API does not expose execution
duration, so no numerical hidden runtime is asserted here. Provenance is in
`submission_audit_20260928/submitted_version_receipt.json` and `submissions.json`.

### Reproduced handoff defect and local repair

The exact submitted notebook contains a stale strict handoff gate in source
cell 43 (zero-based), before the ARCsmith runtime cell. Admission and job
construction correctly include fully retained pairs whose second answer is
selected by KGMon. The gate still computes expected task IDs only from
`bool(row["empty"])`. Consequently, any selected task with no missing sibling
is present in the actual plan but absent from the gate's expected set, raising
`OpenCode jobs do not exactly match tasks with NVARC holes` before server
startup. A mixed parent with a missing sibling can mask the bug because that
parent already appears in the old holes-only set.

CPU execution of the submitted guard using the routing fixture reproduced the
exception: the real plan contains `f0000000`, `f0000001` and `f0000008`, while
the old guard expects only `f0000008`. The repaired gate accepts the exact
union of KGMon-selected and missing-answer tasks and validates the frozen slot
report against the NVARC baseline before trusting replacement annotations.
It also honors the existing `replaceable_slots` compatibility alias; conflicting
canonical/alias annotations are rejected by that same validator.
The original submission hash, full task coverage, duplicate/extra/missing job
checks, task-atomic scope and unchanged primary submission checks remain.
`submission_audit_20260928/handoff_guard_reproduction.json` records the failing
submitted guard and passing repaired guard. This is a reproducible source
defect consistent with the score/runtime symptom; it is not a hidden-run trace.

Both notebook builders now apply the gate repair. The repaired GPU candidate
is saved separately as
`notebooks/arc2026-nvarc-arcsmith-kgmon25-handoff-repair-20260928.ipynb`;
the submitted sources and original launch identity remain intact. Only cell
43 differs from submitted v16. All 22 embedded files, including the eight
NVARC sources, model/worker settings, time budgets, routing and merge logic
remain byte-identical. The repaired serialized payload is 1,046,756 bytes,
with 1,820 bytes below the 1 MiB limit; source SHA256 is
`cc26949ddb9ce44d967615d4de5b4c15ba1b150625b3a0247a80a5b36381bd5f`.

All **125 CPU regressions passed in 8.75 seconds**: the existing 77 plus 48 new
full-cell cases using the actual builders and embedded modules. Notebook
schema, every Python cell, source manifests, actual fallback argument parser,
both NVARC source gates and Ruff pass. The new cases reproduce the submitted
failure, accept selected-only/missing-only/mixed parents and the compatibility
alias in hidden and public modes, and reject missing/extra/duplicate jobs,
partial parents, primary replacement, nonfinite scores, stale baseline grids,
conflicting aliases and missing admission metadata. Validation receipts and logs are under
`work/arcsmith_kgmon_routing_20260927/submission_audit_20260928/`.
The repair is local and CPU-tested; no new upload, GPU execution or competition
submission was performed. The unchanged live-model canary and real public ARC
panel still need a successful GPU validation before acceptance can be claimed.

### Authorized repaired validation v17 (September 28)

The user subsequently authorized uploading and running the repaired notebook.
Fresh preflight verified exact v16 unchanged and cancelled, the other ARCsmith
validation COMPLETE, and 46.566737 unreserved GPU-hours. One run was dispatched
at **12:39:20.931654 UTC** using the repository push wrapper with the explicit
renamed slug and existing title. The wrapper succeeded at 12:39:27.431646 UTC,
creating **version 17**, kernel ID **135588004**. No competition entry was
submitted.

At 12:40:14.222379 UTC, explicit `version_label="v17"` source/status/output
requests verified every source cell against the frozen repaired notebook,
private/offline settings and `NvidiaL4`/`nvidiaL4`. State was **QUEUED**, no
failure message, no output files and no log. The launch requests a 4500-second
provider cap, at most 5 GPU-hours, through the unchanged 15.25-hour reserve
gate. Source SHA256 remains
`cc26949ddb9ce44d967615d4de5b4c15ba1b150625b3a0247a80a5b36381bd5f`.

Immutable source, preflight, dispatch, launch log and verification receipts are
under `work/arcsmith_kgmon_routing_20260927/handoff_gpu_validation_20260928/`.
The read-only `check_exact_v17.py` checker preserves the explicit version label.

### Terminal v17 visible validation (September 28)

An exact `version_label="v17"` query returned **COMPLETE** with the frozen
source, private/offline L4x4 settings, output files and a kernel log. All seven
output-list pages were reconciled to v17; 140 JSON/log receipts and the log
were downloaded under `handoff_gpu_validation_20260928/output/`. The
83,025,420-byte artifact archive was saved on the 8T mount and matched the
runtime SHA256. This is visible notebook execution, not a scored competition
rerun. No v17 submission appears in Kaggle's submission list; the latest
scored entry remains the separate v16 submission 56625906 at **28.89**.

The synthetic GPU canary passed. Its admission selected exactly
`f0000000_0` and `f0000001_0`; both selected jobs completed and the phase was
exhausted before missing-only `f0000008` started. Independently comparing
the fixture baseline and output confirms that the real model's verified
`[[3]]` solver replaced only attempt 2 for `f0000000`, the duplicate for
`f0000001` left both slots unchanged, six control pairs stayed unchanged,
and `f0000008` filled its missing attempt. All three recorded solver sources
replayed on their training pairs and test inputs. This is a synthetic
integration result, not ARC accuracy.

On the four reused public ARC2 tasks (five test outputs), independent scoring
of the saved grids against the local evaluation solutions gives NVARC
**2/5 top-1 and 2/5 top-2** and the final merge **3/5 top-1 and 3/5
top-2**. ARCsmith added the `aa4ec2a5_0` solve and lost none; both genuine
NVARC primary slots were preserved. The other two ARCsmith-filled attempt-1
holes did not solve. NVARC completed all **8/8** planned inference views
with three finite training receipts, but only **2/4** attempted queries
produced candidates; two completed searches were empty. The real public
panel had no fully answered baseline pairs, hence no real KGMon-selected
replacement and no direct real-panel accuracy evidence for that branch.
The canary supplies live branch integration evidence separately.

The run's recorded execution lasted **3,992.8 seconds (66.5 minutes)**,
including a 190.6-second canary and 2,640.9-second real ARCsmith phase.
Dispatch-to-runtime start was **31,166.7 seconds (8.66 hours)**, reflecting
Kaggle queue/provisioning separately from execution. Exact source, receipt
hashes, independent score/merge/canary checks, and archive provenance are in
`handoff_gpu_validation_20260928/terminal_audit.json`. This accepts the
visible handoff repair and canary behavior; it does not establish a new
official hidden score.

### Scored-hole successor validation (September 28)

The v17 public panel had two rows with a retained first NVARC answer but no
second answer. The old admission rule excluded both before comparing KGMon
scores. The successor admits any retained first answer with finite,
top-1-consistent KGMon metadata to the lowest-quartile ranking. If its second
slot is empty, ARCsmith may fill that slot while preserving the first; if both
NVARC slots are kept, the existing verified replacement guard still applies
only to attempt 2. A fully blank row has no returned grid to score and remains
an unscored missing-only job after the selected scored cohort. The selected
phase still drains before missing-only jobs.

The new notebook was built from immutable v17 source with only the admission
helper, checksum manifest, and public acceptance cell changed. The acceptance
cell now requires a real scored-hole selection on the reused public panel;
the synthetic full-pair GPU canary is retained. The 22-file source verifier,
100 focused CPU regressions, and the 1 MiB quick-save payload gate passed.
The candidate SHA256 is
`35dc7c4e793596b3d5b8588a2b4e9b8d57de4b3a5d02dbc06c9dba9466f2d6ee`
and the normalized Kaggle save payload is 1,047,251 bytes.

One private/offline L4x4 **v18** validation was dispatched to kernel
135588004 at 2026-09-28 23:04:13 UTC. Exact `version_label="v18"` API
verification at 23:04:48 UTC matched the source, kernel ID and private/offline
NvidiaL4/nvidiaL4 settings; status was **RUNNING**, without output or log yet.
The launch had 44.3351 unreserved GPU-hours against the 15.25-hour reserve
gate. Its dispatch and immutable source are in
`work/arcsmith_kgmon_routing_20260927/scored_holes_validation_20260928/`.
The launch receipt alone did not measure visible accuracy, scored-hole
execution, merge behavior or runtime. This is a notebook validation, not a
competition submission; the terminal audit follows.

### Terminal v18 visible validation (September 29)

The exact `version_label="v18"` endpoint returned **COMPLETE** with the
immutable source and private/offline L4x4 settings. Seven paginated output
pages listed 667 files. The log and 154 selected receipts were downloaded;
the 81,493,734-byte archive on the 8T mount matches the runtime SHA256. The
machine-readable audit and its independent recomputation are in
`scored_holes_validation_20260928/terminal_audit.json` and
`audit_exact_v18.py`.

The new real-panel gate passed: three of five outputs had a retained first
NVARC answer and finite top-1 KGMon score, so the lowest-quartile selection
was `36a08778_1` at score `-11.263207793235779`. Its second slot was empty;
ARCsmith filled only that slot after writing a solver that passed all six
training pairs. A restricted host-side replay of the returned source matched
the saved final test grid. The selected worker completed and its phase was
exhausted before the three missing-answer tasks started. Both-blank outputs
were unscored. All four retained NVARC slots were preserved. The synthetic
GPU canary also passed: `f0000000` received a novel `[[3]]` in attempt 2,
`f0000001`'s duplicate left both answers intact, six controls were unchanged,
and `f0000008` was filled after the selected workers finished.

Independently comparing the five saved real grids against the reused public
ARC2 evaluation solutions gives NVARC **2/5 top-1 and 2/5 top-2**, final
**2/5 top-1 and 3/5 top-2**. ARCsmith added one top-2 solve
(`36a08778_1`) and lost none. NVARC had three finite training receipts,
completed all **8/8** planned inference views, and produced candidates for
**3/4** attempted queries; the `0934a4d8_0` search completed without a
candidate. Of the three later missing-answer jobs, `0934a4d8` reached the
shared deadline and the other two retained unverified solver stubs, so none
filled another slot. The run is evidence of the scored-hole handoff and
protected merge, not that ARCsmith now reliably fills every hole.
Compared with v17's separate public run, v18 retained the same 3/5 final
top-2 count but had 2/5 rather than 3/5 top-1; those runs also differed in
their NVARC answers, so this is descriptive rather than a routing effect.

Runtime execution lasted **4,007.9 seconds (66.8 minutes)**, including a
190.6-second canary and 2,642.7-second real ARCsmith phase. The interval
from dispatch to runtime start was **879.1 seconds (14.7 minutes)**. The
public panel is reused development data. At the time of the terminal audit,
no official hidden score or v18 competition entry existed. That Kaggle
submissions listing showed the latest score was the distinct
v16 submission 56625906 at 28.89; historical v13 submission 56593108 is
29.44. The listing is saved in
`scored_holes_validation_20260928/kaggle_submissions_20260929.csv`.

The v18 Qwen server used **vLLM 0.27.1 TP4**, not the direct Hugging Face
Transformers execution path described in the Qwen3.5 documentation. Its log
selected the **Triton/FLA GDN prefill kernel** and JIT-compiled Triton
`_causal_conv1d_fwd_kernel`, `_causal_conv1d_update_kernel`, and the fused
delta-rule update. These are direct runtime observations, so the absence of
separate `fla` and `causal-conv1d` packages does not establish a slow PyTorch
fallback for this vLLM server. The notebook log does report a separate
Unsloth/FlashAttention mismatch and SDPA fallback for the NVARC 4B model:
its installed Xformers build reports PyTorch 2.8.0+cu128 while the runtime
has PyTorch 2.10.0+cu128. That is a distinct attention path. The JIT
warnings identify cold-start latency spikes worth measuring, but no isolated
package A/B speed or output agreement test has been run. No kernel packages
were added to v18.

At the user's request, the exact saved v18 was submitted once to the
ARC-AGI-2 code competition at 2026-09-29 01:11:22 UTC. Kaggle returned
submission **56658216**, linked to `scriptVersionId=353717985`, with
status **PENDING** and no `publicScore` yet. The version-18 source and
private/offline L4x4 settings were rechecked before submission. See
`scored_holes_validation_20260928/submission_v18_receipt.json`. The visible
3/5 panel score above is separate from the hidden competition rerun; it
cannot be treated as the submission's score.

Kaggle completed submission 56658216 at 2026-09-29 13:36 UTC and posted
**27.36 publicScore**; `privateScore` is still blank. This is the official
public leaderboard result for the submitted v18 entry, distinct from the
visible five-output integration result. The read-only result snapshot is
`scored_holes_validation_20260928/submission_v18_score.json`.
