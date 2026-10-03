# NVARC + ARCsmith 6.25 submission audit

The ensemble has a confirmed NVARC runtime regression relative to the working
NVARC notebook. The leading hypothesis is that NVARC contributed few solves and
ARCsmith supplied much of the 6.25. The aggregate score cannot establish that
attribution. Kaggle's downloadable notebook outputs are the visible run, not
the scored hidden rerun; hidden per-model coverage and predictions are unavailable.

## Exact submissions and timing

| Submission | Notebook version | Official public score |
| --- | --- | ---: |
| 56535219 | NVARC + ARCsmith L4x4, v5 / script 352540821 | 6.25 |
| 56507093 | NVARC93K 5e5 primary 2e5 unattempted fill, v7 / script 352263924 | 28.89 |

The current Kaggle sources were retrieved through the API and their version
numbers checked. Ensemble v5 has exactly the same cell sources as the retained
v4 upload. This was not a subsequent user edit. Its source file SHA-256 is
`7d4ef926067f29c6d2c5c379486ce5be42c359706cd5940a49c5a94c6c664e03`.
The reference v7 source SHA-256 is
`087ad55f15695a053e0c3684c3ea507d9070658cf1db28acf1dd2c941b51167e`.

The submission monitor brackets completion between 11:25:04.797281 and
11:35:04.797281 UTC on September 25, after submission at 00:20:56.580 UTC.
That is **11h04m08s–11h14m08s**, midpoint **11h09m08s**, including any queue
time. It is not a precise measurement of GPU execution time. The monitor
terminated successfully after observing COMPLETE.

## Confirmed differences

| Area | Submitted ensemble v5 | Working NVARC v7 |
| --- | --- | --- |
| Pure-Python model/training stack | System Transformers 5.0.0, Unsloth 2025.9.7; compatibility monkeypatches | Utility Transformers 4.55.4, Unsloth 2025.9.7; system compiled packages |
| Visible training health | 32 steps, reported training loss 0.0; no first-batch finite-loss probe | Finite first-batch and final losses for every logged task/arm |
| Rescoring views per candidate | 16 | 8 |
| NVARC queue | Alphabetical task IDs | Smallest visible input footprint first |
| 1,320-second task budget | Checked between stages; training and DFS receive the global deadline | Propagated into training, DFS and rescoring |
| Candidate persistence | Rescore a new candidate before saving it | Save the decoded batch before optional rescoring |
| Secondary model | ARCsmith fills empty slots using residual time | LR 2e-5 fills missing query predictions after the LR 5e-5 primary |

The model checkpoint, primary learning rate (5e-5), 32 effective TTT examples
(4 passes x 8 geometry variants), and 16 inference views agree. This is not
an isolated experiment measuring the effect of adding ARCsmith to v7.

The library mismatch is the strongest concern. The September 19 repair log
already documents NaN TTT under system Transformers 5.0 with the old trainer,
and recovery under Transformers 4.55.4. This ensemble retained the incompatible
setup. A logged final loss of 0.0 alone does not prove NaN or no learning; the
ensemble omitted the diagnostic needed to distinguish them. Its public test
used one very easy NVARC training-split task, so a correct grid did not establish
that TTT was healthy.

The working v7 public log reports first-batch losses 0.0997108, 0.00684129,
0.000363056 and 0.0119575 for its four primary tasks; final losses are finite
and nonzero. The ensemble log explicitly reports Transformers 5.0.0 and final
training loss 0.0 for `67a3c6ac`.

## Reproduced defects and limits

- A CPU fault-injection test using v5's actual `process_group` shows a newly
  decoded batch can be lost when the first rescore raises. The repaired code
  retains both candidate grids despite the injected failure.
- The repaired execution test passes the 1,320-second task deadline through
  training, decoding and rescoring, instead of the longer global deadline.
- The v5 fallback attention helper allows future values to influence earlier
  outputs for a square call with the causal flag omitted. The reference helper
  preserves causal square attention. **This is a helper-level defect, not proof
  that the model's training path used that helper.** The inspected optional-kernel
  fallback can use SDPA directly for training/prefill.
- The previously repaired cached single-query causal mask is correct in v5;
  the CPU probe confirms this. It should not be blamed again for this result.

## Admission, preservation and time allocation

The hidden branch selects the full hidden challenge file and does not apply
the three-task public canary filter. No evidence of a public task limit leaking
into hidden selection was found.

V5 passes the saved slot report to ARCsmith. The report retains valid NVARC
predictions, including real decoded `[[0]]` grids and input copies. The visible
canary retains the NVARC answer and fills two holes. This establishes that path
on the canary, not hidden-run coverage.

ARCsmith's policy is still **holes only**. The proposed low-confidence routing
is not enabled. NVARC can consume nearly the whole shared 12-hour clock, and
ARCsmith requires at least 70 minutes remaining both before server startup and
after readiness. There is no guaranteed ARCsmith allocation. Conversely, if
NVARC training/decoding yields little and returns early, ARCsmith can consume
the remaining hours. Both are consistent with the control flow; the hidden
logs needed to decide which happened are not exposed.

The public canary completed 3/3 outputs in 1,487 seconds, but NVARC attempted
only one of those tasks. That result should never have been treated as enough
evidence for competitive NVARC performance.

## Local repair and next acceptance gate

Prepared `notebooks/arc2026-nvarc-arcsmith-runtime-repair-20260925.ipynb`
with `scripts/repair_arcsmith_nvarc_runtime_20260925.py`. It:

1. Replaces the repeated compatibility monkeypatches with the working hybrid
   import setup, and requires Transformers 4.55.4 in the NVARC worker.
2. Restores the working solver's finite-loss probe, deadline propagation,
   pre-rescore candidate persistence, valid decoded-grid checks and attention
   fallback. Adds training-health receipts and rejects nonfinite training or
   a batch with no supervised labels; disables NaN/Inf filtering in loss logs.
3. Restores eight rescoring views and visible-size-first NVARC scheduling.
4. Preserves the single 5e-5 primary, saved admission report, ARCsmith source
   bundle, multi-test-first ordering, merge, shared clock and residual-time policy.
   It does not add a lower-LR phase or confidence routing.

**10 CPU regression tests passed**, including the real decode/rescore failure
path, deadline propagation, hidden selection, single-phase scheduling,
training-health rejection and attention probes. The notebook verifier passed
source checksums, compilation and parsing of the actual ARCsmith launch
arguments. No Kaggle GPU job, upload or competition submission was started.
This is a local repair candidate, not a GPU-validated or scored repair.

Before another competition submission, run a bounded public evaluation canary
using the same tasks and primary settings as the working v7 notebook. Require
the compatible runtime, finite supervised loss, sensible decode coverage and
preserved primary answers. Include a multi-query task such as `36a08778` and
exercise an ARCsmith fill. Do not rely only on the three easy training tasks.
Check Kaggle quota first and preserve the user's 10 GPU-hour reserve.

Keep the 28.89 notebook as the submission fallback until that gate passes.
Only after restoring the primary should we test a deliberate ARCsmith budget
or confidence-based second-slot replacement. The present score does not fairly
evaluate those policies or the value of ARCsmith complementarity.

## Evidence and reproduction

Evidence root: `work/arcsmith_score625_audit_20260925/`. It contains the versioned
API metadata/source, submission status, both visible output sets, module diffs,
`repair_cpu_tests.xml` and `repair_source_verification.json`.

```bash
.venv/bin/python scripts/repair_arcsmith_nvarc_runtime_20260925.py \
  --ensemble work/arcsmith_score625_audit_20260925/nvarc-arcsmith-l4x4/source.ipynb \
  --reference work/arcsmith_score625_audit_20260925/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921/source.ipynb \
  --output notebooks/arc2026-nvarc-arcsmith-runtime-repair-20260925.ipynb
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q \
  tests/test_arcsmith_nvarc_runtime_repair_20260925.py
```

## Public evaluation prepared and uploaded

At the user's request, prepared
`notebooks/arc2026-nvarc-arcsmith-public-eval-repair-20260925.ipynb` and uploaded
**NVARC + ARCsmith L4x4 v6** with QUICK_SAVE. The remote notebook's 44 cell
sources match the local file; private/offline state and both L4x4 selectors
were verified. No GPU session or competition submission was requested.

The panel is `0934a4d8`, `36a08778`, `981571dc`, `aa4ec2a5`: four public-eval
tasks and five test outputs. NVARC attempts the first three tasks, including
both queries of `36a08778`, for up to 20 minutes including setup. `aa4ec2a5`
is deliberately deferred to ARCsmith on the public side to exercise admission.
The full public clock is 40 minutes, with a 45-minute provider limit when
launched through the wrapper. Hidden input selection and budgets are unchanged.

The post-run report records primary and ensemble top-1/top-2 counts, ARCsmith
added solves, any lost primary solves, decoded primary-query coverage, and
per-task finite-training receipts. It reads labels only after the models stop.
**30 CPU tests passed**, covering the repair and the new panel/scorer, including
hidden-mode rejection of all public paths and reporting of component scores.

The live Kaggle quota showed **6.227405 GPU-hours remaining** (53.772595 used
of 60), with reset at **2026-09-26 00:00 UTC / September 25, 7 PM Chicago**.
This is already below the user's 10-hour reserve. GPU execution is blocked
pending the reset or an explicit one-test override; no quota was spent.
Evidence: `pre_eval_quota.json`, `public_eval_cpu_tests.xml`, and
`uploaded_public_eval/verification.json` under the audit evidence root.

Ready launch command after quota permits (the wrapper rechecks quota):

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/push_readable_opencode_validation_20260923.py \
  ensemble --source notebooks/arc2026-nvarc-arcsmith-public-eval-repair-20260925.ipynb
```

The standard launcher requires at least 13.25 unreserved GPU-hours before
starting: the 10-hour reserve, three GPU-hours for the hard cap and a 0.25-hour
margin. Any override must be explicit and limited to this run; it must not
silently weaken the default reserve for future jobs.

## Continued September 25: validation scheduled after reset

A fresh API check at about 18:46 Chicago still shows version 6 and the same
6.227405 GPU-hours available. There is no newer official submission: version
5 remains 6.25. The version-6 output download contains only the notebook-render
log, no model execution or acceptance artifacts. Its generic COMPLETE status
must not be treated as completed GPU validation.

The rendering log exposed a notebook schema inconsistency: cell IDs were present
under nbformat 4.4. The builder now strips those IDs while retaining the 4.4
format supported by the pinned renderer. Schema validation and the existing
source/launch verifier pass. All 44 cell sources remain identical to uploaded
v6; no solver or experiment setting changed. The corrected local public-eval
notebook SHA-256 is
`18295f708b4a2de137cb9bd9d53c8f7c62634545e8befdada3459e5d96280234`.
Evidence is in `live_check_20260925T2346Z/`,
`notebook_format_repair.json` and `post_format_source_verification.json`.

Created the thread heartbeat
`validate-repaired-nvarc-arcsmith-after-quota-reset`, active every ten minutes
through 21:00 Chicago. It may launch one validation after 19:01 only when the
unchanged 13.25-hour quota gate passes. It checks for an existing user-started
run before dispatch, enforces the 45-minute provider cap, retrieves component
scores and engineering checks at completion, and then pauses. Any runtime
failure will be diagnosed without automatically spending on a second run.
No competition submission is authorized or created by this follow-up.

### GPU validation launched: version 7

The quota reset was verified at 19:01 Chicago: 60 GPU-hours available. The
unchanged bounded wrapper dispatched **version 7** at 19:01:42 and returned
success at 19:01:50 (2026-09-26 00:01 UTC). It verified the exact source bundle,
private/offline mode, pinned runtime image and both L4 selectors. The test has
a 40-minute public clock and 45-minute provider cap; no competition entry was
submitted. Results are pending. Source, quota, pre/post-dispatch metadata and
the once-only dispatch marker are saved in `delayed_validation_20260925/`.

### User correction: reserve expires before quota reset

The user clarified that the 10 GPU-hour reserve does **not** apply during the
last 10 hours of wall-clock time before Kaggle's quota reset. Delaying this test
left 6.227405 expiring GPU-hours unused; retaining that quota was a mistake.
This instruction supersedes the fixed-reserve wording above.

`push_readable_opencode_validation_20260923.py` now computes the reserve from
the fresh API reset timestamp: keep 10 GPU-hours when more than 10 hours remain,
and waive that reserve when the reset is 0–10 hours away. Missing, malformed,
timezone-free or stale reset timestamps retain the reserve. The complete cost
of this test and any concurrent validation, plus the existing 0.25-hour margin,
is still required. For a single 45-minute L4x4 test the threshold is therefore
3.25 GPU-hours near reset and 13.25 otherwise. Receipts record both the normal
and effective reserve and the time to reset; the downstream quota check receives
the same threshold. The running version-7 experiment and its cap are unchanged.

## Version 7 result: NVARC recovered; ARCsmith startup failed

The completed public validation has **3/5 top-1 and 3/5 top-2 (60%)**. NVARC
attempted four outputs across three tasks and solved three, **3/4 (75%) of its
assigned outputs**. Both outputs of `36a08778` and the output of `981571dc`
were correct. `0934a4d8` was incorrect. `aa4ec2a5` was deliberately left for
ARCsmith and stayed unattempted. These are reused public-eval results, not a
new competition score or an independent accuracy estimate.

All three NVARC tasks ran 32 optimizer steps with finite supervised initial and
final losses under Transformers 4.55.4. All four expected primary queries had
decoded predictions. The primary took 1,111.41 seconds (18.52 minutes); final
artifact generation took 1,345.74 seconds (22.43 minutes) from the first execution
cell. Dispatch-to-final-artifact was 39.14 minutes, including 16.71 minutes before
the first execution cell. That difference must not be attributed to model speed.

ARCsmith added **zero** solves or answers because vLLM exited during import,
before loading the model. The inherited `PYTHONPATH` included NVARC's utility
directory. vLLM's Transformers import reached `scipy.optimize`, which resolved
to `/kaggle/usr/lib/notebooks/sorokin/pip_install_unsloth_flash_patch/scipy`.
Its `_ccallback_c` compiled extension could not be imported. This is a confirmed
cross-phase package-path defect, not evidence of a CUDA, model-size, or solver
quality failure. The prior NVARC repair had introduced this environment handoff.

The final parsed submission equals the NVARC submission exactly; all seven
retained slots are unchanged. No primary solves were lost. Independent local
rescoring of the downloaded predictions matches 3/5. The notebook correctly
ended in ERROR because three acceptance checks failed: runner success, a
training-verified ARCsmith solver, and filling a hole. The remaining checks
passed. The ensemble is **not ready for submission** based on this test.

Evidence is preserved in `delayed_validation_20260925/terminal_output/`, including
`INLINE_ACCEPTANCE.json`, training receipts, both submissions, `FINAL_RECEIPT.json`
and the full kernel log. `delayed_validation_20260925/independent_score.json`
records the separate host-side rescore and the solutions-file hash.

### CPU-validated successor, no second GPU run

Prepared `notebooks/arc2026-nvarc-arcsmith-isolated-server-20260926.ipynb`
(SHA-256 `9919178465101fc969dc089f884797cf210817ae03b7dc22664f498eef64497d`).
The builder's new `--isolate-vllm` option sets the server's `PYTHONPATH` to its
wheelhouse only, keeps interpreter system packages available, disables user-site
and working-directory path injection, and leaves NVARC's parent environment alone.
A child-process preflight imports SciPy's assignment solver, Transformers and
vLLM, rejects the NVARC utility path, and saves module paths and import errors in
`SERVER_IMPORT_PREFLIGHT.json` before starting the server.

The frozen version-7 source and outputs were preserved. The existing source,
checksum and launch verifier passes for the successor. CPU regression tests use
the actual notebook `start_server` function and real child processes to reproduce
the inherited-path failure, demonstrate corrected SciPy import, and verify a
broken server wheelhouse is rejected before server launch. No second GPU run,
upload, or competition submission was made.

## Version 8: faster public validation launched

The user explicitly requested another GPU run with reduced NVARC augmentations
on the public side. Built `arc2026-nvarc-arcsmith-fast-public-20260926.ipynb`
with `--public-eval --isolate-vllm --fast-public`, SHA-256
`0488c9ea021426a32e865f8f1f91fa043b30f0b32765e03c7451db7acde67f45`.
Public validation uses one training pass x eight geometry variants (8 examples,
formerly 32), two inference views (formerly 16), and two rescoring views
(formerly 8). Hidden competition settings remain 32/16/8. The four-task public
panel, deliberate ARCsmith deferral, runtime budgets and scoring checks remain.
This reduced-augmentation run tests integration, not comparative accuracy.

Executed settings and the real notebook settings gate under public, hidden with
stale public environment, and ordinary modes; all matched the intended recipe.
Seven additional focused CPU tests passed. Notebook schema, source hashes and
the launch parser also passed. The corrected isolated vLLM environment is included.

Version 8 was dispatched at **2026-09-26 01:22:11 UTC / September 25 20:22 Chicago**;
the wrapper returned success at 01:22:19. Live quota before launch was 59.239312
GPU-hours. Exact remote source, private/offline runtime, and both L4 selectors
were verified. The same 40-minute public execution clock and 45-minute provider
cap apply. No competition entry was submitted. Evidence and once-only dispatch
receipt: `fast_public_validation_20260926/` under the audit root.

## Version 8 result: server repaired, no ARCsmith code delivered

Kaggle queued version 8 for about 4 hours 33 minutes after dispatch. Notebook
execution began at 05:55:36 UTC and produced its final receipt after 2,201.48
seconds (36.69 minutes), inside the 40-minute public clock. Queue delay is not
model runtime. The kernel status is ERROR solely because the public acceptance
gate correctly rejected the missing ARCsmith solve; the runner itself exited
successfully and published a structurally valid five-output submission.

The SciPy/vLLM defect from version 7 **is fixed**. The child import preflight
returned zero with SciPy from `/usr/local/lib/python3.12/dist-packages` and
Transformers and vLLM from the isolated wheelhouse; `SERVER_READY.json` confirms
the four-L4 tensor-parallel server served its model. NVARC used Transformers
4.55.4, trained three tasks for 8 steps each with finite losses, and finished
in 355.19 seconds (5.92 minutes). Reduced public augmentations yielded only
two of four expected NVARC query predictions; the other two are explicit holes.

Independent host-side scoring of the saved grids is **2/5 top-1 and 2/5
top-2**, all from NVARC (`36a08778` query 0 and `981571dc` query 0). ARCsmith
added zero solves and filled zero holes, while leaving all three NVARC slots
unchanged. This is a reused, deliberately reduced-augmentation integration
panel, not an independent score estimate or an official competition score.

The ARCsmith runner received 1,024.65 seconds after model startup and returned
four task records. None wrote a usable `solver.py`; three full records ended
with the original `NotImplementedError` stub, and the fourth was a deadline
placeholder. In particular, the `981571dc` trace identified a plausible
transpose-symmetry fill rule but never committed it. The unbounded primary
stage let analysis consume most of the per-task opportunity; the step-count
no-write guard did not fire in time, and the late 180-second rescue made no
verified code. This is a code-delivery/budget failure rather than a package
startup failure. `records_rejected_protocol=1` is the deadline-placeholder
record, not a rejected valid solver.

The failed acceptance checks were `model_produced_verified_solver`,
`opencode_filled_a_hole`, and `nvarc_primary_queries_decoded`. Runner success,
publication, public clock, primary preservation, and NVARC training health
passed. Evidence: `fast_public_validation_20260926/terminal_output/`, the
downloaded `INLINE_ACCEPTANCE.json`, preflight and server-ready receipts,
training health, submissions, full ARCsmith records, and
`fast_public_validation_20260926/independent_score.json`.

No further GPU validation or competition submission was dispatched. The next
CPU-only repair should bound the ARCsmith analysis phase and reserve a same-
session code-writing/verification phase. Keep this public canary policy separate
from hidden competition settings; the reduced NVARC augmentation is not ready
to replace the full 32/16/8 recipe.

Prepared that CPU-only successor as
`notebooks/arc2026-nvarc-arcsmith-fast-public-delivery-candidate-20260926.ipynb`
(final SHA-256 `ea53bb8576743b587692eeb1970cdeca31d582702d1b01a95acb887d2d1e9bfc`).
Its public ARCsmith command bounds a task at 480 seconds, reserves 150 seconds
of that budget for a same-session code-writing and training-only verification
handoff, and disables the late no-write rescue. A local executable-command
test confirmed the hidden command is byte-for-byte identical to version 8,
while public mode receives the bounded delivery settings. Notebook schema and
all 44 executable/embedded code cells compiled. The repo notebook verifier
passed after the public-only branch was made safe for its isolated function
check. The user then requested upload: Kaggle version 9 was saved with
`QUICK_SAVE`, without GPU execution. The pulled remote notebook matches all
44 local source cells, is private/offline, and retains NvidiaL4/nvidiaL4.
Evidence is in `fast_public_validation_20260926/uploaded_delivery_v9/`.
Version 9 remains GPU-untested; `KernelWorkerStatus.COMPLETE` for QUICK_SAVE
does not indicate model execution or an official competition score.


## Version 10 terminal audit: reserved delivery ran, but produced no solver

The user-authorized GPU run of the v9 source was dispatched as version 10 at
2026-09-26 16:39:33 UTC. Exact kernel ID 135588004 and version 10 were checked
at terminal on September 26 at 19:10 UTC. Kaggle reported ERROR because the
public acceptance gate raised, not because the server or runner crashed.
No competition entry was submitted and no follow-up GPU run was launched.

The source SHA-256 was
`ea53bb8576743b587692eeb1970cdeca31d582702d1b01a95acb887d2d1e9bfc`.
Actual pipeline execution was 18:29:42.834–19:06:04.176 UTC, **2,181.34 seconds
(36.36 minutes)**. Dispatch to pipeline start was **110.16 minutes**, combining
queue and provisioning; the earlier API RUNNING status did not identify the
start of notebook computation. NVARC took 654.11 seconds (10.90 minutes), vLLM
startup 716.30 seconds (11.94 minutes), and the ARCsmith runner 471.62 seconds
(7.86 minutes). Other setup, readiness probes, and finalization account for
the rest. The public pipeline remained within its 40-minute cap.

Independent host-side scoring against the public evaluation solutions:

| Component | Top-1 | Top-2 |
| --- | --- | --- |
| NVARC | 2/5 | 2/5 |
| Final ensemble | 2/5 | 2/5 |

ARCsmith added zero solves, lost zero solves, and filled zero slots. Both
correct outputs were `36a08778_0` and `981571dc_0`. All three retained NVARC
slots were unchanged; the final parsed submission equals the NVARC submission
and has valid grids for all five expected outputs. This is a reused public
integration panel with reduced 8/2/2 augmentations, not an official score or
an accuracy estimate for the hidden 32/16/8 recipe.

Server import preflight returned zero and SERVER_READY confirms a four-L4
TP4 model with a working tool-call probe. Logs confirm NVARC Transformers
4.55.4. All three NVARC training-health rows pass, with eight steps each,
nonzero supervised tokens, and finite losses. Only two of four expected
primary queries decoded; `0934a4d8_0` and `36a08778_1` stayed empty, while
`aa4ec2a5_0` was intentionally deferred.

The reserved delivery phase **did run on all four task records**, with matching
session IDs. Three tasks spent about 335.5 seconds in the initial stage and
134.9–135.2 seconds in delivery, including shutdown overhead. `981571dc` used
145.82 seconds initial, 92.12 seconds delivery and 155.21 seconds repair.
Every final solver was the original NotImplementedError stub; there were no
source writes or training-verified solvers. Thus the scheduling mechanism ran,
but the proposed delivery treatment did not achieve its intended behavior.

Trace findings for the next repair investigation:

- Three tasks received `ls: cannot access /workspace` despite later workspace
  reads working. This indicates a tool/path inconsistency worth reproducing;
  these traces do not establish its exact cause.
- `0934a4d8` hit a JSONDecodeError from an empty REPL socket response during
  delivery and fell back to plain Python. Helper-call count was zero.
- `981571dc` spent tools on analysis snippets with syntax and indexing errors,
  then continued investigating symmetry without committing a solver.
- Other delivery traces continued inspection/repeated earlier reasoning.
  Session IDs were reused, but that alone is not proof that the delivery
  instruction was honored or all conversation state was resumed correctly.

Failed acceptance: `model_produced_verified_solver`, `opencode_filled_a_hole`,
and `nvarc_primary_queries_decoded`. Passed: runner success, all tasks
published, public clock, primary preservation, and NVARC training health.
Do not promote this candidate as fixed. Before another GPU test, reproduce
workspace/REPL tool behavior and inspect session continuation and delivery
prompt handling; then require an actual artifact-writing smoke check.

Downloaded evidence is in
`work/arcsmith_score625_audit_20260925/delivery_v10_output/`, including kernel
log, acceptance/plan, server receipts, training health, submissions, slot
report and all four ARCsmith records. `independent_audit.json` stores the
host-side scores, primary integrity checks and timings. Monitor paused after
this terminal audit; another GPU validation requires fresh authorization.

## Continued repair after v10: execution, not forced code delivery

The user's subsequent instruction explicitly authorizes continued repair and
validation. The earlier terminal-audit stop is superseded; a failed validation
is evidence to diagnose, not a reason to stop working.

The v10 controller inherited a six-unchanged-step cap in the reserved delivery
stage. For `981571dc`, both the original stage and delivery ended on this cap.
Other tasks had only about 315 seconds of reasoning before an approximately
135-second delivery phase. The replacement public test removes the short task
cutoff, forced first-write prompt, six-step source watchdog, and separate
delivery handoff. It allows one continuous session bounded by the remaining
shared execution clock. The full public pipeline is 70 minutes, with generation
stopped by minute 66 for publication/archive reserves. The provider cap is
75 minutes: at most 5 GPU-hours on four L4s. This is a diagnostic duration,
not a proposed per-task competition allowance. A fresh quota check found over
56 unreserved GPU-hours, and the launch gate requires 15.25 including the
10-hour reserve and margin.

A CPU reproduction using the exact PRoot 5.1.0 binary showed that absolute
`ls /workspace` and `stat` reported ENOENT while `cat solver.py` succeeded.
The existing audited statx compatibility shim fixes all four checks when
loaded inside the guest. The notebook now contains the C source, verifies its
hash, compiles it locally, and records the library identity; host PRoot is not
preloaded. This addresses a reproduced filesystem failure, not a prompt issue.
Evidence: `execution_repair_statx_cpu_receipt_20260926.json` in this audit's
work directory.

NVARC settings remain public 8/2/2, hidden 32/16/8. The reduced public panel is
an integration check, not an accuracy estimate. Healthy supervised training,
actual decoding, verified ARCsmith solver execution, primary retention and
hole filling remain separately assessed. The forthcoming run has not yet
established those acceptance results.

### Version 11 launched and remote source verified

Dispatched at 2026-09-26 20:09:54 UTC; wrapper succeeded at 20:10:02 UTC.
Kaggle returned version **11** for exact kernel ID **135588004**. At 20:10:32
UTC it was **QUEUED**, with every remote cell source matching the immutable
local upload, private/offline runtime and both NvidiaL4/nvidiaL4 selectors.
Source SHA256:
`cfc09b9f5c17d39bf1ca28611e2b3b0e8171f98178e31df40282fcf0dc6104f9`.
Launch quota: 56.303583 unreserved GPU-hours; required 15.25 including the
10-hour reserve, full 5-hour maximum cost, and 0.25-hour margin.

The repaired REPL source is
`5dd1b650ab522638896997c81f84bc3755435d38c54faf541e887351764da781`.
It validates live socket responses, handles disconnects, journals requests to
avoid duplicate side effects, explicitly reports namespace loss after restart,
and uses locked, inode-checked task-final cleanup. The recovery journal is
separate from the legacy one-row-per-cell audit log. An independent actual
PRoot test, correctly bound to its fixture and working directory, set `marker`
to 17 in one client and read 22 in the next client within one continuous stage.
This does **not** establish namespace survival across PRoot tracer teardown.
An earlier failed exploratory PRoot probe had the wrong working directory and
was discarded as invalid evidence.

Actual frozen OpenCode CPU probe: bash-read/native-write passed all relevant
checks. Native read did not observe the existing file, even with relative paths;
it remains disabled. The notebook retains the working shell-read/native-write
contract and verifies it again inside Kaggle before model work.

Final focused REPL/notebook tests: 23 passed. The quota/duration tests and
readable-source verifier also passed. The latter checked all 20 bundled source
hashes, actual frozen runner argument parsing, and NVARC writefile hash gates.
The task evaluator's substantive body is preserved; cleanup wraps complete
task calls in the fallback scheduler, never individual reasoning stages.

Receipts, immutable source and dispatch log are under
`work/arcsmith_score625_audit_20260925/execution_repair_20260926/`.
The monitor is active for v11 and now continues diagnosis/CPU repairs on
failure rather than treating a failed acceptance as completion. No competition
entry was submitted. End-to-end correctness is still pending the GPU result.

### Version 11 terminal audit: rejected its own extended public clock

Kaggle reported version 11 **ERROR** at 2026-09-26 21:01:24 UTC. Neither
model executed. The first execution cell correctly wrote a 4200-second public
clock, but the primary preflight still required the old literal 2400 seconds.
It raised `shared deadline receipt was not started by the first execution cell`
before primary training or ARCsmith startup. This is a notebook regression,
not evidence about model quality or code-delivery speed.

The error occurred at notebook log time 23.15 seconds, 12.72 seconds after
the public clock started. Dispatch-to-public-clock delay was 2581.31 seconds
(43.02 minutes), attributable to queue/provisioning rather than model execution.
No final submission, component predictions, health rows or solver records were
produced, so component scores and added/lost solves are **not available**, not
zero. The clock, full log and independent audit are saved under
`work/arcsmith_score625_audit_20260925/execution_v11_output/`.

The next candidate derives its public expected duration from the same
`INLINE_VALIDATION_INFO` plan used by the first-cell initializer. Hidden reruns
continue to require 43200 seconds. The primary receipt now records the actual
complete `INLINE_SOURCE_SHA256` manifest instead of the historical six-file
dictionary inherited from an older notebook.

Source-provenance correction: inspection of the immutable v11 upload shows
that the REPL cleanup implementation was bundled, but the fallback scheduler
did **not** call the task-final cleanup wrapper. The earlier paragraph describing
that wrapper as shipped in v11 was inaccurate. The rebuilt candidate includes
the wrapper around complete task evaluations, including the progressive-view
path, with executable cleanup checks. It does not clean up between reasoning
stages. This is tracked as an additional runtime change, not merely a clock fix.

### Version 12: clock regression checked, dispatched and verified

The immutable v11 notebook reproduces the exact clock error in the CPU test.
The immutable v12 candidate passes the actual first-cell and full primary
settings/clock gate with 4200 public and 43200 hidden seconds; off-by-one
clocks are rejected with the expected error. The saved fallback provenance
equals the complete inline manifest. The four focused test files passed
**35 tests in 51.04 seconds**. The source verifier validated all 20 inline
files and actual runner arguments; nbformat validation also passed.
An independent clock review confirmed the 4200-second pipeline, 4080-second
phase deadline, 3960-second generation stop and 4500-second provider cap agree.
Known cosmetic issue: `STATE["competition"]["mode"]` still says `hidden_test`
for this public validation; the public PLAN is the scope evidence.

One corrected run was dispatched at **2026-09-26 21:12:53 UTC**; the wrapper
succeeded at 21:13:01 UTC. At **21:13:22 UTC**, exact kernel ID 135588004,
version **12**, was **QUEUED**. Every remote cell matched the immutable local
source, private/offline runtime and both NvidiaL4/nvidiaL4 selectors.
Source SHA256:
`a09c88f431b4311041004c83dcea9d56d06371dd96195664ec53af8272d00c92`.

Fresh launch quota was **56.195837 unreserved GPU-hours**, with no other active
validation. The unchanged launch gate required **15.25 GPU-hours**, covering
the maximum five-hour GPU cost, 0.25-hour margin and ten-hour reserve. No
competition entry was submitted. Receipts and immutable source are in
`work/arcsmith_score625_audit_20260925/execution_clock_repair_20260926/`.
The heartbeat now follows v12 and continues repairs if acceptance fails.
End-to-end acceptance remains pending; a queued run is not a demonstrated fix.

### Version 12 measured result: ARCsmith delivered; final candidate-coverage assertion failed

At 2026-09-26 22:25:25 UTC Kaggle reported **ERROR**. Unlike v11, both model
phases completed, the fallback runner returned zero, and a valid final submission
was saved. The notebook error was the final public acceptance assertion:
`nvarc_primary_queries_decoded` was false. All seven other acceptance checks
passed, including finite supervised training, real training-verified solvers,
hole filling and preserved NVARC slots.

Independent host-side comparison of the saved grids against the public
evaluation solutions confirms:

| Component | Top 1 | Top 2 |
| --- | --- | --- |
| NVARC | 2/5 (40%) | 2/5 (40%) |
| NVARC + ARCsmith | 3/5 (60%) | 3/5 (60%) |

ARCsmith added `aa4ec2a5_0:attempt_1`, losing **zero** primary solves. All four
retained NVARC slots were unchanged. ARCsmith produced real, training-verified
solvers for `aa4ec2a5` (1248.65 seconds) and `981571dc` (1795.52 seconds).
The latter already had the same valid NVARC answer, so it did not add a distinct
solve. The other two ARCsmith tasks exhausted their available clock without
replacing the initial solver stub. These are five outputs from four reused
public integration tasks, not an official competition score or an accuracy
estimate for unseen tasks.

Total execution from the shared public clock was **3992.18 seconds (66.54
minutes)**; primary completed in **586.67 seconds (9.78 minutes)**. The fallback
runner spent about **2460 seconds (41.00 minutes)** on its concurrent jobs.
Transformers 4.55.4 and finite supervised training were verified in the logs;
vLLM import/readiness and the repaired PRoot probes succeeded.

The missing saved primary candidate was `0934a4d8_0`. It was **not skipped**:
the log records its two-prompt inference batch, then successful group completion
in 46.3 seconds. The acceptance code used retained slots as a proxy for executed
inference, so its `nvarc_attempted: false` label was incorrect. This decoder
returns no candidates when no complete candidate survives its search/format
filters; an empty return is distinct from missing, timed-out or failed inference.
The current logs do not identify which filter removed these two views. Candidate
coverage remains **3/4 planned primary outputs**; execution coverage and candidate
coverage must be reported separately. The original failed acceptance receipt is
preserved unchanged.

Artifacts and independent scoring receipt:
`work/arcsmith_score625_audit_20260925/execution_v12_output/`.

Dispatch-to-public-clock delay was 147.44 seconds (2.46 minutes), separately
from the 66.54-minute execution. Host-side replay of the saved solver source
passed all four training pairs for `981571dc` and all three for `aa4ec2a5`;
both also reproduced their saved correct public output. This replay supplies
no feedback to either model. Receipt: `independent_solver_replay.json`.

### Follow-up repairs prepared from the v12 evidence

The public integration validator now separates two questions: did every planned
inference view execute, and did that search produce a candidate? It requires
atomic per-batch receipts covering every planned query/view, with completion,
error and beam/grid counts. Missing, errored, partial, duplicate or stale records
still fail validation. A successfully completed search with zero candidates is
reported as empty candidate coverage and remains eligible for ARCsmith. This
changes the acceptance criterion deliberately; it does not retroactively turn
v12's original failed receipt into a pass or claim four saved primary answers.
Training, decode thresholds, sampling, augmentations and merge settings are
unchanged. Accuracy remains a separately measured outcome.

The trace audit also exposed an actual lifecycle bug: `36a08778` made no REPL
call for **1557.36 seconds** while reasoning/compacting. Its server used a
1200-second idle timeout despite a valid finite task deadline, so the next cell
restarted with `namespace_restored=false`. The code recovered by rebuilding
variables from training data, but should not have lost that namespace. The
narrow frozen-source repair waits until the finite deadline; unlimited tasks
retain the idle fallback, and task-final cleanup still releases the server.
It does not replay side-effecting cells or force early code delivery.


### Frozen v13 candidate CPU acceptance

The exact candidate was regenerated from immutable v12 with only the
inference-receipt/acceptance changes, finite-task REPL idle repair, corrected
public receipt mode label and explanatory notebook text. Frozen SHA256:
`f45e8623fa97befe78790b3cb4f9e5d555372972079b99013a75f00364e2d94e`.

**50 focused CPU tests passed**, including execution of the actual embedded
public/hidden clock and settings gates, embedded public acceptance, the exact
frozen NVARC inference batch block, and a real REPL socket-server regression.
The old REPL is reproduced exiting before its finite deadline at a scaled idle
limit; the repair retains marker 17 across that gap, returns 22 on the next cell,
and exits at the finite deadline. Unlimited-task idle expiry still works.
Notebook schema, complete inline-source manifest, final-write hashes and the
actual fallback CLI/parser also passed. Source/test checksums were unchanged
through the combined test and freeze operation.

Receipt timing is captured immediately when inference returns, before optional
rescoring. A reached group deadline is partial/timed_out; the 540-second decoder
cap has only a conservative `dfs_hard_cap_possible` diagnostic because the frozen
decoder exposes no exact termination-reason flag and inference timing includes
prefill. Public acceptance rejects either condition rather than treating a
possibly truncated search as demonstrated full completion. Empty search results
that complete before either bound remain explicit zero-candidate outcomes.

All four core NVARC train/decode/rescoring function bodies, settings.py and the
fallback runner command remain unchanged. The new finite REPL behavior applies
to both modes; hidden model settings remain 32/16/8 and public settings 8/2/2.
No new PRoot namespace-survival claim is made by these host socket tests.
CPU receipts and immutable source are in
`work/arcsmith_score625_audit_20260925/inference_repl_repair_20260926/`.
GPU acceptance of this candidate is still pending.


The candidate was dispatched once at **2026-09-26 22:55:59 UTC**. The wrapper
succeeded at 22:56:08; at **22:56:26 UTC**, exact kernel 135588004, **version13**,
was **RUNNING**, with every remote cell matching the immutable candidate and
private/offline NvidiaL4/nvidiaL4 selectors confirmed. Fresh quota was
**53.960368 GPU-hours** with no other validation active; the unchanged launch
gate required **15.25 hours** for the five-hour maximum cost, margin and reserve.
No competition entry was submitted. The existing ten-minute monitor now follows
v13 and continues concrete repairs if acceptance fails.

Concurrent source work was reconciled with the `Optimize OpenCode Kaggle L4x4`
task before final monitoring: its latest generated notebook had the same SHA256,
its independent 50-test suite and source verifier passed, and it confirmed no
Kaggle upload/launch and no pending edits to these shared files. This task owns
the single v13 launch. Relevant independent receipts are
`inference_receipts_local_verification_20260926.json` and
`repl_finite_idle_cpu_receipt_20260926.json` in the audit work directory.


### Version 13 completed: public integration acceptance passed

At **2026-09-27 00:09:32 UTC**, exact kernel 135588004/version13 reported
**COMPLETE**. Remote cell sources remained identical to frozen SHA256
`f45e8623fa97befe78790b3cb4f9e5d555372972079b99013a75f00364e2d94e`, with
private/offline NvidiaL4/nvidiaL4 settings. All eight notebook acceptance checks
passed. This is the successful terminal public integration gate, not an official
hidden competition score or evidence of improved accuracy on unseen tasks.

Independent host-side scoring of the saved grids:

| Component | Top 1 | Top 2 |
| --- | --- | --- |
| NVARC | 2/5 (40%) | 2/5 (40%) |
| NVARC + ARCsmith | 3/5 (60%) | 3/5 (60%) |

ARCsmith added `aa4ec2a5/0`; **zero primary solves were lost**. Both retained
NVARC slots (`36a08778/0/attempt_1`, `981571dc/0/attempt_1`) were byte-for-byte
unchanged. Every expected task and test row was present. `[[0]]` remains a
schema-valid placeholder for unsolved slots; it is not a real candidate here.

**Inference execution and candidate coverage now have separate evidence.** Four
atomic batch receipts cover all **8/8 planned views across 4/4 primary queries**.
All completed before their deadlines, with no partial/error/possible-cap flags.
Saved primary candidate coverage was **2/4 outputs**. `0934a4d8_0` and
`36a08778_1` returned zero complete sequences in both views; their inference
calls took approximately 5.82 and 84.75 seconds respectively. One view of
`36a08778_0` produced a beam rejected by the grid formatter and its other view
produced a valid grid. Both `981571dc_0` views produced valid grids. These
zero-candidate outcomes are reported honestly rather than treated as skipped
execution. The tiny reduced-augmentation panel does not establish the best
accuracy setting.

All three NVARC training-health records had finite losses, positive supervised
tokens and eight optimizer steps. Logs confirmed **Transformers 4.55.4**.
Server import/readiness, four physical L4s, PRoot/statx/Python/bridge, bash reads
and native writes passed. Native read remains deliberately disabled; this run
does not claim that unsupported tool works. The downloaded archive SHA256 is
`e050083956d6fd784a64d7ed6d7831c112c733651d6653295064b04485b5e0c3`, matching
the final receipt; all 20 archived inline source files match the frozen upload,
including the finite-deadline REPL repair.

Three generated solvers passed independent training replay: `0934a4d8` 4/4,
`981571dc` 4/4, and `aa4ec2a5` 3/3. The latter two execute correctly on their
public inputs and reproduce the saved predictions. `0934a4d8` instead raises
`IndexError` on its public input: the generated corner-region algorithm indexes
beyond a 30-column grid when a pattern touches a boundary. The same failure
reproduces in the saved code, so no produced prediction was lost by the harness.
It remains an unsolved model-generated program, despite fitting training pairs.
The two `36a08778` rows never received a finished solver. Query solutions were
used only for host-side audit and were never passed to a model or transform.

Measured timing:

- Dispatch to shared public-clock start: **25.97 seconds**, reported separately.
- Public execution through final archive: **3990.75 seconds / 66.51 minutes**.
- NVARC primary phase: **482.13 seconds / 8.04 minutes**.
- vLLM start to readiness: **541.03 seconds / 9.02 minutes**.
- ARCsmith fallback phase: **2668.85 seconds / 44.48 minutes**.

The vLLM server was stopped and output archived with 209 seconds remaining in
the public clock. No additional GPU run or competition submission was made.
Receipts, grids and independent audits are under
`work/arcsmith_score625_audit_20260925/execution_v13_output/`, especially
`INLINE_ACCEPTANCE.json`, `runtime_audit.json`, `independent_scoring.json` and
`independent_solver_replay.json`.


**Final trace audit:** all 48 REPL requests completed exactly once. No socket,
transport, restart, ambiguous-execution or namespace-reset failure was observed.
Each trace reused its namespace, but the longest gap was only 673.4 seconds;
this live run did not cross the repaired 1200-second idle boundary. That boundary
remains covered by the focused CPU reproduction, not by a live v13 observation.
The `36a08778` reasoning session reached its allotted deadline without finishing
its solver; the `IndexError` events were in model-generated code.

Cleanup evidence has a limit: three archived scratch directories retain PID
marker files despite the task-final cleanup hook and global cleanup check. The
archive cannot show whether those processes were alive, so it does not prove a
live leak or fully verified per-task cleanup. A future validation should emit
per-task cleanup receipts and verify marker removal. This does not change the
passed public serving, inference, solver-delivery and ensemble-merge gates.
See `trace_audit/v13_trace_audit.json` and consolidated `terminal_audit.json`.

At 2026-09-27T00:21:31.866922+00:00, the heartbeat was confirmed **PAUSED** after this successful terminal audit. No new GPU validation or competition entry was launched.


### Version 13 submitted to the competition

At 2026-09-27T00:31:25.007949+00:00, user-authorized code submission **56593108** was verified in competition `arc-prize-2026-arc-agi-2`, status **SubmissionStatus.PENDING**. The request explicitly selected `jcole75/nvarc-arcsmith-l4x4`, version **13**, output `submission.json`; Kaggle associated script version ID `353125128`. A fresh remote pull matched all frozen cell sources and confirmed COMPLETE, private/offline, NvidiaL4/nvidiaL4. No new notebook version or public validation was launched. The hidden rerun score is pending. Dispatch, response and remote verification are saved under `work/arcsmith_score625_audit_20260925/submission_v13_20260927/`.


### Version 13 official competition result: 29.44

At 2026-09-27T21:48:31.949750+00:00, Kaggle reported submission **56593108** as **COMPLETE**, with official leaderboard `publicScore` **29.44** and no published `privateScore`. This is the scored hidden competition rerun, distinct from the reused visible integration panel (3/5). Prior ARCsmith v5 scored 6.25; the recent dual-LR NVARC v7 submission 56507093 scored 28.89, making the descriptive difference +0.55 points. These different submissions do not isolate ARCsmith contribution or establish hidden coverage/runtime. The exact completion time and hidden traces are not available from this status snapshot. Fresh API receipt: `work/arcsmith_score625_audit_20260925/submission_v13_20260927/official_score_check.json`.
