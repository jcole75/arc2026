# Ensemble selection for the Kaggle 12-hour L4×4 limit

The user authorized GH200 comparisons of NVARC93k, original NVARC4B,
fine-tuned NVARC2B, DRM1280, T5Gemma2 1B, CodeT5 large and ARCsmith, with
priority on 93k paired with ARCsmith, original NVARC or DRM. The user chose
Kaggle's 12-hour L4×4 limit and suggested the existing holdout30 and ARC1.5.

## Frozen comparison

- ARC2 holdout30: all 30 tasks, 50 test outputs; challenge SHA256
  `5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c`.
- ARC1.5 hard100: all 100 tasks, 100 outputs; challenge SHA256
  `eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014`.
- Both are reused public development benchmarks. Repeated experiment selection
  on these panels is not untouched confirmation or an official hidden score.
- No test outputs enter the generation bundle. Solutions stay on the
  workstation and are opened for scoring after predictions and label-blind
  ensemble choices are frozen.
- Score both query-micro and fractional task-macro top1/top2, added/lost solves,
  fully solved tasks, coverage and wall time. Oracle union is a diagnostic
  diversity ceiling; the deployable result has only two attempts.
- Preserve the chosen primary checkpoint's valid attempt1 in each candidate policy. Compare missing-only
  filling, a distinct candidate from each source, rank agreement, and the
  existing lowest-quartile policy using genuine finite top1 KGMon when present.
- GH200 timing measures research cost. A Kaggle budget estimate needs measured
  L4 stage timings, startup cost, worker allocation and remaining-task coverage;
  a raw GH200-to-L4 multiplier is insufficient.

The frozen plan and source manifest are in
`work/ensemble_selection_20260928/bundle/PLAN.json` and `SHA256SUMS.json`.
The eight NVARC component cells come byte-for-byte from the v17 repair notebook
SHA256 `cc26949ddb9ce44d967615d4de5b4c15ba1b150625b3a0247a80a5b36381bd5f`.
The local extraction runner and path-binding wrapper have independent hashes.
This is a GH200 component reproduction, not an exact Kaggle runtime claim.

## Capacity and first dispatch

On September 28 at 12:49 UTC, GH200 `192.222.56.189` showed zero GPU processes
and 0 MiB allocated. The unrelated arc-lab CPU service remains untouched.
NFS `/lambda/nfs/east-3` is mounted; model shards of the 93k checkpoint match
`cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab`
and `fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244`.

The first prediction-only dispatch used 32 training views, 16 inference views,
8 KGMon rescore views, LR5e-5 and a 1320-second per-task cap. Its total process
cap was 21,900 seconds. It stopped after **12.75 seconds, before model loading
or training**, because the inherited GH200 environment exposed Transformers
5.5.0 and the frozen component correctly requires 4.55.4. No prediction or
accuracy result was produced. This is a dependency preflight failure, not
evidence about the model or the ensemble.

The preserved failed run is
`/lambda/nfs/east-3/arc2026-drm/runs/ensemble_selection_20260928/nvarc93k_holdout30`.
An isolated dependency overlay now passes import of the frozen solver with
Transformers4.55.4, Unsloth2025.9.7 and TRL0.22.2. Torch2.7/CUDA12.8,
Triton3.3, bitsandbytes0.47 and NumPy1.23.5 remain GH200-specific compatibility
choices; this is not an identical Kaggle software environment. The version
check remains enabled. The successor is frozen separately in `bundle_r2`,
with sequential 93k then original4B holdout30 arms. Original4B starts only after
finite training and all planned inference views pass for 93k. Each arm has a
21,900-second hard cap, with no automatic retry.

## Candidate provenance

The original 4B canonical model is
`sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1`. Its old NFS location
is absent on this host. The pinned public artifact has now been recovered to
`/home/ubuntu/arc2026/models/nvarc-original4b-sft139-v1-20260928`; both shards
match the recorded original-model hashes. The model has a `VERIFIED.json`
receipt. A local
step4000 continuation cannot substitute for the original.

Historical context: `arc_competition_sprint_progress_20260913.md` records an
original4B submission scoring 32.36 with 128/16/8 settings and a reconstructed
version2 code payload. That result is separate from the new 32/16/8 checkpoint
comparison; neither the score nor its runtime may be assigned to 93k.

The repaired Kaggle v17 validation and its automation are independent of this
research. This research has not uploaded another notebook or submitted an
entry. Fresh quality results and deployment selection remain pending.

## Reused component controls

`saved_sources/registry.json` binds complete DRM1280 and T5Gemma2 chunk123
predictions to the frozen 30-task/50-output panel. Independent host scoring
gives DRM 8/50 top1 and 10/50 top2, and T5Gemma2 5/50 top1 and 8/50 top2.
These are descriptive controls with different historical compute recipes.
The CodeT5 Xid79 failure produced a skeleton only and is excluded.

The deterministic DRM-primary + T5-secondary comparison is sealed in
`work/ensemble_selection_20260928/drm_t5_descriptive/`. One-each and rank-vote
yield 11/50 query top2 (fractional task-macro 0.2111), versus DRM 10/50
(0.1833); two query solves are added and one is lost. All 50 primary attempt1
grids remain unchanged. Source oracle union is 13/50 (0.2389), strictly a
diversity ceiling. Four focused CPU comparison regressions pass.

## GH200 runtime repair and current dispatch

The r2 queue loaded 93k correctly but stopped after 47.39 seconds without a
training receipt. CPU reproduction isolated `OSError: AF_UNIX path too long`
from a Manager socket beneath the 92-character NFS TMPDIR; the parent surfaced
only `EOFError`. The short-path control succeeded. `dataset_num_proc=1` alone
still uses a Manager in this installed datasets version, so r3 uses both a
short per-arm `/tmp/nv-ens3` directory and explicit one-process tokenization.
All training arguments remain unchanged. Failed r2 receipts are preserved,
and its original4B arm was never dispatched.

The separately frozen r3 queue was dispatched once at **13:20:52 UTC**:
`/lambda/nfs/east-3/arc2026-drm/runs/ensemble_selection_20260928_r3`.
Its plan SHA256 is `69881cdb65bf9851786079a7bed5b524a146923314fa68e17201285277df4fc8`;
manifest SHA256 is `c0e01e44fcb2b2185af67c9380190e10a6d11da25db718786456daf1880abdae`.
The current state and conditional second arm are recorded in
`work/ensemble_selection_20260928/research_state.json`. The research monitor
continues every 20 minutes and reports meaningful results or failures only.
Training and inference acceptance remain pending.

R3 passed actual model execution: first task `78332cb0` completed 32 training
steps with training loss 0.0245641 (finite) in 11.9325 training seconds; its
16 views per output began decoding. This verifies the repaired startup on
one task only. Full-panel receipts, candidates, quality and total time remain
pending. The owned GPU worker is PID1433221.

The CPU comparison plan is frozen before these new model predictions finish
in `work/ensemble_selection_20260928/cpu_comparison_plan.json`. It tests both
93k-primary/original-secondary and the reverse orientation, plus 93k with
saved DRM and T5 controls. Primary preservation applies within each policy;
which checkpoint supplies the primary is an empirical comparison.

Later r3 progress: 6 finite-training receipts, 164 completed inference views
and 109 views with candidates, no inference errors. These counts are live
progress, not full-panel acceptance or accuracy. Ten CPU regressions now
cover the label-blind comparison, production admission digest binding,
finite-but-ineligible score exclusion, novelty after quartile selection,
placeholder-vs-genuine-zero handling, and the secondary normalizer CLI.

Final host-tool checks: 12 focused regressions pass, with clean Ruff output.
The normalizer honors authoritative kept/empty status, preserving valid nonzero
grids with absent sidecar counts and genuine returned identity grids. Both
standalone and wrapped production KGMon receipts take the same strict digest
and eligible-cohort validation path. New comparison directories and normalized
outputs cannot silently overwrite prior sealed artifacts.

## Concurrency and throughput observation (13:41 UTC)

The current **single-GH200 research** worker has 11 finite training receipts and
300 completed inference views across 11 task groups, with no inference errors;
the eleventh task is still decoding. The queue began at 13:20:52 UTC, so this
is about 10 fully decoded tasks in 20 minutes. A 12-second `nvidia-smi` sample
showed 22–33% GPU utilization and 11.4–12.1 GB of 96 GB memory in use. These
are live throughput and device measurements, not accuracy or terminal
acceptance. At this pace the first 30-task arm is roughly an hour, subject to
task-size variance.

The production Kaggle NVARC notebook already uses `mp.spawn` with
`nprocs=CFG.NUM_GPUS` and a shared task queue, so the L4×4 run has one task
worker per GPU. GH200 has one GPU; running multiple research processes on that
same device could improve wall time, but would compete for compute and change
the comparison environment. Keep the dispatched r3 queue immutable and let its
conditional original-4B arm finish. For later ARC1.5 or ARCsmith research,
consider a separately frozen two-worker task-shard pilot with disjoint
challenge-only task IDs and output directories; accept it only if full receipt
coverage and merged predictions match the one-worker path and measured total
throughput improves. Do not infer an L4×4 speedup from GH200 utilization alone.

## Completed 93k holdout30 component and first pair comparisons

The frozen r3 93k arm completed at **15:02:13 UTC**. Its local independent
receipt audit exactly matched the host audit: all 30 task training receipts
passed with finite losses (960 total update steps); all 800 planned inference
views across 50 test outputs completed without errors. Forty-three outputs had
at least one candidate and seven had completed empty searches. The supervisor
ran for 6,076.6 seconds (101.3 minutes); the notebook summary measured
6,061.8 seconds, and completed inference batches account for 5,681.6 seconds.
These are GH200 component times, not Kaggle L4×4 timing. The challenge-only
prediction process did not open solutions; the complete predictions, bound
slot/admission reports, and receipts were mirrored under
`work/ensemble_selection_20260928/mirror_r3/nvarc93k_holdout30_r3/`.

Host-side scoring was done only after the saved 93k predictions and each
deterministic merge were sealed. On the reused holdout30 development panel,
93k alone solved **6/50 top-1 and 6/50 top-2**; both fractional task-macro
rates are 0.1056. Two tasks were fully solved. With the provenance-bound saved
DRM1280 predictions as secondary, one-each-distinct and rank-vote each solved
**6/50 top-1 and 12/50 top-2** (fractional macro 0.1056 and 0.2111): six
query solves added, none lost, six tasks fully solved. Hole-fill and the
finite-KGMon lowest-quartile policy each reached 7/50 top-2 (macro 0.1222).
The 93k+DRM oracle union is 12/50, a diversity ceiling; the one-each result
happened to meet it on this panel, but does not establish hidden performance.

With saved T5Gemma2-1B as secondary, one-each-distinct and rank-vote reached
7/50 top-2 (macro 0.1389), adding one query solve and losing none. All 43
genuine 93k attempt-1 slots stayed byte-for-byte unchanged in every merge;
one-each filled the seven empty attempt-1 slots and intentionally replaced
32 of 35 filled attempt-2 slots for the 93k+DRM comparison. It did not lose
a solve here because 93k top-2 equals its top-1. Source recipes and compute
budgets differ; these are descriptive pair comparisons, not a causal claim.
The conditional original-4B arm has started and both checkpoint orientations
remain unscored. No ensemble selection follows from this partial result.

### 93k settings and selection audit after the 6/50 result

The 6/50 score is reproducible on this particular reused development panel:
the September 1 exact-runtime 93k control independently scored 5/50 top-1
and 6/50 top-2, with the **same six** top-2 query IDs as r3. Twenty-nine of
50 full prediction pairs match exactly. That older run used the same 32/16/8
augmentation counts, 8,192-token sequence limit, singleton task groups and
KGMon-both selection, although it stopped with eight unresolved queries;
r3 completed every planned view. Both notebook solvers set the actual training
optimizer rate to **5e-5**, as specified by the r3 plan. The r3 summary's
`learning_rate: "2e-5"` was a misleading field copied from a legacy
environment default; it was not the optimizer rate. The unfrozen local runner
now reports `make_train_args()` for modern notebooks, with a focused
regression test. The immutable r3 bundle and active original-4B worker were
not modified.

Host-side inspection of the already frozen r3 inference files found 553 valid
raw candidate occurrences across 43 outputs. A correct grid appeared among
raw candidates for **12/50** queries, including six whose correct grid was
not selected into the final top two. This is a label-using oracle diagnostic,
not a deployable score or a permissible generator input. Two label-blind
ranking diagnostics give descriptive top-2 results of 7/50 each on these
saved candidates (the existing `score_full_probmul_3` rule and raw vote
count), but selecting
a rule on this reused panel would overfit. The concrete issue to investigate
is ranking and candidate coverage, not a newly established checkpoint load
or 32/16/8 execution failure. The independently reproducible audit is in
`work/ensemble_selection_20260928/holdout30_93k_settings_audit_r3.json`.
The next 93k comparison should freeze the KGMon and full-probability ranking
rules before scoring the separately generated ARC1.5 hard100 predictions;
this holdout30 inspection alone is not a promotion gate.

## User-requested GH200 concurrency pilot (16:14 UTC)

The user explicitly requested concurrency after observing low utilization.
The already-running r3 original-4B holdout30 arm cannot safely be split
mid-run, so it remains frozen. A separate r4 pilot now runs two 93k workers
on disjoint ARC1.5 challenge-only shards: worker A receives `task_1` and
`task_3`; worker B receives `task_2` and `task_4`. The pilot source and
23-file hash manifest are frozen in
`work/ensemble_selection_20260928/bundle_parallel_pilot_r4/`; no solutions
or test outputs are in either shard. Its remote root is
`/lambda/nfs/east-3/arc2026-drm/runs/ensemble_selection_20260928_parallel_pilot_r4`.
Both processes started at 16:14:46 UTC with independent output and cache
directories, a 3,600-second worker budget, and a 3,900-second hard cap.
The ownership check found only the identified r3 original-4B GPU process
before launch. Shortly afterward all three owned processes were present,
using about 38 GB of 96 GB GPU memory in aggregate, and both pilot workers
began real 32-sample training. This proves concurrent startup, not faster
completed-task throughput or accuracy. Before scaling concurrency, require
finite training, full planned inference, no errors, continued original-arm
health and a measured throughput benefit. Preserve pilot artifacts and do not
replay tasks just to fill GPU idle time.

The pilot subsequently passed a label-free terminal audit: four finite
training receipts, all 64 planned inference views, zero errors, and no
timeout. The two shard durations were 255.3 and 130.1 seconds, with 255.3
seconds of concurrent wall time. Their sum (385.4 seconds) demonstrates
actual overlap, but is not a matched serial counterfactual; the pilot is
unscored. Its local small receipts are in
`work/ensemble_selection_20260928/parallel_pilot_r4_receipts/`, with an
independent audit in `parallel_pilot_r4_audit.json` in the parent directory.

A separate immutable r5 bundle now runs the **remaining 96 ARC1.5 tasks**
in two disjoint 48-task shards, reusing the four pilot task outputs without
replay. The r5 plan SHA256 is
`1fc2cb838c830431047aaf2c12e29297316e5966bf9f35c2e6e8fded46750076`;
manifest SHA256 is
`1c9499befd6325619963800fa347615aa5d12f443ff5cccd5608254b172e02b1`.
Both workers launched at 16:23:30 UTC under
`/lambda/nfs/east-3/arc2026-drm/runs/ensemble_selection_20260928_parallel_full_r5`.
Each has a 21,600-second work budget and 21,900-second hard cap. The
pre-launch GPU owner was only the identified r3 original-4B process. All
three owned processes were subsequently visible; the r5 workers each loaded
the 93k checkpoint into about 10.5 GB of GPU memory. Full100 coverage,
accuracy, host-side comparison and L4 feasibility remain pending.

## Completed fresh holdout30 checkpoint comparison (16:40 UTC)

The original NVARC 4B arm completed with return code zero. The mirrored
source-bound receipt and an independent local rerun of the component auditor
agree semantically on every check: all 30 task training receipts have finite
loss (960 optimizer steps total), all 800 planned inference views completed,
there were no inference errors, and 43/50 queries had candidates. Seven
queries were completed empty searches. The worker used 5,875 seconds on
GH200; this is execution time, not Kaggle queue time or an L4 estimate.
Its final submission SHA256 is
`116fd0778eb6263653c5b836435f7cc2dc3f6f2cf17140ce9d3d6149ed9efea3`.

Both predeclared 93k/original orientations were scored on the same **reused
public holdout30** panel after predictions, normalized secondary submissions,
and deterministic merges were sealed. Scores are query-micro exact solves;
macro is the mean fraction solved across 30 tasks.

| Primary / policy | Top 1 | Top 2 | Top-2 task macro | Fully solved tasks | Added / lost versus primary | Valid primary slots preserved |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 93k alone | 6/50 | 6/50 | 0.1056 | 2 | — | Yes |
| 93k + original, hole fill | 6/50 | 7/50 | 0.1389 | 3 | +1 / 0 | Yes |
| 93k + original, one each | 6/50 | 10/50 | 0.2056 | 4 | +4 / 0 | No; 26 valid second slots changed |
| 93k + original, low KGMon quartile | 6/50 | 7/50 | 0.1389 | 3 | +1 / 0 | No; selected second slots are replaceable by policy |
| Original 4B alone | 6/50 | **12/50** | **0.2556** | **6** | — | Yes |
| Original 4B + 93k, hole fill | 6/50 | **12/50** | **0.2556** | **6** | 0 / 0 | Yes |
| Original 4B + 93k, one each | 6/50 | 8/50 | 0.1556 | 3 | 0 / −4 | No; 25 valid second slots changed |
| Original 4B + 93k, low KGMon quartile | 6/50 | **12/50** | **0.2556** | **6** | 0 / 0 | No; selected second slots are replaceable by policy |

The original 4B top-two solves contain all six of 93k's; their top-two oracle
union is therefore 12/50. The original checkpoint reaches the user's
approximately 12/50 expectation on this panel, while 93k has the same six
selected top-two solves as its historical exact-runtime control. The raw 93k
candidate oracle of 12/50 remains a selection diagnostic only. This result
supports keeping original 4B as primary **for this panel** and protecting
its valid second slots. It does not establish that 4B is best on ARC1.5,
with ARCsmith, or within the Kaggle 12-hour L4×4 budget. Per-orientation
frozen merges, added/lost IDs, primary-slot checks and hash-bound inputs are
in `work/ensemble_selection_20260928/holdout30_fresh_pair_r3/`; the compact
terminal audit is `work/ensemble_selection_20260928/holdout30_fresh_pair_terminal_audit_r3.json`.

## ARC1.5 r5 inference failure observed while running (16:59 UTC)

The two frozen r5 workers remain alive and continue through their disjoint
shards. At the first-batch inference step for `task_31`, `task_32`, and
`task_35`, however, their receipts report `RuntimeError: No available kernel`.
Training for those tasks had finished with finite loss. The trace reaches
PyTorch scaled dot-product attention through Unsloth Qwen3 inference. The
frozen solver disables math SDPA; the runtime reports that flash attention
rejects the non-null attention mask, fused kernels reject the 32-query-head
versus 8-key/value-head GQA shape, and cuDNN rejects query length one. With
the math fallback disabled, no remaining backend can serve those inputs.
This is an inference execution failure, not a scored model miss or a GPU
out-of-memory finding. Workers continue to subsequent tasks, but full100
receipt acceptance cannot be claimed from the current partial run.

The r5 bundle and active processes remain untouched. The three failed task
IDs and source-level diagnosis are frozen in
`work/ensemble_selection_20260928/arc15_r5_partial_inference_failure_20260928.json`.
After terminal audit, any correction must use a separately frozen successor
with a focused SDPA fallback test and explicit missing-task coverage; no
current worker is being hot-patched or restarted.

The r5 supervisor reached terminal **FAILED** at 17:55:46 UTC. Both workers
returned code 1 without a `submission.json`; neither hit its hard timeout.
An independent local audit of mirrored receipts found finite training for
all 96 assigned tasks (3,072 optimizer steps), but only **1,488/1,536**
planned inference views completed. The three failed tasks each have an error
receipt for their first four-view batch and no completed views; every other
r5 task completed all 16 views. Combining the accepted four-task pilot gives
**1,552/1,600** completed hard100 views, with exact disjoint task coverage
and no test outputs in either challenge bundle. There is no accepted full100
submission or score. The terminal state and label-free audit are preserved
in `work/ensemble_selection_20260928/parallel_full_r5_terminal/` and
`work/ensemble_selection_20260928/arc15_r5_terminal_audit_20260928.json`.

At 18:07:54 UTC, I dispatched a separately frozen r6 repair for **only**
`task_31`, `task_32`, and `task_35`; it does not replay the other 97 tasks or
score predictions. The r6 notebook differs from r5 by one setting:
`torch.backends.cuda.enable_math_sdp(True)`. A focused GH200 probe with masked,
single-token, 32-query-head/8-key-value-head attention reproduced r5's exact
`No available kernel` failure with math SDPA disabled and returned a finite
tensor with it enabled. The remote r6 manifest verified all 26 files, its
challenge file contains precisely the three input-only test tasks, and no
GPU process owned the card before dispatch. The 3,600-second worker budget
and 3,900-second hard cap are supervised under a new output root. Receipt:
`work/ensemble_selection_20260928/arc15_sdpa_repair_r6_dispatch_receipt.json`.
Full100 acceptance and scoring still await 48/48 repaired inference views,
finite training, a clean submission, and a provenance-bound merge with the
previously completed r4/r5 outputs.

## Local RTX 3090 repair and complete ARC1.5 NVARC93k result (29 September)

The user authorized bounded ensemble experiments on the local RTX 3090 while
the GH200 study remains paused. The first local action completed the precise
r6 repair scope on `task_31`, `task_32`, and `task_35`, using the same frozen
32/16/8 recipe with math SDPA enabled. The worker opened no solution file and
received input-only test cases. All three training receipts were finite (96
optimizer steps total), all 48 planned inference views completed, and there
were no runtime errors or hard timeout. `task_31` and `task_32` returned
candidates; `task_35` was a genuine completed-empty search. The process used
1,071.6 seconds. The accepted audit is
`work/ensemble_selection_20260928/local3090_repair_r7/terminal_audit.json`.

The frozen r8 full100 artifact combines r4 tasks 1–4, every successful r5
task, and the three r7 repairs exactly once. Its receipt audit contains 100
finite training receipts and **1,600/1,600** completed inference views. Of 100
queries, 95 have at least one model candidate and five are completed-empty
fallbacks (`task_35`, `task_37`, `task_41`, `task_57`, and `task_80`). The
submission SHA256 is
`4eb7145b4387f42723c6bfec71d9fba186bc865c57446c53cbcacd13a86d8b31`.
The occurrence-bound slot report records 161 kept slots and 39 empty slots.
The v18 scored-hole admission policy found 95 retained-first-answer queries
with finite top-1 KGMon, selected the lowest 24, and included three
existing-hole-priority queries. Both-blank queries remained unscored.

After those predictions, slot states, admission rows and the deterministic
full100 merge were sealed, host-side scoring against the reused public ARC1.5
hard100 solutions produced:

| Model | Query-micro top 1 | Query-micro top 2 | Fractional task-macro top 1 | Fractional task-macro top 2 |
| --- | ---: | ---: | ---: | ---: |
| NVARC93k full100 r8 | **74/100** | **78/100** | **0.74** | **0.78** |

This is the first complete score for this arm. Each task has one query, so
query-micro and fractional task-macro coincide. The panel is reused public
development data and this result is neither hidden confirmation nor an
official competition score.

## Local label-blind diversity pilot (r9)

A four-task pilot completed on the local NVARC Qwen3 4B step-4000 converted
checkpoint. Its tasks are the first four rows of the already-frozen r8 KGMon
selection order: `task_38`, `task_32`, `task_17`, and `task_27`. This choice
was fixed before opening ARC1.5 labels. The run uses the same input-only
challenge, 32/16/8 recipe, math SDPA fallback, prediction-only worker and a
275 W GPU power cap. Its model shard hashes differ from the original 4B r3
artifact, so the result will be reported as a separate checkpoint rather
than attributed to original 4B.

The r9 worker returned code zero in 840.2 seconds with four finite training
receipts, **64/64** completed views, and no runtime errors. Peak GPU memory was
17,706 MiB; mean utilization was 74.6% under the 275 W cap. It returned
candidates for `task_32`, `task_17`, and `task_27`; `task_38` was a genuine
completed-empty search. The candidate for the existing second-answer hole on
`task_32` duplicated its retained first answer, so the novelty gate correctly
left the hole unchanged. The two complete-pair candidates changed only
attempt 2 for `task_17` and `task_27`.

After the sparse secondary, occurrence-bound slot report and every merge were
frozen, host scoring found no gain or loss:

| Four-task sparse secondary policy on full100 | Top 1 | Top 2 | Added / lost top-2 solves | Primary attempt 1 protected |
| --- | ---: | ---: | ---: | --- |
| NVARC93k primary | 74/100 | 78/100 | — | Yes |
| Hole fill | 74/100 | 78/100 | 0 / 0 | Yes |
| One each distinct | 74/100 | 78/100 | 0 / 0 | Yes |
| Rank vote | 74/100 | 78/100 | 0 / 0 | Yes |
| v18 scored-hole selected policy | 74/100 | 78/100 | 0 / 0 | Yes |
| Candidate oracle union | 78/100 | 78/100 | 0 / 0 | n/a |

Thus this step-4000 checkpoint added no correct candidate outside the existing
NVARC93k top-two set on the four routed queries. The exact v18 merge changed
attempt 2 on `task_17` and `task_27`, with no added or lost solve; it did not
fill either existing hole because `task_38` was empty and `task_32` had no
novel candidate. The terminal audit is
`work/ensemble_selection_20260928/local3090_step4000_pilot_r9/terminal_audit.json`.

The exact original 4B r3 artifact is being downloaded from its pinned public
Kaggle model version to the mounted 8 TB model store. A matching four-task
pilot may start only after both 6.8 GB model shards plus config and tokenizer
files match the pinned `VERIFIED.json` hashes. Candidate generation and merge
will be frozen before any host-side scoring, and deployable comparisons will
keep valid NVARC93k primary answers protected.

## Exact original4B local diversity pilot (r10)

The pinned original NVARC 4B model was downloaded directly from Kaggle model
version `sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1`. Both weight
shards, `config.json`, `tokenizer.json`, and `tokenizer_config.json` match the
hashes recorded for the original r3 arm. The earlier incomplete transfer was
removed only after this verified copy was installed on the mounted 8 TB model
store.

The r10 pilot used the same four label-blind routed queries as r9 and the same
input-only 32/16/8 recipe with math SDPA enabled. It returned code zero in
760.4 seconds with four finite training receipts, **64/64** completed views,
and no runtime errors. The RTX 3090 was capped at 275 W; peak memory was
17,526 MiB, maximum temperature 69 C, and mean utilization 77.9%. The normal
350 W limit was restored after the worker exited, and the current boot log
contains no NVIDIA Xid error.

Original4B returned one candidate, for `task_17`. `task_32` and `task_38`
remained existing second-answer holes, while `task_27` completed without a
candidate. After freezing the sparse secondary and deterministic merges,
host-side scoring on the reused public ARC1.5 hard100 panel found:

| Exact original4B sparse secondary policy | Top 1 | Top 2 | Added / lost top-2 solves | Primary attempt 1 protected |
| --- | ---: | ---: | ---: | --- |
| NVARC93k primary | 74/100 | 78/100 | - | Yes |
| Hole fill | 74/100 | 78/100 | 0 / 0 | Yes |
| One each distinct | 74/100 | 78/100 | 0 / 0 | Yes |
| Rank vote | 74/100 | 78/100 | 0 / 0 | Yes |
| v18 scored-hole selected policy | 74/100 | 78/100 | 0 / 0 | Yes |
| Candidate oracle union | 78/100 | 78/100 | 0 / 0 | n/a |

The exact v18 policy changed only `task_17` attempt 2. It preserved every
attempt 1 but replaced one valid primary second slot, with no added or lost
solve. The original4B candidate therefore adds no correct grid outside the
NVARC93k top-two set on this routed pilot. This fails the predeclared
promotion gate, so a full100 original4B replay is not warranted. The accepted
terminal receipt is
`work/ensemble_selection_20260928/local3090_original4b_pilot_r10/terminal_audit.json`.
