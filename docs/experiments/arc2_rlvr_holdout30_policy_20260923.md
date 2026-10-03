# Existing holdout30 is the primary evaluation panel

The user clarified that official training tasks are too easy for the main
comparison and explicitly chose the existing holdout30. Do not reserve a second
public-evaluation set. Training tasks remain useful for quick sanity checks and
for the RL curriculum.

- Evaluation: original 30 public evaluation IDs, 50 query outputs, unchanged.
- RL: 1,000 official training tasks and 90 other public evaluation tasks; all
  sizes, source/size-balanced curriculum. No extra dev32/sanity-set reservation.
- Query labels remain host-only. The existing holdout has no recorded RL
  exposure in the audited bootstrap/smoke/failed/skipped/updated groups; exact
  visible-content duplicates were checked independently of ID and pair order.
- Repeated evaluation used to choose experiments is development evidence;
  do not describe it as an untouched final confirmation or hidden-test result.

R48 runs fresh 27B NVFP4 base and preserved R29 checkpoint74 arms, c15 rolling
queues, multi-test first, corrected thinking-enabled rescue, pinned vLLM0.27.1,
with one-hour maximum per arm. Score exact top2 over all 50 outputs (missing
outputs wrong), coverage, errors, charged correct outputs/hour and paired
changes. Warm rates and easy-training-set success do not decide promotion.

R46's completed mixed base was 24/33, its trained arm was interrupted. R47's
additional reservation was abandoned during startup with zero model requests.
Preserve those artifacts as history; never splice their outputs into R48.

New GH200 dataset:
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/dataset_holdout30_v3`.
Set `ARC2_RLVR_DATASET_PATH` explicitly for every new run and record its manifest
hash. Original v1 artifacts remain immutable; v2 carries a superseded receipt.
Panel IDs/source hashes/exposure receipts: `arc2_rlvr_holdout30_20260923/`.

The matcher now reads panel and output counts from the verified manifest,
rather than assuming 32 tasks/33 outputs. Reserved-holdout evaluation requires
exactly the original 30 IDs; partial or unrelated panels fail validation.

Validation: 19 focused tests passed, followed by remote dataset/bundle checks,
exact adapter identity and the frozen scheduler acceptance contract.

Launch verified: R48 base arm entered evaluation, 46 actual generation requests
with native tools were captured, and GH200 utilization reached 100%. The
30-minute watcher and dashboard now follow R48 and the holdout30 policy.

`METADATA_CORRECTION.json` clarifies one inherited descriptive manifest field:
holdout labels now exist in the host grader development file, while holdout IDs
remain absent from RL training. The frozen manifest/data hashes were not edited.

## Dashboard transport repair, 14:44 UTC

The live collector repeatedly exceeded its 40-second SSH timeout while copying
full historical and active traces. Its JSON transfer had grown to 96,968,860
bytes. Enabling SSH compression preserved the complete payload and completed a
live collection in 11.81 seconds. Only the local dashboard collector was
restarted; the evaluation and its frozen settings were not changed. All four
dashboard view tests passed. The repaired local snapshot was 10.7 seconds old
(27.5 seconds since remote capture) and retained all 60 R48 task/arm details.

At the check, R48 was still in its base arm, with 39/50 outputs returned and
0/50 exact top2. Nine output rows had training-verified solvers; inspected
examples had actual query predictions, not missing-output serialization. A
sample no-solver trace hit the six-unmodified-turn guard, then used its positive
thinking-enabled rescue budget and timed out without writing a solver. Native
tool integrity showed 264 completed requests, 341 parsed tool calls, and no
swallowed calls at the earlier check. Actual GH200 utilization was 96% during
the follow-up. These are partial diagnostics, not a completed comparison or a
reason to declare checkpoint74 defective; the trained arm remains queued.

## Base completion and rescue allowance repair, 15:20 UTC

R48 base completed 50/50 output receipts with **1/50 exact top2** in 2,889.07
charged seconds (1.25 correct outputs/hour). Eleven output rows had a written,
training-verified solver. All 30 main task stages hit the six-unmodified-turn
guard; 24 subsequent task rescues timed out and six stopped on training
verification. Native tool integrity passed (320 completed requests, 387 parsed
tool calls). The checkpoint74 arm followed automatically; actual forwarded
requests route to `trained`, with recent captures and 94% GPU utilization.
Its partial score must not be compared to the completed base as a final result.

The scheduler's newly restored rescue reservation still discarded unused main
stage time: an infinite configured rescue became a static quarter-budget cap,
even after an early main-stage stop. The code-only evaluator now reclaims that
unused time, bounded by the original finite task deadline and a ten-second
host finalization allowance. Explicit finite rescue caps and disabled rescue
remain respected; callers without an enclosing task deadline retain the static
scheduler cap. The frozen-bundle gate exercises early return and deadline
exhaustion. Twenty-seven focused tests passed.

A new 52-file bundle is prepared, **not dispatched**, at
`eval_out/arc2_rlvr_rescue_reclaim_r49_20260923_prepared/`. It changes the rescue
allowance and acceptance gate only, with parent/file hashes recorded. Manifest
SHA256: `2c515b19bfa8d074ce17dce80e0897fddd21c34a74aba40288cfbb15531d1554`.
R48 is left immutable to finish. Treat its score as evidence for its static
rescue-allocation policy, not the fully available-time policy.

The prompt audit initially suggested a regression, but comparison with the
saved pre-RL `SYSTEM_PROMPT.json` disproved that: the stronger pre-RL run also
used the 9,876-character SWE system prompt. The September 15 user system-prompt
trial scored 7/49 versus 9/49 for its matched control and was rejected. Keep
the SWE prompt; no prompt replacement is justified by this finding.

The actual R48 user request includes every test input once, but omits training
input/output boards under `--rlm-training-context`; those must be read through
tools. Its empty "Training examples" heading is misleading. The local
`--rlm-inline-training-prompt` option is not enabled in R48 and is absent from
its older frozen bundle. The user asked about presenting all boards; a
preference question for the next comparison is pending. No inline-prompt
change has been deployed or silently combined with the rescue repair.
