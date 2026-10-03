# ARCsmith inference completion repair, 2026-09-26

Local candidate:
`notebooks/arc2026-nvarc-arcsmith-inference-receipts-20260926.ipynb`.
SHA-256: `f45e8623fa97befe78790b3cb4f9e5d555372972079b99013a75f00364e2d94e`.
This candidate has CPU validation only; this integration did not launch a
Kaggle run. All custom source remains in ordinary notebook cells. The model,
binary and wheel attachments retain their existing locations.

## Saved v12 result

The immutable base is the uploaded v12 source with SHA-256
`a09c88f431b4311041004c83dcea9d56d06371dd96195664ec53af8272d00c92`.
Its saved public integration run finished the pipeline in 3992.16 seconds
(66 minutes 32 seconds). On the reused four-task, five-output panel, NVARC
solved 2/5 outputs and the ensemble solved 3/5, for both top-1 and top-2.
ARCsmith added one solve and lost none of the NVARC solves. These are visible
public-panel results, not a competition score or a matched speed comparison.

The original acceptance report failed solely because NVARC saved valid
candidates for 3/4 primary queries. The kernel log shows all four primary
queries reached inference; `0934a4d8_0` had two prompts but no saved candidate.
Its reported 46.3 seconds is the entire group duration, including training.
The old log did not record raw beam counts or first-token likelihoods, so it
does not establish exactly where that search emptied out. Both a search with
no complete sequence under the cutoff and rejected decoded grids need to be
distinguished from missing execution.

Evidence is preserved under
`work/arcsmith_score625_audit_20260925/execution_v12_output/`, especially
`INLINE_ACCEPTANCE.json`, `independent_scoring.json`, and
`nvarc_opencode_l4_readable_20260922/FINAL_RECEIPT.json`.

## Changes

Each inference batch now writes an atomic lifecycle receipt containing its
planned augmented query IDs, raw beam counts, decoded and valid-grid counts,
effective score cutoff, timestamps, and empty-result classification. Completed
empty searches count as executed. Skipped batches, decoder errors, and searches
returning after the group deadline do not count as completed.

Public acceptance requires all planned views of every primary query to have
fresh completion receipts. Missing, partial, duplicate, stale, future-dated,
or malformed records fail the check. Candidate coverage remains a separate
diagnostic, and genuine NVARC answers remain protected by the existing merge
checks. Historical v12 acceptance has not been retroactively changed.

Search completion is captured before optional rescoring. Later rescoring or
publication cannot turn completed inference into a timeout. A long whole-call
duration only flags that the DFS cap may have been reached: it includes prefill
time and cannot prove that the DFS-only timer expired. No decoding threshold,
training recipe, augmentation count, model call, retry policy, or runner
command was changed.

The embedded REPL also retains its namespace through long idle gaps while a
finite task deadline remains live. Unlimited tasks retain the existing idle
fallback. This fixes idle retirement; it does not establish preservation across
PRoot parent teardown, which remains a separate known limitation.

## Validation

The focused suite exercises the exact frozen inference batch, actual embedded
acceptance and clock cells, stale and incomplete receipts, and REPL lifetime.
The notebook verifier accepts all 20 inline bundle sources, all eight NVARC
source gates, and the actual embedded runner command. Receipt:
`work/arcsmith_score625_audit_20260925/inference_receipts_local_verification_20260926.json`.

A real local REPL-server reproduction scales the idle fallback to 0.5 seconds
and pauses 1.2 seconds between cells. The original finite-deadline server loses
its namespace; the repaired one preserves its namespace and PID; an unlimited
task still retires through the fallback. All owned probe servers were cleaned
up. Its exact patched REPL source is
`de48bea631dc81fe0d03bbb41ee02cc9aa5c7b4b9315674bd8a2702b7cf800b0`.
Receipt: `work/arcsmith_score625_audit_20260925/repl_finite_idle_cpu_receipt_20260926.json`.

The candidate still needs a bounded Kaggle integration run before promotion.
