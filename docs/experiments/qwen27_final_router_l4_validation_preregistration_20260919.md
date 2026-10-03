# Conditional four-L4 validation after final admission replication

Status: prepared decision rule; do not spend Kaggle GPU time until the frozen GH200 pair seals.

## Common validation contract

- Hardware: one Kaggle four-L4 session, at most two wall-clock hours for the America/Chicago day
  and eight charged GPU-hours.
- Workload: the complete visible ARC2 public-evaluation set with continuous task admission; do not
  replace it with a 15-task batch that cannot measure replenishment after early completions.
- Pipeline: NVARC93K predictions remain protected; OpenCode fills residual slots. Use the promoted
  quick-conclusion step-6 prompt, all original training pairs, training-only verification,
  concurrency 16, one shared absolute stop and a 120-second durable-publication reserve.
- Record model startup, NVARC time, router time, OpenCode time, cleanup/publication time, per-task
  completion times, tokens, full output denominator, correct outputs, official task-averaged
  points, and score versus charged time. Public labels remain host-side and are used only for the
  visible validation report.
- Acceptance requires a valid final `submission.json`, every task and attempt present with valid
  grids, no hidden secondary timeout, no stale predictions counted as OpenCode work, and an
  observed four-L4 result rather than a GH200 conversion estimate.

## Branch A: final output-utility replication passes

Build an integrated notebook that loads Qwen-27B once, runs the strict eight-vote screen, ranks
residual tasks by YES fraction times visible test count with frozen exploration, then reuses the
same server for OpenCode. Charge screen and solve time from one shared clock. Validate that routing
improves correct outputs per charged hour and does not reduce official points relative to the
matched final-panel control before making it the submission candidate.

## Branch B: final output-utility replication fails

Use the locally validated baseline notebook
`notebooks/arc2026-nvarc93k-nvfp4-opencode-quickconclusion-20260919.ipynb` with multi-test-first
residual ordering. Do not integrate the rejected router. The physical run remains useful for
verifying four-L4 startup, concurrency, continuous admission, publication and projected hidden-run
coverage.

## Promotion boundary

The physical run validates runtime and estimates competition yield; it does not tune on hidden
competition outcomes. Keep the notebook private until its artifact and completion receipt are
audited. A successful visible run may replace the current candidate only when the executed
notebook hash, attached datasets, accelerator setting and produced submission are preserved.
