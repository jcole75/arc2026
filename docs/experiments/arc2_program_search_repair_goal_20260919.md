# Replacement goal: verifier-guided program search and selective repair

Maximize top-2 correct ARC-AGI-2 test outputs per startup-to-cleanup charged hour, and separately report official task-averaged score. Develop a policy that improves actual competition performance on four L4 GPUs, rather than optimizing GH200 throughput in isolation.

## Research direction

1. Generate diverse, inexpensive executable programs with Qwen-27B using temperature sampling and justified, reversible AIRV transformations. Show every official training input/output pair; do not withhold a training example by default. Verify every candidate on all original training pairs. Accept general training-perfect programs as answer candidates, rejecting hardcoded examples, task-ID lookups, and other shortcuts. Training fit is evidence, not proof of query correctness.
2. Rank near-misses using training pairs passed, shape agreement, per-pair and aggregate pixel accuracy, execution validity, and candidate diversity. Compare these signals by their ability to allocate compute profitably. Do not assume an arbitrary pixel threshold works, or let large backgrounds dominate the assessment unnoticed.
3. Give repairs the candidate source and concrete expected-versus-actual outputs and errors for all training pairs. Compare a cheap code-only correction against full-reasoning repair; spend longer reasoning selectively when it adds correct outputs per minute. Preserve executable candidates early. If reasoning consumes its budget without code, explicitly account for any finalization call.
4. Test sample count, useful diversity and batching before scaling. Keep inference capacity busy through continuous admission and selective additional sampling or repair. Stop scaling treatments whose marginal solve yield does not justify cost. Do not equate different source hashes with different hypotheses. Only use augmentation checks when the corresponding transformation is justified; do not assume every ARC rule is rotation-equivariant.
5. Finish the running public-evaluation four-sample-plus-repair experiment and the queued paired code-only repair ablation. Reused-search arms are diagnostic comparisons, excluded from the fresh-run leaderboard; charge inherited costs explicitly. Promote useful findings to fresh complete pipelines and independent development replications, then a frozen task-disjoint confirmation panel.

## Evidence and operations

Keep an explicit active GH200 run and prepared, preregistered successor. Monitor actual processes through completion, promptly collect and score artifacts, audit failures, update the dashboard and evidence ledger, and launch the next useful authorized experiment. Keep the GPU productively occupied without generating redundant experiments merely to fill time. Overlap CPU verification and analysis where safe; preserve process ownership and isolate concurrent runs.

Keep query answers out of prompts, candidate selection, repair feedback and runtime routing. Host-side scoring is separate. Reserve untouched confirmation tasks; report mixed-source development results by source and never present them as public-eval evidence. Preserve full task/output denominators, exact prompts and configurations, seeds, model/server settings, training receipts, generated code, outputs, token/tool costs, truncation/errors, admission and cleanup timestamps, and score-time curves.

Show active and queued work, per-task verification/scoring progress, and recent terminal results on the dashboard. Separate fresh single-clock runs, reused-artifact ablations, partial results and failures. Report wall time, occupied GPU time and overlapping CPU work distinctly. Keep official task-averaged points separate from correct-output counts.

Use existing physical L4 evidence to diagnose bottlenecks and make only matched, qualified GH200-to-L4 projections. Keep Vast paused; use GH200 and the local RTX 3090 for development. Kaggle physical four-L4 testing is limited to two wall-clock hours per America/Chicago day, recording its fourfold GPU-hour cost. Preserve visible-public versus hidden-rerun semantics and maintain the strongest reproducible competition notebook.

The two-update RLVR comparison has been completed and failed its promotion gate. Keep it unpromoted; do not repeat it as unfinished work. Revisit training only with a concrete hypothesis, stronger reward signal and a bounded evaluation plan.

Make keep/reject/next decisions from replicated score-per-hour evidence. Success requires a reproducible improvement on disjoint public-evaluation tasks with credible four-L4 runtime evidence and a validated runnable competition notebook—not training reward, a favorable mixed-panel result, or an oracle union of candidates.
