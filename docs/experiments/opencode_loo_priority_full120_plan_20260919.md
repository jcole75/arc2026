# Fresh LOO-priority OpenCode full120 plan

## Question

Can a cheap, label-safe leave-one-training-pair direct-grid screen turn continuous task admission into more exact ARC-AGI-2 outputs per startup-to-cleanup hour by prioritizing tasks that Qwen-27B is more likely to solve?

This is the next policy experiment after the current 1,200-second task-cap replication. It is not a claim that the historical association will transfer prospectively.

## Frozen treatment

1. Start the charged clock before model readiness and screening.
2. For every one of the 120 public-evaluation tasks, produce two independent direct-grid predictions for a deterministically selected held-out official training pair. The model sees the remaining official training pairs and the held-out input, never the held-out output or any query output.
3. Score each prediction against the held-out training output on the host. The priority score is the arithmetic mean of the two whole-grid pixel accuracies. Parse failures score zero. Do not use query labels, historical query outcomes, task IDs, or prior OpenCode solves in the score.
4. Preserve the multi-test-first policy: sort first by visible query count descending. Within each query-count bucket, use descending priority score with deterministic task-ID tie-breaking.
5. Preserve exploration. In every block of five admissions within a query-count bucket, allocate four tasks from the top of the remaining priority order and one task from the lower half of the remaining bucket, selected by a frozen seed. Do not discard low-score tasks.
6. Run the same Qwen-27B OpenCode policy, concurrency 15, prompt, verifier, and generation settings as the accepted task-cap arm. Use a 1,200-second total per-task cap only if the current cap replication passes its promotion gate; otherwise use the replicated accepted runtime policy.
7. Stop at the same one-hour startup-to-cleanup budget. Charge screening, OpenCode inference, verification, scoring, finalization, and cleanup to that clock.

## Comparison and gate

Use the terminal replicated task-cap run as the matched control only if model identity, task set, prompt, task budget, concurrency, and outer clock are identical apart from the fresh screen and admission order. Report:

- exact top-2 test outputs and exact outputs per charged hour;
- official task-averaged top-2 points;
- screen wall time and tokens;
- task admissions, completions, training-perfect programs, and exact outputs by priority quintile and exploration status;
- score-time curves and full denominators.

Promote only if the fresh treatment improves exact outputs per charged hour without reducing official task-averaged points, and the improvement is not solely an oracle union or a reused-screen artifact. Replicate a passing treatment before physical four-L4 validation.

## Evidence basis

The prior two-sample LOO direct-grid study retained a historical solvability AUC near 0.73 on public30 and about 0.75 on task-disjoint dev16. Those measurements justify this prospective test but do not count as its result. The current task-cap arm has demonstrated substantially higher task completion throughput without yet producing exact outputs from the cap-induced extra completions, making admission priority the next mechanism to test.
