# Fixed-opportunity evaluation preparation

This is a read-only design review for the future accepted32 comparison, not a
frozen protocol, queued run, or authorization to change the running R73 bundle.
R72's original one-hour throughput comparison and all its evidence remain intact.

The starvation is structural. The eight-update evaluation controller gives each
arm a 3600-second clock and passes the remaining time to the holdout at
concurrency15. `rlvr_eval_policy.evaluation_command` currently uses the same
`seconds` value for the global deadline and per-task allowance. The rolling
executor in `run_nvarc_opencode_fallback.py` refills as tasks finish, while
`_bounded_worker_args` clamps new work to the remaining global deadline. A late
task can therefore receive only seconds even though it is counted as attempted.

The smallest new-bundle design separates fixed task allowance from the global
watchdog and uses fixed waves or equivalent independent task clocks. Two waves
of15 would require at least twice the task allowance plus measured overhead;
startup, effect/native gates and cleanup must also remain charged. Budgets and
concurrency are not chosen by this note. A300–600-second allowance is a bounded
candidate, while lower concurrency with900–1200seconds per task would examine
longer reasoning more directly at higher total cost. The final protocol must
state these choices and match them between fresh base and trained arms.

Required reporting includes task dispatch/start/end times, configured/effective
allowance, actual wall time, stage durations, returned outputs, written and
training-verified coverage, errors/skips, observed tokens and full denominator
top1/top2. Aggregate durations once per task: evaluator output rows duplicate
the task-level `seconds` field on multiple query outputs. Wall time and observed
tokens are different compute proxies and should be labeled separately.

Final task arrivals support a completion-time curve, not a first-correct
discovery curve. A genuine budget-performance curve requires explicitly saved
eligible candidates at checkpoints, scored host-side after generation, or
separate matched budget runs. Do not manufacture early correctness timestamps
from final records. Every holdout output stays in the denominator; training
groups lacking quality contrast do not justify skipping evaluation tasks.

Before freezing a new protocol, test separate deadline/allowance forwarding,
full tail-task opportunity, slow-wave behavior, per-task timing deduplication,
and paired task/order/budget/scheduler/sampling identity. Test deadline failure
explicitly rather than silently shortening task allowances. Preserve existing
R72 tests and receipts. No new evaluation should start unless R73 reaches its
fully accepted32 target and the new protocol's preparation and admission pass.
