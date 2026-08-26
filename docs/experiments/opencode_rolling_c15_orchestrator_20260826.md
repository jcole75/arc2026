# Rolling c15 OpenCode experiment orchestrator

## Purpose

`scripts/orchestrate_opencode_experiment_queue.py` keeps one model endpoint at
a fixed global task concurrency while a queue of experiment arms drains.  Each
whole ARC task is executed by the existing label-free fallback runner with
`--concurrency 1`.  When a task ends, the orchestrator immediately admits the
next queued task, including a task from the next experiment arm once every job
from the current arm has been admitted.

This removes the long idle tail seen in fixed-size c15 experiments without
letting independent evaluators accidentally oversubscribe vLLM.  It does not
change the trusted evaluator, sandbox, challenge projection, or scoring path.

## Invariants

- The orchestrator is the sole owner of the global admission limit.
- Every child is one whole task; multi-test tasks remain atomic.
- Every experiment has a stable settings SHA-256 and every job has a stable
  full-command SHA-256.
- Managed output, scratch, task-selection, and concurrency flags cannot appear
  in an experiment's base command.
- State and manifests are atomically replaced. A changed plan or job set fails
  closed on resume.
- Completed jobs are reused only when both their command-bound manifest and
  structured `records.json` with `finished_unix` agree.
- SIGTERM is scoped to process groups started by this orchestrator; the vLLM
  server and unrelated evaluators are not signaled.
- Per-arm `aggregate.records.json` checkpoints preserve records for normal
  grouped dashboards while raw task logs and scratch trees remain separate.

## Plan format

The plan is label-free and ordered. Repeating the same task panel across arms
is allowed because the arm name is part of each unique job key.

```json
{
  "format_version": 1,
  "target_concurrency": 15,
  "experiments": [
    {
      "name": "pre24k_dev15",
      "task_ids": ["16b78196", "16de56c4"],
      "argv": [
        "/usr/bin/python3", "-u",
        "scripts/run_nvarc_opencode_fallback.py",
        "--challenges", "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json",
        "--nvarc-submission", "eval_out/holdout30-empty-nvarc.json",
        "--base-url", "http://127.0.0.1:8000",
        "--model-id", "qwen38-nvfp4",
        "--precommit-output-limit", "24576"
      ]
    }
  ]
}
```

The real production plan must include the complete frozen evaluator settings;
the shortened example only illustrates the schema. The orchestrator appends
`--allowed-task-ids`, `--concurrency 1`, and unique output/records/scratch
paths to every job.

## Launch and dashboard

```bash
PYTHONPATH=. /usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
  --plan eval_out/rolling-c15-plan.json \
  --output-root eval_out/rolling-c15 \
  --state eval_out/rolling-c15/orchestrator.state.json \
  --pid-file eval_out/rolling-c15/orchestrator.pid
```

For each arm, point `watch_arc_taskgroup_dashboard.py` at
`<output-root>/<arm>/aggregate.records.json`, the orchestrator PID file, the
frozen holdout challenges/solutions on the dashboard host, and the exact task
ID list. The live dashboard remains arm-specific even while jobs from adjacent
arms overlap on the same server.

## Comparison policy

Rolling admission improves utilization, but tasks from adjacent arms can be
contemporaneous during a tail. Report the arm/config hash and per-task start
and finish timestamps. Primary claims should use matched task panels and note
the server/arm overlap. If a factor materially changes request length or cache
pressure, confirm it with mirrored arm order on the other GH200 before treating
small score differences as causal.

Focused verification on 2026-08-26:

```text
PYTHONPATH=. python3 -m pytest -q src/tests/test_orchestrate_opencode_experiment_queue.py
4 passed
ruff check scripts/orchestrate_opencode_experiment_queue.py src/tests/test_orchestrate_opencode_experiment_queue.py
All checks passed
python3 -m py_compile scripts/orchestrate_opencode_experiment_queue.py src/tests/test_orchestrate_opencode_experiment_queue.py
exit 0
```
