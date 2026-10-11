# C5 training-only teacher pilot

Run from the `dev` checkout. Artifacts belong outside git on the mounted 8T volume.
The existing ChatGPT login supplies Codex; API-key auth is refused. No GPU is used.

```bash
python3 scripts/teacher/test_teacher.py
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
python3 scripts/teacher/generate.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 --concurrency 6 --max-repairs 1
python3 scripts/teacher/grade.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
python3 scripts/teacher/audit.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
```

`prepare.py` reads only the specified GH200 run over SSH. It compares completed first-output
predictions with **training** solutions, excludes transport errors, ranks failed tasks by a fixed seeded hash,
and freezes 50 tasks. It opens evaluation challenges only to exclude their task IDs;
it never opens evaluation solutions. Record, prediction, and available trace hashes
document each source failure; absent trace files are recorded explicitly.
`--snapshot` reuses the read-only source snapshot.

`generate.py` reads only `panel.json`: demonstrations plus unlabeled test inputs.
It uses gpt-6.1-sol/low, the promptopt `efficient` paragraph, spaced JSON grids,
an explanation and `transform(grid)` contract, and chained follow-ups for further
inputs. Tools, apps, and user configuration are disabled. A local isolated Codex home
links to the user's local login, with no credential transfer to SSH. At most one
training-only repair turn is permitted by default; no gold test feedback is returned.
Raw prompts, events, final replies, and usage are preserved for every turn.
CLI 0.162 usage counters are cumulative within a thread. Host costs take differences
across resumed turns, retaining raw counters and including all internal model requests
in the first turn. Reasoning tokens are included in output tokens.
`--reuse-from` can carry hash-sealed ungraded candidates into a corrected source
cohort when task and prompt premises match exactly. `grade.py --preparatory-out`
includes all earlier calls in end-to-end cost and deduplicates reused turns.

`grade.py` runs only after all 50 candidates are frozen, verifies their hashes, and
executes candidate programs in a network-isolated Bubblewrap sandbox. The sandbox
sees Python and the trusted worker only, with CPU/memory/time limits. Acceptance
requires every training pair, every training-split test output, agreement between
the program and the teacher's predicted grids, input immutability, determinism, a
standalone explanation, complete usage, and zero tool events. Generation is refused
after host grading has exposed labels. No post-grading repair or selection is allowed.
At export, a fixed ARC-palette rule corrects a color name only when its explicit
numeric color contradicts it. Raw teacher text and every normalization edit are kept;
this uses no task data or held-out labels and never changes programs or grids.

Artifacts:

- `manifest.json`, `summary.json`: provenance, task IDs, hashes, per-task checks,
  all-turn token costs, yield, and the `>=20/50` expansion gate.
- `audited_targets.jsonl`: all 50 attempts with separate pass/fail checks.
- `verified_targets.jsonl`: only accepted standalone explanation/program/grid targets.
- `panel.json`, `candidates/`, `turns/`, `GENERATION_COMPLETE.json`: frozen generation evidence.
- `host/`: source failure snapshot, selected training solutions, excluded eval IDs,
  full failed-task IDs, and host-only grading records.

The generated `messages` contain only task premises and the final standalone target,
not repair exchanges or student traces. `audit.py` checks 20 verified targets against
hash-matched original student prompt premises over read-only SSH, exporting no wrong
student answer or reasoning. C1 must choose its training representation and run its
own adapter and task-disjoint checks. No SFT
or full failed-set expansion is launched by these pilot scripts. They report
expansion eligibility and preserve the frozen 50-task artifacts.
