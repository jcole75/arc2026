# C5b teacher expansion — 2026-10-10

Status: generation running; host grading pending. All times are US Central.
The existing C5 pilot remains frozen at **44 / 50 verified targets**. C5b selects
the remaining **112 / 162 eligible completed-response training failures**, in the
same seed-20261010 SHA-256 order: **346 demonstration pairs / 134 test inputs**.
The remaining ordered ID hash is
`98dea1b2bae65f409ca877361325bbc6fcfc47f5b592c252654e778ad888760b`.
Every selected source trace exists. The 120 evaluation IDs remain entirely excluded;
their solutions are never opened. No model training is part of this task.

Output directory:
`/media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112/`.
The merged C1 delivery will be under the parent run directory. Generated targets,
model responses, session files, and run receipts stay outside git.

## Protocol

Teacher settings match C5: existing ChatGPT login, Codex CLI 0.162.1,
gpt-6.1-sol at low effort, efficient prompt, tool-free JSON responses, separate
empty working directories, and Bubblewrap host execution. Incremental paid API
spend is $0 and GPU time is 0 seconds. The saved pilot source snapshot supplies
eligibility; this expansion needs no remote generation or GPU job.

At most **two retries per task** share one budget across demonstration failures,
format/static-integrity failures, and label-free disagreement between the program
and its directly generated test grids. Feedback uses demonstration labels or
agreement with the candidate's own program only. It never includes test answer
labels, student reasoning, or student predictions. Multi-input tasks retain chain
turns. All candidates are sealed before host test grading; a grading-start receipt
blocks all further generation even if grading fails. The pilot is never retried.

The merge must independently check cohort coverage, source/dataset hashes, eval120
exclusion, standalone messages, program execution, acceptance checks, cumulative
token accounting, and canonical SHA-256 for each verified row. C1 must still run
its own adapter and task-disjoint training checks.

## Commands and checks

Executed from `/home/jcole75/arc2026`, branch `dev`:

```bash
git status --short --branch
git log -6 --oneline
git diff --cached --stat
TZ=America/Chicago date -Is
findmnt -T /media/jcole75/8T/arc2026-runs
df -h / /media/jcole75/8T
codex --version
codex login status
bwrap --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --proc /proc --dev /dev --unshare-all --die-with-parent /usr/bin/python3 -I -c 'print("sandbox_ok")'
mkdir -p /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112
python3 scripts/teacher/test_teacher.py
python3 -m py_compile scripts/teacher/*.py
git diff --check -- scripts/teacher
```

The restricted sandbox showed the 8T mount as read-only. The authorized external
write preflight saw the actual read-write mount and successfully wrote/removed
`.c5b_write_probe` in the expansion directory. Pilot completion hashes and current
dataset hashes were checked with `verified_pilot`, `file_hash`, and `select` from
`scripts/teacher/`. The pilot is the exact first 50 tasks of the 162-task ranking.
No eligibility changes were made. Ten focused contract tests passed, including
the full complement selection and the shared retry budget without test labels.

Selection froze at **22:17:40 CT** and generation started at **22:17:42 CT**.
The frozen panel file SHA-256 is
`bfa0d97e5655858d07a5c9070b036d36cbbebaddae7a134293bd5b4fc469beda`.
Executed preparation and generation commands:

```bash
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112 --snapshot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50/host/source_snapshot.json --pilot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --count 112
python3 scripts/teacher/generate.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112 --concurrency 6 --max-repairs 2 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/expand112/generation.log 2>&1
python3 scripts/teacher/test_merge.py
```

Four additional merge contract tests passed. A read-only rehearsal of
`merge.audit_cohort(pilot50)` independently accepted the original 44 targets again;
`merge.audit_cost_ledger([pilot50])` matched all 54 final session receipts to the
65-turn ledger, reproducing 112,194 generated tokens including preparation. The
remaining operational commands/results will be recorded as they complete.
No question requiring more than one GPU-hour arose.

Scoped implementation commit: `62e478db` (selection gate / label-free retries).
