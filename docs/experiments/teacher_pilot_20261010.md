# C5 Codex teacher pilot — 2026-10-10

Status: selected; generation and host grading pending. All timestamps are US Central.

The pilot uses the existing ChatGPT Codex login, no paid APIs, no GPU jobs, no cloud
instances, and no Kaggle operations. Work is on `dev`; unrelated edits are preserved.
GH200 access is read-only and limited to the named ARC-2 trace run; no schedule,
reservation, service, container, or ARC-3 path is modified.

## Frozen selection

Source: `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/rft_traces_arc2train_xhigh_a1_gh200_20261005`.
Host comparison reproduced **893 correct / 1,076 first-output attempts**, leaving
**183 wrong outputs in 173 tasks**. Rank failed tasks by ascending SHA256 of canonical
`{"seed":20261010,"task":task_id}` and select the first **50 tasks / 56 test outputs**.
No teacher-result or difficulty filtering occurs. Evaluation task IDs are excluded;
evaluation solutions are never opened.

Frozen panel file SHA256: `64a63bf6aea6a5c341cf8157fde97201f82de9746246e47b71fbd39dac85a2b9`.
Full failed-ID-list SHA256: `a05d5003cec5d54b4cec87c57af8fd050bd266377aa6d6dac39583e594dfe3a7`.
Task IDs and individual dataset, task, solution, source-record, prediction, and trace
hashes are recorded in the external manifest, not stored as training outputs in git.

## Protocol

`scripts/teacher/` separates read-only failure selection, label-free generation,
training-only repair, and final host grading. The teacher uses gpt-6.1-sol/low,
the promptopt efficient paragraph, spaced JSON, and chained further test inputs.
Each target has a standalone rule explanation, general Python `transform(grid)`,
and predicted test grids. At most one repair is allowed, using only demonstration
execution errors; no gold test labels or original student attempts reach the teacher.

The host runs candidate Python in Bubblewrap without the repository, home, data,
or network. It independently checks every demonstration and the training-split
test labels after generation is frozen. Program/grid consistency, deterministic
execution, input immutability, explanation independence, no tool events, and complete
usage are additional acceptance requirements. All turns, including repairs and
rejections, contribute to the reported token cost. Full expansion requires at least
20 verified targets out of the frozen 50.

## Commands and preflight

```bash
git status --short --branch
TZ=America/Chicago date -Is
findmnt -T /media/jcole75/8T/arc2026-runs
codex --version
codex login status
bwrap --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --proc /proc --dev /dev --unshare-all --die-with-parent /usr/bin/python3 -I -c 'print("sandbox_ok")'
mkdir -p /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 --snapshot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/host/source_snapshot.json
python3 -m py_compile scripts/teacher/*.py
python3 scripts/teacher/test_teacher.py
```

At 21:27:58 CT, the authorized external write probe succeeded and the actual 8T
mount was writable. The sandbox's initial read-only mount view was not a storage
failure. Codex CLI is **0.162.1**, authenticated using ChatGPT. The Bubblewrap smoke
check printed `sandbox_ok`; the isolated identity-program training check passed.

The first preparation halted because `b9630600` has an absent failed-output trace
file. Selection was retained and retried from the same saved snapshot; missing trace
hashes are now explicitly null, with exact source-record and prediction hashes as
failure evidence. No remote trace was changed or recreated.

## Results and recommendation

Pending completion of all 50 teacher candidates and separate host grading.
