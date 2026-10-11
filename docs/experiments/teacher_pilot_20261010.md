# C5 Codex teacher pilot — 2026-10-10

Status: final source cohort frozen; teacher generation running; host grading pending.
All timestamps are US Central.

The pilot uses the existing ChatGPT Codex login, no paid APIs, no GPU jobs, no cloud
instances, and no Kaggle operations. Work is on `dev`; unrelated edits are preserved.
GH200 access is read-only and limited to the named ARC-2 trace run; no schedule,
reservation, service, container, or ARC-3 path is modified.

## Frozen selection

Source: `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/rft_traces_arc2train_xhigh_a1_gh200_20261005`.
Host comparison reproduced **893 correct / 1,076 first-output attempts**, leaving
**183 unsuccessful outputs in 173 tasks**. Of these, **12 outputs in 11 tasks** are
HTTP 400 transport errors. The final cohort uses only completed model responses:
**893 correct / 1,064 completed outputs**, **171 wrong outputs in 162 tasks**.
Rank eligible failed tasks by ascending SHA256 of canonical
`{"seed":20261010,"task":task_id}` and select the first **50 tasks / 55 test outputs**.
No teacher-result or difficulty filtering occurs. Evaluation task IDs are excluded;
evaluation solutions are never opened.

Final frozen panel file SHA256: `c30da7798d63f0ab59f7dfd90d43b5f272157fed89aa99f4f9c472412ad622c9`.
Completed-failure ID-list SHA256: `3f4118c96e625c8e53ba739bddb00de388b067f304159a7553c124a2c8dea08b`.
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
python3 scripts/teacher/generate.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 --concurrency 6 --max-repairs 1 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/generation.log 2>&1
python3 scripts/teacher/prepare.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --snapshot /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/host/source_snapshot.json
python3 scripts/teacher/generate.py --out /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50 --reuse-from /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010 --concurrency 6 --max-repairs 1 > /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/pilot50/generation.log 2>&1
```

At 21:27:58 CT, the authorized external write probe succeeded and the actual 8T
mount was writable. The sandbox's initial read-only mount view was not a storage
failure. Codex CLI is **0.162.1**, authenticated using ChatGPT. The Bubblewrap smoke
check printed `sandbox_ok`; the isolated identity-program training check passed.

The first preparation halted because `b9630600` has an absent failed-output trace
file. A saved-snapshot retry retained the initial **50-task / 56-output** cohort and
explicitly marked **5 missing trace files in 4 selected tasks**. Inspection showed all
5 were HTTP 400 errors with zero model execution time. Before any gold host grading,
the selection rule was corrected to exclude transport errors. The final cohort
reuses **46 identical, ungraded candidates** and adds **4 replacements** in the same
seeded hash order. All preparatory calls are preserved and included in cost accounting.
The original panel SHA256 remains
`64a63bf6aea6a5c341cf8157fde97201f82de9746246e47b71fbd39dac85a2b9`;
its all-failure ID-list SHA256 is
`a05d5003cec5d54b4cec87c57af8fd050bd266377aa6d6dac39583e594dfe3a7`.
No teacher result or gold score influenced replacement selection. No remote trace was
changed or recreated. Final artifacts are under the requested root's `pilot50/` directory.

The initial staged C5 files were captured by a concurrent shared-checkout commit,
`b706550e` (the C2 documentation commit), before the C5 commit command ran. No unrelated
change was reverted. Follow-up C5 commits use explicit paths with `git commit --only`.

The first 20 final-cohort explanation/program pairs were reviewed before gold
grading for prior-attempt references, missing task premises, truncation, and full-grid
lookup tables. The remaining available explanations were also read, and an AST scan
found no literal grids in those programs. One explanation, `6d1d5c90`, calls color 6
gray. Export applies the fixed ARC palette to replace `gray cells (6)` with `magenta
cells (6)`, recording both strings and preserving the raw teacher candidate. This
does not depend on training or test labels and changes neither code nor predicted
grids. The palette-normalization regression brings the focused suite to **6 passing
tests**; syntax compilation and whitespace checks also passed.

## Results and recommendation

Pending completion of all 50 teacher candidates and separate host grading.
