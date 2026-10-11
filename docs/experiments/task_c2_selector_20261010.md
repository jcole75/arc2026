# Task C2: learned slot selector, 2026-10-10 (US Central)

Status: implementation and data capture complete; nested task CV next.

The deployment decision is based on out-of-fold eval120 second-guess pools.
A pure permutation of two distinct candidates preserves pass@2 exactly; a
learned ranker can improve pass@2 only when choosing two from a larger pool.
Keep all outputs, generators and replay seeds for the same task in one fold.
Gold is used for supervised training and held-out evaluation only, after
inference features have been computed. No task ID is an inference feature.

Pre-results gate: notebook promotion requires a positive paired task-bootstrap
95% lower bound on pass@2, consistent direction across three outer-fold seeds,
and representative measured NVARC candidates. Existing NVARC evidence covers
30 tasks / 50 outputs, not the full 120 tasks / 172 outputs, and is NVARC-93k,
not the current original4B production generator. Report this limitation even
if retrospective gains look positive. No notebook changes or pushes in C2.

Snapshot: `/media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/snapshot.json`.
SHA256 `e7910fc3c77540f4c76c205b92bbaf8fa64b32c9e1c0a6fe97d87382db366a5b`.
15 saved runs, 1,985 trace summaries. Two LoRA eval120 runs are excluded because
their generators were trained on evaluation traces; one future fp8-KV run had
no saved records. Captured data are frozen; no trace messages or gold were
transferred in the SSH snapshot.

Dataset: 2,236 pools, 120 tasks, 3,829 distinct candidate grids, 43 features.
Raw source occurrences: direct 2,305, follow-up 428, NVARC 1,274. Replay seeds
stay separate. Every scenario includes missing outputs in its denominator.
The disjoint holdout30/eval90 model-sampling panels form one eval120 reference.

Commands so far, from `/home/jcole75/arc2026` on `dev`:

```bash
findmnt -T /media/jcole75/8T -o TARGET,SOURCE,FSTYPE
python3 scripts/selector/collect.py --ssh ubuntu@192.222.56.189 --root /lambda/nfs/east-3/arc2026-drm/runs --out /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/snapshot.json
python3 scripts/selector/build_dataset.py --snapshot /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/snapshot.json --challenges data/arc-agi-2_evaluation_challenges.json --solutions data/arc-agi-2_evaluation_solutions.json --out /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/dataset.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest discover -s scripts/selector -p 'test_selector.py' -v
```

Storage is mounted at `/media/jcole75/8T` (`/dev/sdb2`, `fuseblk`). Capture and
training are CPU-only. No paid API, new cloud instance, GPU job, Kaggle push or
submission. No protected `arc3-*` path or reservation was touched. All model
weights and run outputs stay outside Git. Unrelated working-tree changes remain.
