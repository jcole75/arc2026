# R57 result: inline boards did not improve this comparison

R57 completed successfully at September24 04:23:57 UTC. Adding the complete
training pairs to the initial prompt scored **6/50**, versus **9/50** for the
explicitly reused R56 unmodified-base external-board control.

| Measure | External boards, reused R56 base | Inline boards, new R57 arm |
|---|---:|---:|
| Exact top1 and top2 outputs | 9/50 | 6/50 |
| Fully charged seconds | 3581.887746 | 3578.069684 |
| Correct outputs/hour | 9.04551 | 6.03677 |
| Actually attempted / returned | 50 / 50 | 50 / 50 |
| Solver-written output coverage | 29/50 | 30/50 |
| Training-verified coverage | 25/50 | 23/50 |
| Evaluator errors / deadline skips | 0 / 0 | 0 / 0 |

Inline gained four outputs, lost seven, and shared two solves with the control.
Native-tool and execution checks passed. All 30 initial task requests passed
the exact board-only presentation check. Initial system and tool-schema hashes
match. The arm differs only by the complete training-board fragment; the date,
instructions, tools, compaction, rescue, sampling, server and queue are fixed.
The original R56 trained/base date failure remains untouched; its independently
accepted base arm alone was reused here.

This is one sequential seed with a reused control, not an independent replication
or proof that external boards are universally better. It supports retaining
external presentation for the next bounded experiment. More solver files did
not translate to more verified or exact answers. These are evaluation results
on the repeatedly used public holdout30; no RL update occurred.

Raw evidence is at
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_prompt_boards_r57_20260924/work/compare/RESULT.json`.
Result SHA256: `ae7cb8e5891f756d3d137069a509c36dc500bc8b3a689db29cd3340bd6bfa104`.

The automatic R58 transition began about eight seconds after completion. Its
two-phase canary generated both training-verified solvers, but a checker rejected
scheduler metadata added after the first-answer snapshot. No holdout tasks ran
in R58. R59 preserves R58 and repairs only that audit; see
`arc2_second_answer_r59_20260924.md`.
