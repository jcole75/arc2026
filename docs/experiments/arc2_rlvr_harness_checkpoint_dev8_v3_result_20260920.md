# Dense r16 checkpoint dev8 result

The matched task-disjoint dev8 screen completed generation for the frozen base
and checkpoints 4, 8, and 12 in one 3,057-second startup-through-cleanup clock.
Host-side scoring was recovered from immutable records after the launcher
omitted the scorer from its bundle. The omission happened after all generation
finished and did not affect model outputs.

| Arm | Exact/8 | Official top-2 points | Total tokens | Exact outputs/hour |
|---|---:|---:|---:|---:|
| Base | 3 | 3.0 | 571,275 | 3.53 |
| Checkpoint 4 | 3 | 3.0 | 594,999 | 3.53 |
| Checkpoint 8 | 3 | 3.0 | 556,174 | 3.53 |
| Checkpoint 12 | **4** | **4.0** | 567,139 | **4.71** |

Checkpoint 12 gained exact solves on `2697da3f` and `7b5033c1` relative to the
base, lost `0ca9ddb6`, and matched the base on the other five tasks. Thus its
net gain is one task, or 33% more exact outputs per shared charged hour, with
0.7% fewer total tokens. Checkpoints 4 and 8 tied the base.

This is a promising final-checkpoint trajectory, but eight tasks are too few
for a promotion claim: there are only three discordant base/checkpoint-12
tasks (two wins, one loss). It clears the preregistered gate for a longer RL
continuation because the mechanism is healthy, the final checkpoint improved
matched exact output and official points, and there was no material throughput
or token regression. It does not clear the frozen holdout or deployment gates.

Result SHA-256:
`f2093f40eaa6fd6cb4e7ebeffdef1458a6469cf759bfdd31cb876ab129e83a66`.
