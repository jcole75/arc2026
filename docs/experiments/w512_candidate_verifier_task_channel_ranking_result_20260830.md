# W512 task-channel ranking result

Status: **already frozen in the expanded policy gate; do not re-select**.

The seven channel formulas in
`docs/experiments/w512_candidate_verifier_expanded_task_channel_ranking_plan_20260830.json`
were ranked label-free and scored inside
`/media/jcole75/8T/arc2026-runs/w512_candidate_verifier_expanded_policy_gate_v1_20260830`.
They are not a new GPU experiment.

| Formula | Dev15 | Confirm15 | Full30 | Exact | Hits |
|---|---:|---:|---:|---:|---:|
| `seed43_input_accuracy_mean` (promoted) | 9.833 | 10.333 | 20.167 | 17 | 33 |
| `channel_seed_vote_input_accuracy_all` | 8.833 | 11.333 | 20.167 | 18 | 33 |
| `channel_task_mean_input_accuracy_all` | 8.833 | 10.333 | 19.167 | 17 | 31 |
| `channel_task_worst_input_accuracy_all` | 8.833 | 10.333 | 19.167 | 17 | 31 |

The frozen selection rule used **dev15 only**. Channel seed-vote lost one development point and therefore cannot replace seed-43, even though it later gained one confirm15 point and one extra exact task. That confirm number is not a promotion argument.

Remaining bank-oracle gap after the promoted policy: **+2.0 official points, 4 exact tasks, 4 query hits**. Those four exact tasks are ranking leftovers. The nine tasks with **no correct candidate in the bank** are the generator target:

`3dc255db`, `4c416de3`, `9bbf930d`, `abc82100`, `b6f77b65`, `c7f57c3e`, `d35bdbdc`, `e12f9a14`, `f560132c`.
