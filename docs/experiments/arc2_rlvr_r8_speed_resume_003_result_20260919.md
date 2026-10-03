# Qwen3.8-27B OpenCode RLVR update-2 continuation — terminal result

The GH200 continuation completed after **2,168.13 seconds**. It resumed the
verified speed-policy adapter at update 2 and tested six fresh task groups with
a 4,096-token per-request output cap. It did **not** produce update 3, and no
trained policy was promoted.

| group | outcome |
|---:|---|
| 0 | invalid: incomplete/failed captured request |
| 1 | skipped: no useful reward contrast |
| 2 | invalid: incomplete/failed captured request |
| 3 | skipped: no useful reward contrast |
| 4 | skipped: no useful reward contrast |
| 5 | skipped: no useful reward contrast |

The output cap was enough for four valid groups, but all four had only negative
speed rewards and no exact-solve contrast within the four rollouts. Continuing
to sample the same way would be inefficient. The useful next gate is a fresh,
task-disjoint matched comparison of the existing update-2 policy against its
frozen base, followed by redesigned curriculum/reward collection only if the
adapter shows a real score-time benefit.

Local terminal evidence is in
`eval_out/arc2_rlvr_r8_speed_resume_003_20260919/`.

