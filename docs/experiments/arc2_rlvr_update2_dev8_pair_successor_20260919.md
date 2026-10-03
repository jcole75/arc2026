# Qwen-27B RLVR update-2 matched evaluation successor

## Active decision run

The active GH200 run compares the frozen Qwen3.8-27B base policy with the
two-update RLVR LoRA on the same task-disjoint ARC-2 development panel.  Both
arms share one BF16 vLLM process, use the same sampling seed, receive no query
labels during generation, and are scored only after both arms stop.

The first panel is the preregistered eight-task set
`136b0064, 3ac3eb23, cb227835, b91ae062, fea12743, 7b5033c1, 0ca9ddb6,
2697da3f` (eight test outputs).  Its generation budget is 3,600 seconds per
arm, with two concurrent tasks per arm.

## Gate

Do not promote the adapter from training reward or training-pair verification.
After terminal host scoring, start the independent replication only if all of
the following hold:

1. Both arms have terminal artifacts and valid full-denominator host scores.
2. The update-2 arm has strictly more correct top-2 test outputs than base.
3. The update-2 arm has no lower task-macro top-2 score than base.
4. The update-2 arm has strictly higher correct top-2 outputs per charged arm
   hour.  Startup is shared and is reported separately; the comparison must
   also show the shared startup-to-cleanup clock.
5. There is no model-routing, adapter-loading, verifier, or query-label leak.

If any condition fails, freeze update-2 as unpromoted.  The next GH200 use is
the prepared task-disjoint first-candidate thinking-repair pair described
below, rather than more RLVR sampling.

## Positive-gate replication

The independent replication uses seed `20260920`, sampling seed
`2026092001`, and the following disjoint tasks selected without reading query
answers:

`22eb0ac0, d37a1ef5, 7c8af763, 252143c9, ac605cbb, 810b9b61, 32e9702f,
281123b4`

It has eight test outputs and canonical compact challenge SHA-256
`79f4a1801dbcb4bda80636bcf9adbce368d433932a2187d333eccb3fcbed84f5`.
All other settings match the active pair.  The runnable launcher is
`scripts/launch_gh200_rlvr_update2_dev8_replication_20260919.sh`.

Promotion requires positive pooled correct-output and correct-output/hour
deltas across both independent panels.  Report each panel separately; do not
hide a negative replicate behind the pooled value.

## Negative-gate successor

The candidate-bound verifier-receipt replication is no longer pending.  Its
recovered seed-20260920 artifacts scored **6/49 outputs in both arms** at the
same one-hour budget.  The treatment returned three more tasks but changed
neither correct outputs nor task-macro score, so its preregistered falsifier
triggered.  Do not spend a third run on that mechanism.  Evidence is in
`opencode_c15_first_candidate_receipt_replication_seed20_result_20260919.md`.

The prepared replacement isolates first-candidate thinking repair on every
official-manifest development task untouched by the active and positive-gate
RLVR panels.  This gives **16 tasks / 17 test outputs**, including the sole
remaining two-output task.  Both arms use Qwen3.8-27B NVFP4/vLLM, c15,
challenge order, seed 20260921, 65k root context, full no-write rescue, and a
3,600-second cold-start-inclusive arm budget.  Repair ON runs first; repair OFF
follows from an independently restarted model server.  The only policy bit is
`disable_first_candidate_thinking_repair`.

The immutable local/remote preparation receipt is
`opencode_first_candidate_repair_dev16_pair_preparation_20260919.json`.  The
validated launcher is
`scripts/launch_gh200_first_candidate_repair_dev16_pair_20260919.sh`.
Generation bundles contain actor inputs only; query labels remain host-side
until both arms terminate.  Promote repair only if it produces strictly more
correct top-2 outputs per charged hour, no lower task-macro top-2 score, and no
protocol or routing failure.  Report this fresh panel separately from the
strong but exposed public30 rescue evidence.
