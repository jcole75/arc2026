# Rescue mechanism field audit — 2026-09-15

The legacy record field `no_write_rescue_training_ok_immediate` is not an
immediate first-candidate result in the frozen rescue bundles. The evaluator
sets it only after any eligible `first_candidate_thinking_repair` stage and the
subsequent host execution. It therefore means that the source surviving the
whole rescue package passed training immediately before ordinary finalization.
It must not be used to claim that the first non-stub candidate passed.

The actual first-candidate evidence is
`stages[name=no_write_rescue].model_result.first_candidate_stop`, which records
`captured`, `source_sha256`, and `training_passed` before repair. The terminal
reporter now uses that nested receipt and the final-source hash. It retains the
legacy field in raw evidence but does not use it for mechanism classification.

Across the two sealed rescue-ON runs currently available:

- Seed 20260910: 4 tasks' first rescue candidate passed training (3/6 correct
  query outputs). Ten first candidates failed, were source-mutated by thinking
  repair, and then passed training (9/14 correct outputs). Two tasks completed
  without rescue (3/3 correct outputs).
- Seed 20260915: 4 tasks' first rescue candidate passed (3/7 correct outputs).
  Nine failed first candidates were source-mutated by repair and then passed
  (6/12 correct outputs). Four rescues ended without a training pass (0/5), and
  three tasks completed without rescue (1/4).

These are post-hoc realized-path counts, not task counterfactuals. They show that
repair was operational and that repaired sources produced most rescue-ON hits in
both runs. They do not by themselves prove that enabling repair raises expected
whole-run score because the earlier repair-disabled run followed a different
stochastic trajectory and shared serving changes task timing.
