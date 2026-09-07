# Qwen3.8 verified-public DPO mutation corpus

Status: prepared, not trained.

The natural OpenCode record pool contained 79 independently exact public ARC-2
programs and five executable-wrong programs, but the exact and wrong task sets
were disjoint. It therefore could not support same-task correctness
preferences. Seven tasks supplied only a shorter-exact-over-longer-exact pair.

A deterministic, host-verified mutation pass generated single-AST-edit
negatives from the shortest exact program for each public task. It used only
the ARC-2 public training split; the evaluation holdout was fail-closed and no
evaluation labels were opened.

## Result

- 72 public tasks had an exact source program.
- 1,267 deterministic mutations were canonical and independently executed.
- 652 were executable but wrong.
- 5 mutations remained exact on every visible training pair but failed a public
  test pair.
- 65 tasks now have a same-task exact-over-wrong preference pair.
- 3 selected pairs are exact-over-train-exact-test-wrong.
- 62 selected pairs are exact-over-executable-wrong.

The corpus is at
`work/preference_corpora/qwen38_verified_public_dpo_mutation_v1_20260901`.
Its receipt and `SHA256SUMS` bind the public task files, forbidden holdout,
classified source pool, and builder.

## Interpretation

This is now large enough for a very small DPO mechanism gate, unlike the prior
seven-pair brevity-only corpus. It is still synthetic diagnostic preference
data rather than natural model-rollout data. A promotion experiment must keep a
frozen no-DPO control, use a disjoint public validation panel for selection,
and then require additive official task-macro coverage on a label-safe ARC-2
development panel. It must not displace the submission-critical progressive
reveal and SJF work before showing a reproducible gain.
