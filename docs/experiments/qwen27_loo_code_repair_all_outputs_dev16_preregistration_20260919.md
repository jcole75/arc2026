# Qwen-27B fast code repair with all visible outputs · dev16 preregistration

## Question

Can a single no-thinking replacement-code pass become a useful cheap promotion
gate when it sees the candidate solver's result on **every** visible training
input, rather than an abort-on-first-error receipt?

## Frozen inputs

- Panel and first-pass candidates: the 16-task task-disjoint dev confirmation in
  `qwen27_loo_code_screen_dev16_confirmation_20260919_v1`.
- Repair set: the 15 candidates that did not pass every visible training pair.
- Every visible training input is executed in a fresh child process. A failure
  on one pair cannot suppress later pairs.
- Feedback contains the visible expected output, bounded raw actual output when
  available, normalized grid, execution/validation error, shape match, matched
  pixels, and pixel accuracy for each pair.
- The held-out training output is not sent to the model and is opened only after
  all generation completes.

## Treatment

- Model: Qwen3.8-27B NVFP4 through the frozen vLLM server.
- One sample per failed first-pass candidate, no thinking, seed 20260920.
- Concurrency 15, maximum 4096 completion tokens.
- Prompt asks only for complete corrected `transform(grid)` Python source.
- Authoritative scoring uses the unchanged pinned executor; diagnostic
  NumPy-scalar normalization is feedback only.

## Decision rule

Keep this repair mechanism only if at least one repaired candidate passes a
visible training pair. Treat held-out success and association with historical
OpenCode solves as exploratory because this dev panel has known outcomes.

