# Qwen-27B full-training Greenblatt-style search and repair · dev16

## Question

Can broad cheap program sampling, executable verification, augmentation-based
robustness ranking, and one concentrated reasoning repair produce accurate ARC
programs efficiently?

## Frozen panel and label boundary

- Sixteen development tasks, 17 query outputs, using the same task IDs as the
  earlier dev16 comparison.
- The model sees **every official training input/output pair** plus the real
  query input. There is no artificial training-pair holdout.
- Query outputs are absent from all prompts and remote artifacts. They are
  opened host-side only after all search responses are durable, and again only
  after all repair responses are durable.
- AST restrictions, isolated execution, time/memory limits, and rejection of
  file/network access or whole-example lookup tables remain in force.

## Search phase

- Qwen3.8-27B NVFP4/vLLM, no thinking.
- Four sampled programs per task in one request, temperature 0.8, top-p 0.95,
  maximum 4,096 tokens per program.
- Fifteen concurrent task requests, allowing up to 60 active sequences.
- Every candidate is scored on every original training pair. Seven non-identity
  D4 transforms of each training pair provide a secondary robustness signal;
  they cannot outrank original-pair correctness.

## Selection and repair

- Rank within task by original exact-pair count, original mean pixel accuracy,
  original valid-output count, augmented exact count, augmented mean pixel
  accuracy, then shorter source.
- Promote at most one syntax/contract-valid candidate per task that produces at
  least one valid original training output.
- If the selected program already passes every original training pair, retain
  it without repair. Otherwise run one full-reasoning repair with the source,
  all original expected/actual outputs and errors, and bounded augmented
  near-miss diagnostics.

## Decision rule

Primary mechanism endpoint: query outputs solved by the combined policy (retain
verified sampled program, otherwise use reasoning repair), with all 17 outputs
in the denominator. Report original-training fit at k=1..4, query solve at
k=1..4, repair yield, tokens, and startup-to-cleanup time. Continue scaling only
if sampling or repair adds verified query solves at a competitive marginal
cost. This is exposed development evidence.


### Pre-repair amendment
Removed unconditional D4 near-miss targets from the repair prompt before repair generation. Original training diagnostics alone are authoritative. Selection D4 tie-breaks remain unchanged and need sensitivity review. Exact repair prompts are retained in generation_plan.json. See run REPAIR_PROMPT_AMENDMENT.md and SEARCH_AUDIT.json.
