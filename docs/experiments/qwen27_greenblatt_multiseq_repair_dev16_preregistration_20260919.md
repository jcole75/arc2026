# Qwen-27B verifier-guided multisequence repair · dev16 preregistration

**Superseded before any response completed.** The user correctly rejected the
LOO training-pair holdout for the actual solver policy. The replacement below
shows the model every training pair and seals only the query outputs.

## Question

Can broad cheap program sampling plus verifier-grounded selection create
repairable candidates more efficiently than one direct-code sample followed by
one blind repair?

## Frozen panel and label boundary

- Use the 16-task task-disjoint dev LOO panel already frozen for the direct-code
  confirmation.
- Each generation prompt contains the remaining visible training pairs and one
  held-out training input. The held-out training output remains host-side until
  all generation and repair responses are durable.
- Real ARC query outputs are never opened or deployed.
- This panel's historical OpenCode outcomes are known, so this is an exploratory
  mechanism test rather than an independent score estimate.

## Search phase

- Qwen3.8-27B NVFP4/vLLM, no thinking.
- 4 sampled candidates per task in one request, temperature 0.8, top-p 0.95,
  maximum 4,096 tokens per candidate.
- 15 concurrent task requests, allowing up to 60 active sequences.
- Score every candidate on every original visible pair independently. Also
  score deterministic D4 geometric and color-role augmentations as a secondary
  robustness signal; original-pair exact count and pixel accuracy have priority
  so augmentation assumptions cannot reject an otherwise valid solver.

## Selection and repair

- Rank candidates within each task by: original exact-pair count, original mean
  pixel accuracy, original valid-output count, augmented exact rate, augmented
  mean pixel accuracy, then shorter code.
- Promote at most one candidate per task. A promoted candidate must be syntax
  and contract valid and produce at least one valid original visible output.
- Run one full-reasoning repair per promoted task. Give it the candidate source,
  all original visible expected/actual outputs and errors, and bounded augmented
  diagnostics. Ask for complete corrected `transform(grid)` source.
- Score repaired code in the unchanged pinned executor after all repair
  generation completes.

## Decision rule

Continue scaling only if multisequence search or full-reasoning repair produces
at least one new candidate that passes every visible pair, or materially raises
the held-out training solve-at-4/repair rate over the prior one-sample baseline.
Report wall time, tokens, valid candidates, visible fits, held-out fits, and
incremental repair yield.
