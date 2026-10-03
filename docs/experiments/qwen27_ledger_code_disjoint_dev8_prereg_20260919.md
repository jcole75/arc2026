# Qwen-27B bounded-ledger to code, disjoint public dev8

## Hypothesis

The prior prompt-only no-thinking arm made valid concise code cheaply but never fit a complete training set. Native low-reasoning mode failed mechanically: all 60 responses exhausted the 4,096-token cap in analysis and emitted no code. A separate bounded visible ledger may supply enough relational induction without allowing reasoning to consume the code response.

## Frozen treatment

- Panel: the first eight tasks from a deterministic seed-20260919 shuffle after excluding the union of the prior public30 and public-dev15 task pools. The next eight are reserved and must not be scored or inspected during development.
- Stage 1: four no-thinking sampled ledgers per task, temperature 0.8, top-p 0.95, maximum 384 tokens. Each ledger records color roles, output constructor, shared invariant, one rejected alternative, and an implementation plan.
- Stage 2: one independent no-thinking code response per ledger, maximum 2,048 tokens, with the executable-only contract.
- Verification: all original training pairs, no D4 augmentation. Query solutions stay unopened until all ledgers and code are durable; query scoring is host-side only.
- Primary mechanism gate: at least one normalized candidate exactly fits every training pair, and code syntax/contract rates remain at least 85%.
- Stop rule: if no candidate fits a complete training set, reject this mechanism without more seeds, samples, repair, or confirmation use.
- Promotion: only after the primary gate, run the untouched reserved eight under the identical policy. Report correct outputs per charged hour and official task-averaged score separately.

This experiment changes the reasoning interface and the task panel. It is therefore a mechanism test, not a paired score comparison with the earlier dev15.
