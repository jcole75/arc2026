# Adaptive compute allocation: primary-source review and smallest ARC test

Date: 2026-09-15

## Primary evidence

Zhai et al., [Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization](https://arxiv.org/abs/2604.14853), formulate finite-budget inference as choosing a per-instance action that maximizes expected accuracy subject to average cost. Their Solve-then-Learn method first derives a Lagrangian oracle action from observed accuracy/cost, then trains a lightweight classifier on cheap input features to imitate it. They report up to 12.8% relative MATH accuracy improvement over uniform and heuristic allocation under a matched budget. Their evidence is on MATH/GSM8K and different models, so it establishes a method to test rather than an ARC gain.

Snell et al., [Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](https://openreview.net/forum?id=4FWAwZtd2n), find that the useful test-time strategy depends on model-specific problem difficulty. Their oracle difficulty uses many verified samples; their deployable approximation averages learned-verifier scores and incurs a cost that their headline analysis does not charge. The applicable lesson is to price a screening signal and compare it with a cheap baseline, not to assume verbalized difficulty is useful.

Sim, [When to Ponder: Adaptive Compute Allocation for Code Generation via Test-Time Training](https://arxiv.org/abs/2601.00894), gates TTT updates using self-supervised reconstruction loss and reports 82-89% oracle recovery on small GPT-2 code-language models. Our current Qwen OpenCode solver has no equivalent TTT reconstruction layer, and teacher-forced code perplexity is not verified ARC solve probability. This is not a justified harness intervention now.

## Measured local bottleneck

Our competition objective is correct ARC query outputs per startup-through-cleanup hour. The active rescue OFF/ON pair directly tests one existing allocation decision: whether continuing a no-write trajectory is worth the slot time it consumes. Historical visible-size scheduling did not establish a reliable three-seed gain, so grid size alone remains a baseline rather than a promoted selector.

## Smallest falsifiable selection study

1. Build an exposed-development table with one row per task and sampling seed from already sealed public30 runs. Inputs must be inference-visible and cheap: grid dimensions/cell counts, color/object summaries, training-pair count, output-size change, and training-only online progress such as time to first source mutation, verifier pass/fail, repeated-observation count and whether a valid candidate exists. Query labels stay in the retrospective host scorer.
2. Define actions that correspond to deployable policies: admit now versus defer, and after a fixed progress checkpoint continue versus release the slot. Utility is new correct top-2 outputs minus a Lagrange price times charged seconds. Do not label censored work as incorrect without an explicit censoring model.
3. Split by task ID, never by repeated run row, so the same ARC task cannot occur in train and validation. Compare against frozen challenge order, visible-size order and a random order. Charge feature extraction and any screening call.
4. Feasibility gate: reject before GPU inference unless the learned policy improves task-disjoint held-out correct-output utility over every cheap baseline across multiple seed groupings, and the gain survives removal of the single largest task contribution.
5. If it passes, freeze one prospective 30-task, concurrency-15 continuous-admission pair. Use the same full charged clock and preserve every task in the denominator. Only this prospective run can establish scheduling benefit.

## Decision

Pursue the Solve-then-Learn framing as an offline feasibility analysis after the rescue pair seals. Do not add PonderTTT or a verbal difficulty-screening model now. The rescue result should first tell us whether a simple progress-state action has enough utility variance to learn; if rescue OFF dominates, the next selector target is early slot release for no-write trajectories. If rescue ON dominates, model rescue eligibility and duration rather than removing it globally.
