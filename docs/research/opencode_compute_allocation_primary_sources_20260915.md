# Compute allocation for OpenCode ARC: primary-source review

Date: 2026-09-15

## Question

What should the scheduler predict when the objective is new official top-2 correct ARC outputs per startup-through-cleanup hour, and which intervention is small enough to test without changing the active frozen solver?

## Relevant evidence

1. Snell et al., [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314), report that the best test-time strategy varies with prompt difficulty. Their compute-optimal allocation used a base-model notion of difficulty and achieved roughly 2–4x better efficiency than uniform test-time scaling in their setting. They also report little benefit from extra test-time compute on the hardest questions. This supports input-dependent allocation but does not establish that ARC grid size is a useful difficulty measure.

2. Zhai et al., [Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization](https://arxiv.org/abs/2604.14853), formalize allocation as maximizing expected accuracy under a compute constraint. Their Solve-then-Learn method first derives per-item oracle budgets and then trains a cheap classifier. The empirical allocation has an inverted-U shape: easy and intractable items receive little compute, while the responsive middle receives more. Their reported 91–99% oracle-action imitation and up to 12.8% relative MATH improvement are from math/reasoning benchmarks, not ARC or tool-using code agents.

3. Zuo and Zhu, [Strategic Scaling of Test-Time Compute: A Bandit Learning Approach](https://arxiv.org/abs/2506.12721), explicitly treat each query as an arm and allocate sequential compute to maximize the number answered correctly under a fixed budget. They report gains on MATH, AIME and LiveCodeBench. The relevant idea is online estimation of marginal return, but their benchmark verification and repeated-sampling setup do not transfer directly to ARC: our query labels cannot be exposed, and a training-pair pass is not a query-correctness reward.

4. Google Research's official [Budget-Aware Tool-Use](https://github.com/google-research/budget-aware-agent) implementation gives an agent its remaining tool budget and chooses whether to continue a lead or pivot. It records complete trajectories, tokens and budget usage. Its evaluation uses answer judging and candidate selection that are unavailable label-safely during ARC inference. Repeatedly injecting a budget tracker would also add prompt tokens to our already long agent context, so it is a secondary intervention rather than the first scheduler test.

5. The official [Plan-and-Budget](https://github.com/junhongmit/P-and-B) implementation is training-free and allocates local reasoning budgets after structured decomposition. It is useful evidence that global uniform budgets are not the only option. Its decomposition call and reasoning-task assumptions create additional charged work and do not supply a verified ARC-specific allocation signal.

## Decision for this harness

The target is **expected marginal new correct outputs per incremental charged second**, not generic difficulty, completion probability, training-pass probability, or expected final score in isolation. A task can be easy and already saturated, hard and intractable, or intermediate and responsive. “Spend more on the hardest” and “run the smallest first” are therefore both unsupported shortcuts.

The next scheduling experiment remains the GPT-6 Pro recommendation: after the solver baseline freezes, compare challenge order with an outcome-independent seeded random order in two counterbalanced pairs. This establishes how sensitive observed score/time is to position and censoring before fitting a selector. The new explicit-order manifest route provides this mechanism without using scores or query outputs.

After random-order sensitivity is measured, collect early progress signals in **shadow mode** only. Candidate signals are source-write timing, source-hash changes, training-verifier state, completed model/tool steps, generated tokens and elapsed charged time. They must not change the run while being collected. Offline labels may be host-scored final new outputs and incremental outcomes under separately randomized additional-compute actions. A learned policy is considered only after approximately 150–200 distinct development tasks across at least two randomized exposures, followed by task-disjoint validation as required by the Pro review.

The smallest later falsifiable test is a fixed two-action policy (continue versus release at a preregistered observed checkpoint) learned on task-disjoint development data and compared prospectively against identical random/challenge admission under the same full clock. It must retain every task/output in the denominator and charge screening, cancellation, cleanup and replacement admission. Do not use current public-panel query outcomes, task IDs, prior task-specific success, or live host scores as features.

## Rejected immediate changes

- Do not add an in-context budget reminder to every model step before measuring an outer, zero-prompt-cost scheduler. It would confound agent behavior with token/prefix cost.
- Do not promote visible-size SJF; three paired seeds showed no reliable final-rate gain.
- Do not train on a single repeated 30-task panel. It cannot satisfy task-disjoint validation and would encourage task-identity memorization.
- Do not infer a timeout from censored historical tails alone. Additional compute value needs randomized exposure or action data.
