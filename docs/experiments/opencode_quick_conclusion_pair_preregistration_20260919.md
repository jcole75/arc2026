# OpenCode quick-conclusion executable-stage pair

## Question

Does a short urgency instruction improve verified ARC outputs per charged hour when added to the established iterative OpenCode policy, without replacing its useful system prompt or enabling native low reasoning?

## Frozen comparison

- Control then treatment, 1,200 startup-to-cleanup seconds each.
- Same exposed public30/43 multi-test-first panel, seed 20260918, Qwen3.8-27B NVFP4/vLLM, concurrency 15, 65K root context, tools, RLM context, training verifier, rescue policy, and task order.
- The sole treatment change is a 39-word executable-stage addendum telling the model to commit quickly, write a rough solver early, test every training pair, reject contradicted rules, and avoid enumerating alternatives unless the solver fails.
- Query outputs and scores are absent from the remote bundles and model prompts. Host scoring occurs after durable generation.

## Decision

Primary metric: correct top-2 outputs per startup-to-cleanup hour at the 1,200-second cutoff. Also report official task-averaged points, returned tasks, time to first solver mutation, time to first training-perfect solver, tokens, and failure modes.

Promote only if treatment exceeds control by at least one correct output and does not reduce returned-task count or official points. A single exposed-panel pair is a mechanism screen; any promotion still requires a separate replication or task-disjoint confirmation. If the treatment loses or ties on correct outputs, reject this wording rather than tuning it on the same panel.
