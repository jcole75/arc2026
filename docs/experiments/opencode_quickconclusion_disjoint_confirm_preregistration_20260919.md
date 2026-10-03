# Quick-conclusion task-disjoint confirmation preregistration

## Frozen treatment

- Run the exact quick-conclusion treatment that won the matched exposed-panel pair.
- Keep the model, NVFP4/vLLM server, OpenCode tools, concurrency 15, rescue policy, `--stop-on-training-pass`, and 1,200-second startup-to-cutoff clock unchanged.
- Use a deterministic 30-task, 43-output public-evaluation panel disjoint from the exposed public30. Match its visible-test-count strata: 18 one-test tasks, 11 two-test tasks, and one three-test task. Query labels and historical outcomes are unavailable to generation and routing.

## Measures and first gate

Primary measures are host-scored correct outputs per charged hour and official task-averaged top-2 points. Also retain returned tasks, training-perfect candidates, errors, tokens, tool calls, and score-time curves.

The treatment passes the first absolute confirmation gate if it returns at least two tasks, produces at least two correct outputs, earns at least one official task point, and exceeds the exposed matched control's 2.99 correct outputs/hour. Passing this gate does not by itself identify the prompt effect because panel difficulty differs. A matched control on this same frozen panel is required before calling the treatment gain task-disjoint and reproducible.

## Decision

- If the absolute gate fails, reject broad promotion and inspect failures before spending on a matched control.
- If it passes, run the corresponding unmodified-prompt control on the identical panel and clock. Promote only if the treatment improves correct outputs/hour without a material official-score regression.
