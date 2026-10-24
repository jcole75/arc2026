# Codex task (read-only advice): harness variants that halve reasoning tokens on ARC-AGI-2 without losing solves

No code changes, no commits, no spending. Answer in your final message only.

Setup: Qwen3.8 reasoning models (Flash-Next MoE and a dense 27B) solving ARC-AGI-2 puzzles with one long chain of
thought (reasoning_effort xhigh, up to 65–80k tokens; median ~50k on the puzzles it gets right). The client
(`scripts/direct_arm.py`) sends one chat request per test output, using a prompt template
(`scripts/arcprize_system_prompt.txt`: training examples as JSON grids, the test input, "Your response:"), and parses
the grid from the answer. Knobs available per variant: the template text (with {training_examples} and {test_input}),
`--grid-format json|digits`, `--effort low|medium|high|xhigh`, the token cap, sampling temperature, and an extra
instruction block. Round 1 (running now) tests 13 variants: baseline, digits format, rule-first then check, verify
cell-by-cell, "stop exploring once a rule fits", object framing, three hypotheses then eliminate, output-size first,
effort high, list what changed, write the rule as an algorithm, test input before examples, minimal prompt.

Known results: forcing an early answer (thinking budget / hard cut near 49k) lowered solves a lot; a self-check
follow-up turn changed nothing; a token-efficiency prompt cut tokens 58% for another model family but had no effect on
the 27B.

Goal: reduce reasoning tokens by ~50% on puzzles the model already solves, while keeping them solved and not hurting
harder puzzles. Propose 12 concrete, meaningfully different variants (exact instruction text, ≤80 words each, or
exact flag settings), each with a one-line rationale for why it should cut tokens without causing premature wrong
commits. Prefer ideas that change *how* the model searches (representation, ordering, decomposition, stopping criteria
tied to verification) over generic "be concise" wording. Also name 2–3 risks to watch in measurement.
