# OpenCode autonomous artifact contract

This opt-in contract addresses the native all-9B failure mode where a model
reaches a compaction continuation and asks an interactive user whether to keep
going. It tells the model that the job is autonomous, requires a general
`solver.py` artifact, limits verification to training examples, resolves
ambiguity by selecting the best supported hypothesis, and saves the artifact.
It contains no task-specific hint, query output, score, or budget change.

The implementation is [scripts/arc_opencode_autonomous_contract.py](/home/jcole75/arc2026/scripts/arc_opencode_autonomous_contract.py).
For an existing explicit `agent.build.prompt`,
`append_autonomous_artifact_contract()` preserves the original string as a
prefix and appends the contract idempotently. The helper deep-copies its input,
rejects malformed prompt paths, and the file writer publishes JSON with a
same-directory atomic replace.

There is an important OpenCode configuration detail. A non-empty
`agent.build.prompt` is a replacement for the provider-specific built-in
system prompt. Adding the contract to a config that did not already have that
field would silently remove the general coding prompt and tool guidance. The
helper therefore fails closed in that case. Callers using the built-in Build
agent should write the contract to a private instruction file and use
`add_autonomous_instruction_reference()` or
`apply_autonomous_artifact_contract(..., instruction_path=...)`; OpenCode’s
additive `instructions` route retains the provider prompt.

The native CPU smoke is [scripts/smoke_arc_opencode_autonomous_contract_native.py](/home/jcole75/arc2026/scripts/smoke_arc_opencode_autonomous_contract_native.py),
with receipt at
`eval_out/opencode_autonomous_contract_native_20260908/RECEIPT.json`. It used
OpenCode 1.18.21 (binary SHA-256
`c9485f62576606dbde6404647405df2401fada964b7f669f799dc125dbbeff99`) and a
loopback fake provider. It passed all three cases:

1. the untouched Build agent retained its built-in system prompt and had no
   contract;
2. an explicit `agent.build.prompt` contained the appended contract but
   replaced the built-in prompt;
3. the additive instruction route retained both the built-in prompt and the
   contract on the initial request and on a root request after an explicit
   native summarize/compaction request.

The smoke is transport/configuration evidence only. It does not establish that
the contract improves ARC accuracy or prevents every model from stopping; that
requires a later label-safe training run with the contract enabled and a
matched control.

Focused tests: `python3 -m pytest -q tests/test_arc_opencode_autonomous_contract.py`
(9 passed).
