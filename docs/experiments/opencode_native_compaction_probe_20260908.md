# Native OpenCode compaction routing probe — 2026-09-08

The installed native OpenCode **1.18.21** can route compaction to a separate
model configuration while leaving the solver on its own model, reasoning
variant, and output allowance. This was verified against a loopback synthetic
OpenAI-compatible provider. No ARC data, task labels, real model, GPU, or
external network endpoint was used.

The reproducible probe is
[probe_opencode_native_compaction_20260908.py](/home/jcole75/arc2026/scripts/probe_opencode_native_compaction_20260908.py),
and the sanitized request receipt is
[opencode_native_compaction_probe_20260908.json](/home/jcole75/arc2026/docs/experiments/opencode_native_compaction_probe_20260908.json).
The receipt records OpenCode binary SHA256
`c9485f62576606dbde6404647405df2401fada964b7f669f799dc125dbbeff99`.

## Configuration tested

The isolated project config defined two hidden-agent routes:

```json
{
  "agent": {
    "build": {
      "model": "fake/solver",
      "variant": "xhigh",
      "options": {"reasoningEffort": "xhigh", "max_tokens": 32768}
    },
    "compaction": {
      "model": "fake/compact",
      "variant": "none",
      "options": {"reasoningEffort": "none", "max_tokens": 512}
    }
  },
  "compaction": {"auto": true, "reserved": 256}
}
```

The fake solver model advertised a 65,536-token context and 32,768-token
output limit. The fake summarizer advertised the same context size and a
512-token output limit. Both model variants were declared with the
provider-compatible `reasoningEffort` spelling.

## Observed transport

OpenCode sent both roles to `POST /v1/chat/completions` with the expected
OpenCode/AI SDK user agent and a bearer header. The receipt redacts the bearer
value. The actual bodies were:

| role | model | `reasoning_effort` | `max_tokens` |
| --- | --- | --- | ---: |
| solver | `solver` | `xhigh` | 32,768 |
| compaction | `compact` | `none` | 512 |

The solver response metadata also reported `modelID=solver`, `providerID=fake`,
and `variant=xhigh`. An explicit `POST /session/{id}/summarize` asked for
`fake/solver`; OpenCode still sent the actual summarization request to
`fake/compact`, showing that the hidden `agent.compaction.model` override is
effective.

The probe also included a control agent with only the snake-case option
`options.reasoning_effort=xhigh` and no model variant. Its request contained no
`reasoning_effort` field. In this OpenAI-compatible path, use the camel-case
OpenCode option `reasoningEffort` and/or, preferably, a named provider model
variant. Do not assume that a snake-case value in an agent options object will
be forwarded.

## What this establishes

The native configuration plumbing is sufficient for the planned efficiency
experiment:

* keep the ARC solver on the current Qwen configuration, `xhigh`, and 32,768
  output allowance;
* set `agent.compaction.model` to a cheaper summarizer model or alias;
* set its `variant`/`reasoningEffort` to the nonreasoning setting and its
  output limit independently; and
* retain automatic compaction (`compaction.auto`) while measuring solver and
  summarizer requests separately.

This is a transport/configuration result. It does not show that 512-token
summaries preserve useful REPL state, improve ARC score, or reduce wall time.
The next legitimate experiment is a matched ARC panel comparing the existing
summarizer with this compact route, with summary fidelity, solver tokens,
compaction tokens, end-to-end time, and official-equivalent score recorded
separately.
