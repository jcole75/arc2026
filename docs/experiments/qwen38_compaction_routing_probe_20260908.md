# Qwen3.8 native compaction routing probe — 2026-09-08

Status: **PASS**.  This is a synthetic, label-free transport
and tokenizer proof.  It does not measure ARC accuracy, latency, throughput, or
the quality of a compact summary.

## Finding

The saved Qwen chat template requires an explicit `enable_thinking=false` for a
no-thinking compaction request.  `reasoning_effort=none` by itself is unsafe:
when thinking remains enabled, the template rejects `none`.  With thinking
disabled, the template emits an empty `<think>` block and no reasoning-effort
instruction.  The initial compact-summary output budget is **8,192 tokens**;
this is a tunable starting point, not an experimentally optimized value.

The native OpenCode proof uses two local aliases bound to the same vLLM served
ID `qwen38-nvfp4`.  The solver alias sends `reasoning_effort=xhigh`,
`chat_template_kwargs={"enable_thinking": true}`, and `max_tokens=32768`.
The hidden compaction agent sends `reasoning_effort=none`,
`chat_template_kwargs={"enable_thinking": false}`, and `max_tokens=8192`.
The fake provider saw both requests at `/v1/chat/completions` with the same
remote model ID, so local aliasing does not imply a second model or a second
weight set.

## Template evidence

The probe reconstructed the tokenizer from the saved teacher provenance and
verified the content hashes.  It rendered only two synthetic messages; no ARC
grid or solution text was loaded.  The relevant mode summaries are:

| Mode | Characters | Tokens | Reasoning instruction | Suffix |
|---|---:|---:|---|---|
| thinking / xhigh | 345 | 63 | True | open `<think>` |
| thinking / low | 274 | 51 | True | open `<think>` |
| no thinking | 147 | 27 | False | empty `<think>` |

The expected rejection for `enable_thinking=true, reasoning_effort=none` is
recorded in the JSON receipt without storing the rendered prompt.

## Routing evidence

The native OpenCode binary was run in a temporary project/config and a local
loopback fake provider.  The effective config and request captures are in the
JSON receipt; message contents are replaced by roles, lengths, and marker
booleans.  The compaction call was initiated through `/session/{id}/summarize`;
the request body named the normal model, while OpenCode's hidden compaction
agent selected the compact alias.

The route is safe to admit only after two checks: `/v1/models` must advertise
the exact served ID, and completion responses must identify that same ID.
Unknown alias bindings and mismatched completion/model-list IDs are rejected
by the helper before generation.

The implementation is isolated in
`scripts/qwen38_compaction_routing.py`; it does not edit the shared ARC runner
or global OpenCode configuration.

The production integration entry point is
`apply_compaction_policy(existing_config, provider_id, served_model_id)`.  Its
synthetic contract test adds only the compact provider alias and hidden
compaction agent, keeps the existing root model, provider options, permissions,
build agent, and top-level compaction settings unchanged, and retains the
matched **65,536-token context**.  The standalone full-config builder in the
probe is only a transport fixture; it is not the production experiment config.

The same policy was also run against the current ARC runner's minimal config
shape: provider `llama.cpp`, root model key `qwen38-nvfp4` with its remote
`id` omitted (OpenCode uses the key as the implicit ID), no `small_model`, no
top-level `compaction` block, and no root build-agent override.  The resulting
native capture is in `harness_shaped_native`.  This is separate from the full
transport fixture above and confirms that applying the policy does not
introduce those caller-owned settings.

## Validation

All native routing checks: `True`.
Harness-shaped native checks: `True`.
All fail-closed identity checks: `True`.

For the provider-side merge rule, vLLM's official protocol documentation says
request-level `chat_template_kwargs` are merged with the automatically derived
thinking setting and the explicit request value takes precedence:

* <https://docs.vllm.ai/en/latest/features/reasoning_outputs/>
* <https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/chat_completion/protocol/>
* <https://docs.vllm.ai/en/latest/api/vllm/entrypoints/launchers/cli_args/>

The next live test should use the existing Qwen vLLM server and compare the
8,192-token compact route against the current solver route while checking
that the solver still has its full 32,768-token allowance.  This probe itself
made no GPU or external network call.
