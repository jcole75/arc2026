# Qwen3.8 compaction one-factor probe — 2026-09-08

Status: **PASS**.  This is a synthetic, label-free native
OpenCode transport proof.  It does not measure ARC accuracy, summary quality,
latency, throughput, or GPU utilization.

## Policy

The matched policy copies the current root model's provider definition into a
second local alias bound to the same served model `qwen38-nvfp4`.  It keeps
the root and compaction aliases at context **65,536** and output **32,768** in
the config.  It removes any stale compaction `reasoningEffort`, variant, or
token-cap override and adds only
`chat_template_kwargs={"enable_thinking": false}` to the hidden compaction
agent.  This isolates thinking mode from the earlier 8,192-token,
`reasoningEffort=none` policy.

The production helper is
`scripts/qwen38_compaction_routing.py:apply_compaction_thinking_only_policy`.
The pre-existing `apply_compaction_policy` and its 42-check receipt remain
unchanged and are not reclassified by this probe.

## Native evidence

OpenCode 1.18.21 ran against a loopback fake OpenAI-compatible provider using
the current minimal ARC runner config shape.  The solver request and hidden
compaction request both used the same served model.  With a model output limit
of 32,768, the native OpenCode adapter sent **max_tokens=32,000** for both
requests.  The solver request had no reasoning-effort or template override;
the compaction request had no reasoning-effort field and exactly the explicit
`enable_thinking=false` template kwarg.

Captured request bodies retain metadata only: model ID, generation fields,
headers with authorization redacted, and message roles/lengths.  Prompt text
was not written to the receipt.

## Checks

All contract checks: `True`.
All native checks: `True`.

No ARC data, query labels, GPU, model weights, or external network were used.
