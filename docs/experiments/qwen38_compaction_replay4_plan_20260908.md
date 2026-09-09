# Qwen3.8 compaction replay plan — 2026-09-08

This is a label-free latency, usage, and summary-fidelity diagnostic.  It stages
four complete compaction request bodies from the frozen remote RLM run and
never copies the source response bodies or solution outputs.  When an owner
executes the replay, the new generated response streams are retained as raw
SSE files under `responses/` on the same 8T stage, with SHA-256 and byte counts
in the receipt; response text is never printed or placed in JSON.

`/media/jcole75/8T/arc2026-runs/opencode_qwen38_compaction_replay4_20260908/`

The source is the remote run
`/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_random_eval15_uncapped_20260907`
and its `http_capture` directory.  The first four chronological requests that
contain both `<conversation>` and `<template>` markers are sequences **92,
93, 95, and 96**.  Each source request is POST `/v1/chat/completions`, model
`qwen38-nvfp4`, seed `20260909`, and was recorded complete with HTTP 200.  The
source request and result metadata are staged beside each body; result bodies
are not staged.

The replay script is
[`scripts/replay_qwen38_compaction_pairs_20260908.py`](/home/jcole75/arc2026/scripts/replay_qwen38_compaction_pairs_20260908.py).
It defaults to plan-only and writes its receipt to
`REPLAY_RECEIPT.json` on the 8T stage.  It accepts a configurable OpenAI
compatible `--base-url` and model alias, defaulting to
`qwen38-l4-opencode-highctx`.  An endpoint owner must explicitly pass
`--execute`; this preparation did not send GPU requests.  The response files
remain on the 8T stage (or the remote stage when the owner runs the script
there) until the owner archives/synchronizes them.

The L4 owner can launch the prepared diagnostic after confirming that the
8040 endpoint is idle and healthy:

```text
python3 /home/jcole75/arc2026/scripts/replay_qwen38_compaction_pairs_20260908.py \
  --stage /media/jcole75/8T/arc2026-runs/opencode_qwen38_compaction_replay4_20260908 \
  --base-url http://127.0.0.1:8040/v1 \
  --model qwen38-l4-opencode-highctx \
  --execute
```

This is an owner-run command, with no launch PID or execution receipt yet.
The owner must retain the stage and response streams until synchronization;
the final `REPLAY_RECEIPT.json` is the execution receipt when all eight
requests terminate.

Each source prompt is replayed twice, sequentially, with the same model alias,
messages, seed, tools, and **`max_tokens=32000` on both arms**, preserving the
recorded native OpenCode control.  The first two pairs use default order AB and
the last two use BA:

- A: default provider behavior; no `reasoning_effort` or thinking override.
- B: the same request with only `chat_template_kwargs={"enable_thinking": false}`.

The treatment deliberately leaves `reasoning_effort` absent.  Adding
`reasoning_effort=xhigh` or `none` would test an additional behavior and would
not isolate the thinking switch.  Pass `--max-tokens 32768` only when the owner
wants the larger allowance explicitly; both arms will still use the same value.

Before a request can run, the script reconstructs the saved Qwen tokenizer from
the verified teacher provenance and checks both template modes.  With the
recorded 65,536-token context, all four prompts fit at the default allowance:

| Source sequence | Default input | No-thinking input | Default total | No-thinking total |
|---:|---:|---:|---:|---:|
| 92 | 13,588 | 13,552 | 45,588 | 45,552 |
| 93 | 27,825 | 27,789 | 59,825 | 59,789 |
| 95 | 27,024 | 26,988 | 59,024 | 58,988 |
| 96 | 28,029 | 27,993 | 60,029 | 59,993 |

The replay records HTTP status, first-byte latency, total elapsed time, chunk
count, finish reasons, response model ID, and streamed usage when supplied. It
retains each raw response stream in `responses/` and records its hash, so
summary/reasoning fidelity can be reviewed after the run without putting chat
content in the dashboard or receipt.  It does not print generated text.  There
is no arbitrary wall-clock cutoff; an optional timeout can be supplied per
request if the endpoint owner needs one.

The plan receipt is
`/media/jcole75/8T/arc2026-runs/opencode_qwen38_compaction_replay4_20260908/REPLAY_RECEIPT.json`.
It is `PLAN_READY`, with all four prompts fitting both modes and frozen arm
hashes recorded.  No ARC labels were loaded and no accuracy conclusion can be
drawn from this diagnostic.

The local runner smoke test used a synthetic SSE endpoint and passed all four
transport cases: complete stream with usage and finish marker, missing
`[DONE]`, missing finish reason, and HTTP 503.  A complete response was saved
and its SHA-256 was checked against the recorded digest; incomplete streams
were retained as partial files and classified as incomplete; HTTP-error bodies
were not retained.  This test used no GPU or external endpoint.  The
machine-readable smoke receipt is
[`qwen38_compaction_replay4_transport_smoke_20260908.json`](/home/jcole75/arc2026/docs/experiments/qwen38_compaction_replay4_transport_smoke_20260908.json).

The owner handoff marker is
`/media/jcole75/8T/arc2026-runs/opencode_qwen38_compaction_replay4_20260908/READY_FOR_L4_OWNER.json`.
It records the prepared command, immutable plan-receipt hash, and
`gpu_launch_performed=false`; it will be replaced or amended only after the
L4 owner supplies the actual PID and execution receipt.

## Live replay and token-count correction (2026-09-08 04:32 UTC)

The replay is running on two Vast L4s under PID 25485. The first completed pair
(source 92) took 401.7715 seconds / 8,177 completion tokens with default thinking,
and 92.5287 seconds / 1,725 completion tokens with thinking disabled. Both
returned HTTP 200, a stop finish reason, and the terminal stream marker. The
partial receipt and checksummed raw streams are archived in the same 8T stage.
This is one summary replay, not end-to-end ARC speed or accuracy evidence;
summary fidelity and the remaining three pairs are still pending.

The running script's token-fit receipt incorrectly reports two input tokens:
transformers 5.16.1 returns a Mapping-like BatchEncoding and `len(encoded)`
counts its fields. The actual inference requests and server usage are unaffected.
Future runner code now counts `input_ids` explicitly and rejects ambiguous
batches. Ten regression tests cover list, batched-list and Mapping results,
malformed IDs, and a context-overflow case that the old count would admit.

A separately named corrected script performed a CPU-only plan check in the
same remote runtime, without changing the running replay. Its counts reproduce
the table above exactly, with the largest request totaling 60,029 tokens;
sequence 92 also matches the actual server's 13,588 / 13,552 prompt-token usage.
The separate `TOKEN_FIT_CORRECTION_20260908.json` is archived on 8T with SHA256
`6dad2d9048af25e938aa61e88e747381dd17a8a14f2e655aa5c2540e02667e65`.
The original replay receipt is preserved; its token-fit fields must be read
with this correction rather than treated as valid counts.

## First-pair factual spot check

`scripts/audit_compaction_pair92_facts.py` reads the actual training-pair-1 grid
printed by a tool inside source request 92. Its nonbackground bounding box is
rows 5–13 and columns 2–10 inclusive: **9x9**. The default summary preserves this
dimension. The nonthinking summary asserts a 9x11 object, initially describes
the output as an exact crop under completed observations, then rejects that
same crop claim later. These statements are tied to the saved response hashes
in `qwen38_compaction_pair92_factual_spotcheck_20260908.json`.

The nonthinking response is not shorter in delivered text (5,105 versus 4,131
characters); its token savings mainly remove 16,606 characters of summary
reasoning. This spot check identifies factual drift and fresh speculation in
the summarization output. It does not establish overall fidelity rates or the
effect on ARC solves. The planned full-solver comparison must report both cost
and score; this cost result alone does not justify promotion.
