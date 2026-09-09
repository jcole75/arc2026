# Single-call pseudocode teacher candidate — 2026-09-09

This is a CPU-only, prepare-and-run-locally candidate for reducing the cost of
the existing 27B pseudocode teacher. It is not a public evaluation result and
it was not dispatched to a GPU, remote host, queue, or frozen bundle while
prepared.

The implementation is
[`scripts/run_opencode_single_call_pseudocode_teacher.py`](/home/jcole75/arc2026/scripts/run_opencode_single_call_pseudocode_teacher.py).
For each task it makes exactly one non-streaming OpenAI-compatible
`/v1/chat/completions` request to a loopback endpoint. The request enables
reasoning with `chat_template_kwargs.enable_thinking=true` and keeps the
existing `max_tokens=32768` ceiling. The default request omits
`thinking_token_budget`; callers can opt into an explicit positive budget with
`--thinking-token-budget`. The prompt is intentionally short: it asks the
model to infer the transformation from the examples and describe it in
pseudocode precisely enough for a separate coder to implement `transform(grid)`.
Training pairs and query inputs are visible for parity with the existing RLM
teacher, while query outputs and labels are excluded from the request. Tools,
REPL calls, solver writes, query execution, and helper calls are absent.

The driver does not set a `temperature` field. The existing RLM teacher path
also does not set one in its OpenCode request/configuration, so the provider's
default remains the matched sampling behavior rather than introducing a new
hard-coded temperature.

The driver preserves each task's request, raw provider response, final
content, reasoning field (`reasoning_content`, `reasoning`, or `thinking`),
usage object, finish reason, HTTP status, request/response timestamps, and
SHA-256 hashes. A task is eligible only when the provider returns a natural
`stop`, `eos_token`, or `end_turn` finish reason, nonempty final content, and
content accepted by the existing
[`opencode_rlm_pseudocode_handoff.py`](/home/jcole75/arc2026/scripts/opencode_rlm_pseudocode_handoff.py)
validator. `length`, transport failures, invalid JSON, empty content, and
explicit code/query/score markers remain incomplete and prevent handoff
publication. HTTP error bodies are retained in the per-task raw response
file.

After every task is complete, the driver builds the existing label-safe
handoff schema. The handoff contains only validated pseudocode, binds the
exact panel bytes and task digest, records the single-call request policy in
the configuration hash, and sets `query_inputs_visible_to_teacher=true`,
`query_labels_deployed=false`, and `query_outputs_available=false`. A partial
panel produces `FAILED.json` and no handoff; a complete panel produces
`records.json`, `handoff.json`, `RESULT.json`, and `COMPLETED.json`. Output
roots are create-once and a nonempty existing root is rejected.

Example invocation against a local compatible server:

```bash
python3 scripts/run_opencode_single_call_pseudocode_teacher.py \
  --challenges /path/to/label_safe_random15/challenges.json \
  --output /media/jcole75/8T/arc2026-runs/opencode_single_call_pseudocode_teacher_random15_20260909 \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id qwen38-nvfp4 \
  --model-family Qwen3.8-27B \
  --seed 20260910
```

An explicit reasoning budget is opt-in, for example
`--thinking-token-budget 8192`; it is absent from the default request.

The driver does not start or stop a model server. It should be run only after
an independently owned local server has passed its normal model/admission
checks. The default request timeout is unset so a slow natural completion is
not converted into a short artificial teacher deadline; an explicit positive
timeout is available when a caller wants a bounded diagnostic.

This candidate targets the earlier 3,964.910916-second multi-stage teacher
charge documented in
`/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/HANDOFF_FROZEN.json`.
It does not establish that a single call produces equivalent pseudocode or
coder quality. Any future comparison must retain the fixed random15 panel,
host-only scoring, the full task denominator, and the exact server/model
receipt; raw reasoning is for audit only and must not be used with query labels
as solver feedback.

Focused CPU validation:

```bash
python3 -m pytest -q tests/test_run_opencode_single_call_pseudocode_teacher.py
python3 -m ruff check scripts/run_opencode_single_call_pseudocode_teacher.py \
  tests/test_run_opencode_single_call_pseudocode_teacher.py
```

## Root runtime preflight — 2026-09-09

The metadata-v2 bundle is the reviewed preparation. Its plan SHA-256 is
`34ae2bdc2c7570227c4dd83a79a39116ee9689a1bb07f9f3b358e570ca41d410`.
Remote validate-only completed with zero lifecycle actions and no labels
deployed. The public observer binding accepts all 15 tasks / 23 queries.

Using the existing vLLM container tokenizer on CPU, the 15 rendered prompts
range from 2,115 to 16,387 tokens. Every prompt plus the unchanged 32,768-token
output allowance fits the 65,536-token client context. No inference call was
made for this preflight. `TOKENIZER_PREFLIGHT.json` records exact per-task
counts. An earlier invalid check counted tokenizer mapping keys; it is
explicitly marked invalid and retained separately.

The prepared dispatch waits for the early-hypothesis treatment predecessor,
then owns the GPU sequentially for teacher27, coder27, coder9. The same fresh
teacher handoff feeds both coders. None of the active or queued experiments
is modified by this preparation. Runtime state is authoritative in the
dispatch receipt and observer; this document alone is not dispatch evidence.

## Dispatch verified — 2026-09-09 09:35 UTC

The root-owned queue controller PID 593178 is live and explicitly waiting for
the early-hypothesis treatment predecessor. The existing recovered27 coder
remains the only running model server. Remote settings and queue order were
preserved. `DISPATCH_RECEIPT.json` binds the exact plan and challenge SHA.

The distinct observer is
`arc-opencode-single-call-teacher-coders-observer-20260909-r2.service`. Its
first launch could not read root-owned remote files; that observer was stopped.
The corrected observer uses explicit read-only remote sudo rsync/test and
retains stderr in the journal. A real sync succeeded, published a fresh
queued snapshot, and the browser shows all three new stages after the prior
queue. Per-task request, raw response and result files are included in the
teacher archive allowlist. This is queue/observation evidence, not a model
result. The initial observer launch receipt is preserved and superseded.
