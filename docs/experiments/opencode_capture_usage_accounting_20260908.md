# Capture-proxy usage accounting (2026-09-08)

The HTTP capture proxy previously retained request and response entity bodies,
but did not ask the upstream for streaming usage or parse usage events while
the stream was in flight. A retained-response limit can therefore leave the
usual body artifact incomplete, and task-level records may contain only the
root model's usage.

## Working-source change

`scripts/capture_openai_http_traffic.py` now has two opt-in controls:

```text
--include-usage
--response-body-max-bytes N
```

`--include-usage` applies to streaming `POST` requests on
`/v1/chat/completions` or `/v1/responses`. For Chat Completions it forwards a
JSON copy with only `stream_options.include_usage=true` added or changed. A
Responses request is forwarded byte-for-byte unchanged because Responses
usage is emitted in `response.completed.response.usage` events. The exact
client body is still retained as `request.body`; when the Chat Completions
forwarded body differs, it is also retained as `forwarded_request.body`. The
request metadata binds both hashes and records the injected field plus the
preserved field names. Prompt or messages, model, seed, sampling, reasoning,
thinking, and token-limit values are not removed or rewritten.

The proxy incrementally parses SSE `data:` events before applying the optional
retained-body limit. It recognizes both Chat Completions top-level `usage` and
Responses `response.completed.response.usage`. The SSE working buffer and
non-stream JSON fallback are independently bounded, so a malformed or
non-SSE response cannot grow parser memory without limit. It writes
`usage.json` for every transaction, including partial or failed responses, and
mirrors the latest usage in `result.json`.
The sidecar records bytes seen on the upstream stream, usage events, the latest
usage object, and parser errors. `result.json` distinguishes
`upstream_response_bytes` from retained `response_body_bytes` and marks
`response_body_truncated`. Non-stream JSON responses are also checked when
their usage object fits the bounded parser buffer.

`src/modules/landlock_rlm_relay_20260908.py` was inspected and left unchanged:
it is a raw loopback byte bridge and must not parse or rewrite model traffic.
The capture proxy is the correct opt-in boundary for adding usage and keeping
the bridge's existing policy and timing semantics unchanged.

## CPU-only scripted evidence

`src/tests/test_capture_openai_http_usage.py` runs a local scripted
OpenAI-compatible upstream. It sends a native-compaction-shaped Chat
Completions request with model, prompt, seed, sampling, `reasoning_effort`,
and thinking fields; fragments the SSE response at arbitrary byte boundaries;
and caps the retained response at 32 bytes. The test observed the complete
usage event in `usage.json` even though the retained body was truncated, and
verified that the upstream received every preserved request field plus
`stream_options.include_usage=true`. A separate Responses test verifies that
the request remains unchanged while nested `response.completed.response.usage`
is captured, and an oversized non-SSE test verifies the parser buffer bound.

Validation:

```text
ruff check scripts/capture_openai_http_traffic.py \
  src/tests/test_capture_openai_http_usage.py
All checks passed!

PYTHONPATH=. pytest -q src/tests/test_capture_openai_http_usage.py
5 passed
```

This is a model-free HTTP/SSE transport test. It does not claim a model score
or load ARC data.

## Enabling it in a new frozen run

Add `--include-usage` to the new frozen proxy command, after copying and
hashing the updated capture script. If storage policy requires a retained-body
limit, add `--response-body-max-bytes 65536` (or the selected bound); usage
parsing still sees the full upstream stream. Bind the script hash, proxy
identity fields, and the per-request `usage.json` sidecars in the new run's
manifest. Do not alter existing active or frozen bundles in place.


Primary integration review: renamed the new test module to `src/tests/test_capture_openai_http_usage.py` to avoid pytest import-name collision with the existing transport tests. Updated the older disconnect test double for the new optional server fields and standard HTTPResponse.getheader method. Combined usage, streaming/disconnect, and public-input runner checks passed31 tests. Capture source and usage tests pass Ruff. Broader runner/preparation Ruff still reports existing style/complexity findings; no lint-clean claim is made for those files. Current active and queued runtime bundles retain their frozen capture implementations; the new accounting remains a future opt-in and does not retroactively make existing totals exact.
