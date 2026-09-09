# Full120 RLM helper-delivery audit

Audited `2026-09-08T10:34:18.597746+00:00` from the active snapshot `2026-09-08T10:33:46.808111+00:00`. This report uses only helper journals and timing/configuration metadata; it contains no prompts, grids, responses, query outputs, labels, or score selection.

## What is observed

The active run is still running at **104/120 tasks**. It reports **17 helper calls, 16 timed out, and 0 active**. The retained journals independently contain **17 calls across 13 task journals**, matching the dashboard count.

All 16 timed-out calls ended between **90.001 and 90.014 seconds**. Each had **6,047–17,856 reasoning characters**, zero final-content characters, and incomplete usage. The only clean call finished in **5.383 seconds**, with `stop`, 140 final-content characters, and complete usage. The helper prompt sizes were 1,523–6,926 characters, below the 24,000-character input cap.

## Diagnosis

The 90-second helper timeout is confirmed censoring the result. “Uncapped” applies to the root task and outer run; the active bundle still sets a 90-second helper deadline, an 8,192-token helper output cap, and a 100-second REPL cell alarm. The 16 timeout records therefore cannot be read as natural helper completion times.

The stream is reaching the caller: every timeout has partial reasoning in its journal, and one call completes normally. That rules out a total transport failure. The leading model-side explanation is reasoning/output starvation. A prior helper audit on the same family found three calls ending with `finish_reason=length` at 8,192 tokens while still producing no final content. The current timeouts lack usage because the client cancels at 90 seconds, so their eventual token count is unknown.

There is also an active transport confound. The frozen proxy uses `upstream.read(64 KiB)`. The deterministic proxy audit found the old implementation delayed a first SSE event until release (0.2135 seconds in the same probe; 0.7016 seconds in an earlier two-gap probe), while the tested `read1` version forwarded it in 0.0122 seconds. That is a real delivery defect, but the measured delay is too small by itself to explain 16 exact 90-second cutoffs. The retained journals have no per-event first-byte or vLLM queue timestamps, so the split between decode time and queue wait remains unknown.

## One-factor follow-up

Run a small training-only panel with the same model, prompts, seed, context/output limits, concurrency, 90-second helper timeout, and 100-second REPL guard. Change only the capture proxy from `read(65536)` to the already-tested `read1(65536)` fallback. Record first-event latency, final-content characters, finish reason, usage completeness, and the parent REPL receipt. If first events improve but final content remains absent at 90 seconds, proxy buffering is not the dominant cause; the next separate experiment should reserve output for the final answer.

Evidence and hashes are in [/home/jcole75/arc2026/docs/experiments/opencode_rlm_helper_delivery_full120_audit_20260908.json](/home/jcole75/arc2026/docs/experiments/opencode_rlm_helper_delivery_full120_audit_20260908.json). No active/frozen bundle or server was changed.

## Follow-up instrumentation

The workspace helper now records wall timestamps and monotonic elapsed durations for response headers, first SSE data, first reasoning, first final content, and last SSE data, plus event/payload-byte counts and the effective helper deadline. Missing events remain null. These client-side measurements include buffering and connection delays; they do not isolate server scheduler wait. The model payload, prompt, output cap, wall deadline, and caller return object are unchanged. This revision is for future bundles; all existing frozen runs and queued comparisons retain their original hashes.

Source SHA256: `6916ab76a8e8920172aba4abf086e82cb39c6d30837707081d3d41be7182a5c6`. Focused helper tests pass, including fragmented/delayed streams and timeout after partial reasoning. This is instrumentation, not a demonstrated accuracy or speed improvement.
