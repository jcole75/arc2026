# Original-code random-15 baseline audit

As of: 2026-09-08T15:32:22Z

Scope: Read-only audit of the completed original-code arm on the frozen random public-evaluation panel. I inspected command and run metadata, aggregate records, panel manifests, score receipts, and diagnostic logs. I did not read query labels, query gold, or query outputs, and I did not change the active RLM arm.

The completed arm scored 3/15 official top-2 in 2,100.53 startup-inclusive seconds. That is a valid result for the configured random-15, concurrency-15 arm and a direct paired comparator to the active RLM arm, which uses the same panel, model server, concurrency, and generation seed. It is not directly comparable to the historical usual original reference, which scored 6/15 in 2,776.88 seconds at concurrency 4 on the smaller confirmation panel.

The current command is policy-aligned with the historical reference on Qwen3.8-27B NVFP4, xhigh, digits, single-code executable mode, 65,536 context, 32,768 output, 1,200-second solver stages, six unmodified steps, 600-second no-write rescue, and one-second recovery/final-candidate stages. The current original and RLM commands bind to the same Qwen server identity, model ID, base URL, random15 challenge hash, concurrency 15, and generation seed 20260910. RLM additionally enables its intentional treatment flags: training context, no task timeout, stop-on-training-pass, and disabled runtime/direct-candidate paths. The comparison to the historical reference changes two major factors: the current random panel has 15 tasks/23 queries and 3,119.53 mean visible cells, while the historical panel has 15 tasks/19 queries and 930.4 mean visible cells; and concurrency is 15 versus 4. The current arm is therefore faster in wall time, but this does not establish a two-times matched speed result or a quality regression.

The archived current records explain most of the missing programs. There are 23 query rows:

- 17 solver stages hit the six-unmodified-step cap, one stopped after an artifact, and five hit the 1,200-second stage timeout.
- 21 no-write rescue rows ran across 13 tasks; 20 hit the 600-second rescue timeout.
- 20 runtime-recovery rows across 12 tasks hit the one-second timeout.
- 20 primary and 20 second-candidate rows across 12 tasks each hit their one-second timeout; no two-guess request ran.
- Only three tasks produced a committed, training-verified candidate. Twelve tasks produced no committed candidate. Twenty rows contain training-only failures, mostly NotImplementedError (17 rows), with two list/tuple TypeError rows and one other training mismatch.

The historical control had 19 rows, 12 tasks with a committed candidate, and only three training-failure rows. Its solver stages had ten unmodified-step-cap stops and nine artifact stops, with no solver wall timeout; three of ten rescue stages timed out. This difference is consistent with the current panel being materially harder and with the current arm spending much more time in configured rescue paths. It does not, by itself, prove a serving or parser regression.

There is no evidence of a fatal model-server outage in the current archive. The server log has no OOM or traceback; its four ERROR lines are repeated Qwen3VL processor documentation warnings about min_frames/max_frames. The proxy logged 21 BrokenPipe/502 events, but the historical control logged the same proxy failure pattern; these are client-side request closures associated with canceled or timed-out calls, not evidence of upstream model 5xx responses. The current solver trace contains six failed glob, four failed bash, two failed write, one failed read, and two failed harness calls. Exact repeated tool calls within a stage were zero in the current arm; the historical control had repeated read/bash calls in several stages. This does not rule out semantically repetitive reasoning, but it does not support a new exact-call loop as the main cause.

One implementation-version difference remains unresolved: current records explicitly include code_delivery.enabled=false, while the historical records predate that field. Current records also preserve large reasoning strings while historical record-level reasoning is empty. The archived metadata does not isolate whether this is a capture/provider-version difference or a behavioral difference, so it should be recorded as a limitation rather than silently treated as identical.

The correct conclusion is that 12/15 missing candidates are primarily associated with training failure plus configured stage censoring on a harder random panel, with no observed fatal serving outage. The score is meaningful for the configured arm and is the direct original comparator for the active same-panel RLM run. It is not evidence that the original policy itself fell from 6/15 to 3/15, because the 6/15 result used a different panel and concurrency. Keep the current paired comparison separate from that historical c4 reference.

Artifacts and hashes:

- Current records: /media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/original/pilot/records.json — SHA256 4c94f9f350e74880b3f09187b593237c1f0af9e9e618dafe4774247c0defaca
- Current command: /media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/original/command.json — SHA256 24430fa7b74763b8d0db327fa18d398b57e4433010a71d169fb3143fccfa0be7
- Current clock: /media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/original/CLOCK.json — SHA256 b16a3a94d031b0cee80ce42e9834eefac35b2510fb8927b931a1b9356f67c4cb
- Current live score: eval_out/opencode_rlm_matched_public_pairs_20260908/random15/live_score/LIVE_SCORE.json — SHA256 51e4b0dc6f3a7cd8c82eafce595e74b27683411121f700528eaa81ce904ec6db
- Historical records: /media/jcole75/8T/arc2026-runs/opencode-board-encoding-eval15-20260905/confirmation/digits-r0/pilot/records.json — SHA256 7c978ead5bc11c37526aaadc283e62389c73636001f349befd6cc691892d7ac9
- Historical score receipt: /media/jcole75/8T/arc2026-runs/opencode-board-encoding-eval15-20260905/confirmation/scores.json — SHA256 1e513ea42d74acdf28f2b147b8f86853208420bb673264aadd5d4a3cfc8b76c7

The complete structured audit is in opencode_original_random15_baseline_audit_20260908.json.
