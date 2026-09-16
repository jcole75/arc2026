# GPT-6 Pro passive-result adjudication follow-up

- Submitted on 2026-09-14 at approximately 19:34 UTC through the ChatGPT website.
- Conversation: https://chatgpt.com/c/6aa80876-6e20-832d-b059-bba56d75819a
- Displayed model before sending: `6 Pro`.
- Known usage: unavailable in the UI; no token or dollar estimate asserted.
- Prior source-first packet and response: `../20260914_source_batch/` in this repository.

The submitted prompt gave the frozen exposed public-eval comparison: 30
tasks/43 outputs, c15, seed 20260910, 3,600-second startup-through-cleanup
budget, matched identical initial forwarded payloads; control 11/43 top-2,
12/30 returned, 3,604.097 seconds; passive-capture treatment 14/43, 17/30,
3,603.463 seconds. It reported 18 completed candidate fences, 10
training-verified, 8 rejected, **zero final overlay slots**, and 10/10
verified bank grids identical to the final ordinary attempt 1. The largest
positive task contributed +2 of the +3 outputs, leaving +1 after its removal.
Provider token usage was explicitly called unavailable.

The follow-up asked Pro to distinguish established facts from causal claims,
decide whether passive capture warrants another seed, and give the smallest
falsifying experiment. It also described the separately frozen inline-feedback
pair: source-hashed training-only verification after eligible mutation tools,
same tool-response delivery, unchanged final host verification and repair
policy, 15/15 matching initial control payloads, and 11/12 returned reference
tasks with eligible mutations versus seven with coarse later activity. It
asked for chronological request and score/cost evidence that would justify
replication rather than attributing one favorable seed to the mechanism.

Source receipts:

- `../../opencode_passive_capture_terminal_20260914.json`
- `../../opencode_inline_feedback_control_live_initial_payload_20260914.json`
- `../../opencode_inline_feedback_live_progress_20260914.md`

Response archived by 2026-09-14 19:45:48 UTC as [response.md](response.md)
(20,258 UTF-8 bytes; SHA-256
`5f460566650b1e9ca9cd2d0657e112867b5b941f76f403050b23a11563da7fcd`).
The ChatGPT UI reported `Worked for 5m 6s`; the exact response completion time
was not exposed. Known token and dollar usage remains unavailable.

Decision from the response, subject to primary-source reconciliation:

- **Passive capture:** the 14/43 versus 11/43 whole-run difference is real as
  a descriptive paired result, but the bank filled zero final slots and had
  zero direct final-overlay gain on its realized trajectory. Do not promote or
  attribute the +3 to salvage. Verify ordinary-only versus overlaid submission
  at the same frozen boundary and check the bank did not change ordinary stop,
  repair, fallback, or slot-release decisions. If that holds, at most one more
  preregistered online seed with two sealed same-trajectory views is justified.
  A second zero-fill result shelves this capture policy for now; a positive
  distinct slot and score contribution would justify paired total-effect work.
- **Inline feedback:** a successful mutation tool call or a later tool event is
  not evidence of feedback exposure. Audit the immutable source/fixture/check
  identity, diagnostic delivery in the tool response, its appearance in the
  next natural forwarded request while actionable, subsequent action, and
  eligible final artifact. Compare with ordinary `tests.py` diagnostics already
  present. A positive charged top-2 rate with this chain can justify frozen
  paired-seed replication, not promotion from a single seed.
- **Remaining alternatives:** matched initial requests do not control later
  stochastic trajectories, observer contention or scheduling. The +3 result
  was concentrated on one +2 task; removing it leaves +1, a sensitivity check
  rather than an alternate official score. Feedback can affect score through
  slot refill, but that requires completion/release/admission evidence.

Primary-source correction after the response: the frozen inline-feedback pair
uses `LocalModelRelay._inject_inline_training_feedback` in its staged runner,
not the separate native JavaScript feedback plugin. The relay waits for the
next naturally arriving request, checks whether it contains a preceding
eligible mutation-tool result, verifies the new immutable source bytes, and
appends a source-hashed diagnostic to that pending request. Thus the response's
requested wire-level exposure audit is still the right gate, but descriptions
of a plugin firing immediately after a mutation should not be read literally
for this pair. The frozen arm was not changed by this clarification.

The requested inexpensive passive-overlay identity check is now reproduced in
[`opencode_passive_overlay_identity_20260914.json`](../../opencode_passive_overlay_identity_20260914.json)
using the frozen bundle merger and overlay code, the sealed task records and
submission, and the original empty primary baseline. With either protocol
cleanliness flag, the ordinary-only submission exactly equals the scored
submission; applying all 10 eligible capture-bank events changes no slot and
still equals the scored submission. The audit records all input/source hashes
and is rerunnable with
[`audit_opencode_passive_overlay_identity_20260914.py`](../../../scripts/audit_opencode_passive_overlay_identity_20260914.py).
This verifies zero direct capture contribution at the final boundary. It does
not rule out indirect effects from running the capture worker, and it does not
establish another seed's opportunity frequency.
