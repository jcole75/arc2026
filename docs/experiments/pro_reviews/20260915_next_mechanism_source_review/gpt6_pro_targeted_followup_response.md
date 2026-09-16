# GPT-6 Pro targeted follow-up: corrected verifier receipt

Surface: Chat. Displayed model: 6 Pro. Worked for 4m 1s. Conversation: https://chatgpt.com/c/6aa9e6ee-e69c-8330-8d7b-92a1ca23b4a3

## 1. Closed blockers

All previously reproduced helper failures are fixed. One narrow contract-level issue remains: diagnostic metadata can still be internally inconsistent and nevertheless be delivered. Under the stated “malformed receipts return the control prompt” contract, close that gap before freezing the pair. This is not evidence of a failure in ordinary constructor-produced receipts.

The review checked the complete 304-line revised helper, verified its SHA-256 against the supplied integration receipt, reran all 21 prior probes, and added 25 disposition checks plus 896 synthetic constructor-to-renderer cases.

- Timeout/unavailable delivery defect: closed. Non-completed statuses fall back unchanged.
- Previously reproduced malformed structures/status fields: closed. Non-mappings, non-string diagnostics, invalid or missing pass flags, invalid return codes, and embedded-context tampering now fail closed. Genuine nonzero-exit failures without a marker remain eligible.
- UTF-8 retained-text overrun: closed. The prior repeated-euro case now retains and reports 4,092 bytes under the 4,096-byte budget; all 896 stream cases stayed within the retained-text cap.
- Diagnostic delimiter injection: closed structurally. JSON quoting and escaping literal less-than characters preserve a single closing delimiter.

The integration evidence gap is materially addressed by the supplied gate: unchanged verifier invocation count, one construction/render/delivery, source and context rebinding, delivery logging, and byte-identical disabled control. Because caller and gate source were not included, these remain reported rather than independently reproduced integration findings. A GPU run is not needed merely to repeat them.

## 2. Remaining blocker versus optional improvements

### Remaining contract blocker: diagnostic consistency

The validator did not require boolean per-stream truncation flags or verify their consistency with `diagnostics_complete`. It also did not recompute retained UTF-8 lengths against declared byte counts and budget. A mutated truncated receipt could therefore claim completeness and receive “do not rerun unchanged tests” guidance; missing/string truncation flags or over-budget retained text could also be accepted.

Minimal closure:

1. Require present boolean per-stream truncation flags and reject inconsistent completeness/truncation metadata.
2. Recompute retained UTF-8 lengths and reject inconsistencies with declared byte counts or budget.
3. Return the unchanged caller-supplied control prompt on failure.
4. Add deterministic regressions for these counterexamples.

These counterexamples require post-construction mutations; normal constructor-to-renderer cases tested were internally consistent. Under a fresh-constructor-only contract this would be defensive hardening, but the current contract expressly promises malformed-receipt fallback.

### Optional, non-blocking improvements

- Clarify that the 4,096-byte allowance caps retained decoded stream text, not serialized JSON or total prompt bytes; escaping can expand serialized size. Measure actual prompt bytes separately.
- Preserve the original non-completed execution status in telemetry even if the operational fallback reason is shared.

## 3. Freeze decision

**NO-GO under the then-current unconditional malformed-receipt fallback contract**, pending the limited diagnostic-consistency patch above. The original timeout, exception, embedded-identity, UTF-8, and framing defects were closed, and no additional normal-constructor-path blocker was found.

After that limited patch, rerun the deterministic regressions and the existing integration gate against the new helper hash, then **GO to freeze the matched pair**, with identical corrected implementation in both arms and only receipt delivery enabled differently. No broader redesign or audit is indicated.

## Evidence limits

The helper checks were independently reproduced by GPT-6 Pro. The supplied integration gate findings were reviewed as reported evidence because the follow-up attachment did not contain the gate or caller source. No ARC task execution or query-label access occurred in this review.
