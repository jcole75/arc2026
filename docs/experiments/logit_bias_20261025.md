# Switching-marker logit bias (25 Oct 2026)

**Source:** research loop dive `research/deep-dives/2026-10-25-0653-g2-reflection-token-penalty.md` (team repo). Published:
a *ban* on reflection tokens (NoWait, −100) loses on hard sets (−2.7 to −14 points); a *small penalty* (−0.5 to −4 logits,
Lotfi; TIP) cuts reasoning 6–23 % at equal or better accuracy, most on quantized models, where noise flips high-entropy
positions toward hedging tokens. Our serving is all quantized, and our own hedge-word study found the same tokens predict
failure.

**Token-set desk** (`scratchpad/stopan/markers.py`; 754 Flash-Next first-pass traces from the 10-24/25 harness runs:
332 solved, 200 failed, 222 capped; rate per 10k chars):
| marker | solved | failed | capped | lift (fail+cap vs solved) |
|---|---|---|---|---|
| maybe | 15.0 | 16.3 | 20.6 | 1.23 (the dominant hedge by volume) |
| hmm | 1.57 | 2.07 | 2.33 | 1.40 |
| perhaps | 0.97 | 1.04 | 1.22 | 1.16 |
| alternatively | 0.03 | 0.04 | 0.05 | 1.32 (rare) |
| reconsider | 0.02 | 0.07 | 0.02 | 1.81 (rare) |
| but | 14.9 | 15.7 | 14.4 | 1.01 (neutral; never penalize) |
| wait | 3.49 | 2.88 | 2.69 | **0.80** (more in solved traces) |
| check | 2.47 | 1.91 | 1.42 | **0.67** |
| verify | 0.64 | 0.47 | 0.21 | **0.52** |
| alternative | 0.60 | 0.50 | 0.27 | 0.64 ("the alternative interpretation": solving language) |
So the set is the switching markers, not the verifying ones: maybe / perhaps / alternatively / reconsider / hmm* in
bare and leading-space, lower and capitalised forms → **15 token ids** (`flashnext_vllm/jobs/fnx_acc_k340/harness/
bias_switch_ids.json`, built from the 27B tokenizer; Flash-Next shares the vocab, ids checked). None occur in grid rows.

**Plumbing:** `direct_arm.py --logit-bias-ids FILE --logit-bias -2` adds `logit_bias` to every chat request and to tail
resumes (vLLM applies it before sampling, zero cost; under MTP the bias maps onto draft rows since PR #38469).
Test: `tests/test_direct_arm_logit_bias.py`.

**Arms (25 Oct ~07:50 CT):** hs-v60-bias_m2 (−2) and hs-v60-bias_m3 (−3): Flash-Next keep256 on RTX, 40 lanes, 80k cap,
baseline prompt, panel_v60, seed 20261031 (baseline: 19 solved, 24 capped, 62.3k mean; seed 20261032: 14 / 28 / 66.5k).
Pre-registered read (per the dive, pooled over seeds once the second seed runs): adopt if capped ≤ baseline − 4 and tokens
≤ 0.90× with solves ≥ baseline − 2; drop if solves ≤ baseline − 5 at either bias.

## Result (25 Oct ~10:00 CT): closed
panel_v60, seed 20261031, Flash-Next keep256 on RTX. These runs answered all 60 outputs (the long-prompt clamp,
direct_arm 10-25 01:30, rescued b99e7126 and 9aaea919, which earlier runs lost to HTTP 400); on the 58 outputs the
baseline answered:
| arm | solved (same 58) | solved (60) | capped | mean tokens |
|---|---|---|---|---|
| baseline (no bias) | 19 | – | 24 | 62.3k |
| bias −2 | 14 | 16 | 25 | 60.5k |
| bias −3 | 16 | 18 | 24 | 62.6k |
No cap-out reduction and no token saving; bias −2 meets the pre-registered drop rule (≤ baseline − 5). The penalty does
not shorten Flash-Next's ARC reasoning: the hedge words mark hard tasks rather than cause wandering. Closed.
