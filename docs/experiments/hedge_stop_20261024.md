# Hedge stop: cut outputs whose reasoning hedges, keep the rest (24 Oct 2026)

**Why:** the 60-output harness validation (panel_v60, Flash-Next keep256 on RTX, 80k cap) did not confirm the
small-panel prompt wins (baseline 19/58, m14 14, c13 13). There, 40 % of outputs ran to the 80k cap. A hard
token cap does not help, because solves arrive late: cutting every output at 48k keeps 61 % of solves for 70–78 % of
the tokens (all 80k-cap Flash-Next harness runs, 492 outputs, and the v60 arms).

**Signal (offline, `scratchpad/stopan`):** among outputs still running at K tokens, the rate of hedging words
(maybe / perhaps / alternatively per 10k chars) in the last quarter of the reasoning so far separates eventual
failures: AUC 0.72 at both 24k and 40k on 426 / 337 outputs. The other features tried (wait, but, confirmation words,
grid-row lines, duplicate lines, compression ratio, "test", "example N") score 0.41–0.61. A 30-feature logistic
model did not beat hedging alone on held-out data (AUC 0.62).

**Held-out policy check:** thresholds tuned on rounds 2–4 + hs1 (318 outputs), applied to the v60 arms (174 outputs,
46 solved), with stopped outputs counted as unsolved (no forced answer):
| rule | solves | tokens | solves per token |
|---|---|---|---|
| none | 46 | 100 % | 1.00 |
| 40k, threshold 26.5 (≤3 % train loss) | 45 | 91 % | 1.08 |
| 40k, threshold 21.2 | 43 | 79 % | 1.18 |
| 24k, threshold 24 | 41 | 75 % | 1.19 |
| 40k, threshold 15.9 | 39 | 70 % | 1.21 |
Freed tokens matter under the Kaggle clock, where runs reach only 66–76 of 172 outputs.

**Live test:** `direct_arm.py --hedge-stop K:THR[,K:THR]` streams the first pass, checks at each K, closes a
request over THR and asks it for an answer after FORCE_ANSWER (`--hedge-force-tokens`, 2,048). Unit tests:
tests/test_direct_arm_hedge.py. Boxes hs-v60-h40 (`40960:21`) and hs-v60-h2440 (`24576:24,40960:21`), baseline
prompt, panel_v60, seed 20261031 (same as the 19/58 baseline).

## Noise floor and a second held-out check (24 Oct, evening)
- Baseline prompt, same 60 outputs, second seed (hs-v60-v00b, seed 20261032): **14 solved**, 66.5k mean, 28 capped,
  against 19 on seed 20261031. Seed-to-seed spread on this panel is ±5, so baseline 19, v12_minimal 18,
  m14 14, c13 13 (all seed 20261031) cannot be told apart.
- Hedge rule (thresholds still from rounds 2–4) on the two new runs (hs-v60-v00b + hs-v60-v12; 116 outputs, 32
  solved, stopped outputs unsolved):
| rule | solves | tokens | solves per token |
|---|---|---|---|
| none | 32 | 100 % | 1.00 |
| 40k, threshold 26.5 | 31 | 91 % | 1.06 |
| 40k, threshold 21.2 (live h40) | 31 | 77 % | 1.25 |
| 24k, threshold 24 | 30 | 71 % | 1.32 |
| 24k, threshold 18 | 28 | 55 % | 1.59 |
Both held-out sets agree: ~20–25 % fewer tokens for ≤ 1 lost solve in 30–45, and up to ~45 % fewer tokens for ~12 % of solves.
