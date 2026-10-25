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

## Live result: hs-v60-h40 (`--hedge-stop 40960:21`, baseline prompt, seed 20261031)
58 finished: **10 solved**, mean 50.3k tokens (baseline 62.3k / 66.5k on its two seeds: −20 to −24 %), 10 capped.
23 outputs stopped at 40,960; none of their forced answers was correct. 2 outputs ended in HTTP 400 (not yet traced).
- Cost of the stops: of the 23 stopped outputs, the baseline solved 5 on seed 20261031 and 0 on seed 20261032
  (≈2.5 expected solves lost per run). The offline simulation on those runs predicted 1–3.
- The rest: 14 solved among the 35 outputs not stopped in both baseline seeds vs 10 here. That's inside the ±4–5
  seed spread, but it is the larger part of the drop and needs another seed before it can be called noise.
- Solves per token, with the baseline mean (16.5 solves at 64.4k) and the expected stop cost: ≈ (16.5 − 2.5) / 50.3k
  vs 16.5 / 64.4k → about +9 %, not the +25 % of the offline estimate. The live stop fires more often (23 of 58)
  than the threshold implied on the tuning runs.
- Forced answers after a stop never helped (0 of 23): drop `--hedge-force-tokens` to save the 2k tokens each.

## Live result: hs-v60-h2440 (`--hedge-stop 24576:24,40960:21`, baseline prompt, seed 20261031)
58 finished: **14 solved, mean 42.0k tokens** (−35 % vs the baseline mean 64.4k), 9 capped. 29 outputs stopped (22 at
24k, 7 at 40k); forced answers right: 0.
- Not stopped (29 outputs): 14 solved here, 13 and 13 in the two baseline seeds → no harm to the outputs it lets run.
- Stopped (29): the baseline solved 6 (seed 20261031) and 1 (seed 20261032) of them → ~3.5 expected solves lost.
- Against the baseline mean (16.5 solves, 64.4k): −15 % solves for −35 % tokens = **+30 % solves per token**.
  The 40k-only arm (10 solved, 50.3k) had the odd drop on outputs it did not touch (10 vs 14); the two-checkpoint arm
  does not, so that drop looks like seed noise.
- Reading: the hedge stop trades solves for tokens at a good rate, but it does not "preserve solves" on a fixed panel.
  It pays when freed tokens buy coverage (Kaggle runs reach 66–76 of 172 outputs). The test that decides it is a
  full-length timed run on the entry stack, 172 outputs, hedge-stop vs control.

## Relative (RPDI-form) rule: closed (24 Oct, 23:30)
Research loop 22:53 proposed the RPDI form: at each paragraph break past 16k, stop when the hedge rate in the last 8k
tokens ≥ λ × the trace's own mean so far (plus an absolute floor). Offline replay (`scratchpad/stopan/relative.py`,
tuned on rounds 2–4 + hs1, 310 outputs; held out: v60 three prompt arms + baseline seed 2, 285 outputs, 78 solved):
| rule | held-out solves | tokens | solves per token |
|---|---|---|---|
| λ 1.5, floor 25 (≥97 % train solves) | 77/78 | 97 % | ×1.01 |
| λ 1.25, floor 25 (≥85 %) | 74/78 | 86 % | ×1.11 |
| absolute 24k:24 + 40k:21 (current) | 69/78 | 66 % | ×1.35 |
The relative form rarely fires on ARC traces, which hedge at a steady rate from the start; the absolute threshold is
what catches them. Keep the absolute rule.

## Solves-per-hour timed test: closed as a default (25 Oct 01:20 CT)
hs-sph-ctl vs hs-sph-hedge: Flash-Next keep256 on one RTX PRO 6000, 40 lanes, 80k cap, all 172 eval outputs, 3 h
window, seed 20261033, both with the entry's second pass (follow-up + tail pass, priority "finish"). Hedge arm:
`--hedge-stop 24576:24,40960:21 --hedge-force-tokens 0`.
| | control | hedge-stop |
|---|---|---|
| **solved (attempt 1 or 2)** | **63 / 172** | **59 / 172** |
| answered outputs | 98 | 94 |
| first-pass solves | 58 (166 first passes finished; 6 still running at the deadline) | 47 (all 172 finished by ~1 h 40) |
| first-pass tokens | 9.41 M | 6.71 M (−29 %) |
| outputs stopped early | 0 | 71 (41 %), of which the control solved 21 |
| second pass | 97 follow-ups + 55 tail reruns, 2.3 M tokens; +5 second-slot solves | 93 follow-ups + 140 tail reruns, 5.3 M tokens; +11 reruns of stopped outputs, +1 second-slot |
| total tokens | 11.7 M | 11.9 M |
| HTTP 400 (long prompts, both arms, same 5 outputs) | 5 | 5 |
Reading: on the full eval distribution the stop fires on 41 % of outputs and 30 % of those were solvable (on the
hard 60-output panel it was 29 stopped, 6 and 1 solvable). The second pass recovered half of the loss. The control's
first pass nearly fit the window anyway (166 of 172), so the freed time had little to buy. Net −4 solves at equal
wall time. Scaled to the hidden set (~344 outputs): the control's first pass needs ~19.5 M tokens ≈ 4.9 h at
1,100 tok/s, inside Son's ~6.1 h Flash-Next window, so the budget is not binding there either.
**Verdict:** the hedge stop is not an entry default on the current stack. It stays in `direct_arm.py` for a regime
where the budget binds (a slower stack, a shorter window, more outputs). For G2, no lever tried this week cuts tokens
without losing solves at equal wall time; the budget is not the limiter of the Flash-Next entry, accuracy per output is.
