# Attempt / ensemble policy under the Kaggle token budget: Lattice's eval (10-30)

Question (Jack 10-30): with today's data, what is the best way to spend the hidden run's tokens across attempts? Codex
(GPT-6 Astra, max) is doing the same analysis independently (docs/plans/codex_task_ensemble_policy_20261030.md); its
write-up is docs/experiments/ensemble_policy_eval_codex_20261030.md.

## Data and method

- **Pool:** every independent *main* answer per public-eval output from runs that match the entry's sampling: keep256_reap +
  skip-4, temperature 0.6, top_p 1.0, 64k cap. That is h2h arms A, B and C (RTX, 7 h each) and farm_s1c arm T06P1:
  1,777 mains over all 172 outputs, 4–18 per output. 131/172 outputs have at least one correct main.
- **Merging:** a resumed record (the tail continuing a capped answer past 64k, up to 98k) is merged into its parent (tokens
  add, the resume's grid counts). Second-guess follow-ups (16k cap, same conversation) stay attached to their main.
- **Replay:** policies are replayed by Monte Carlo (200 draws per cell) under a global budget of B tokens × 172 outputs.
  Attempts are scheduled in rounds (every output's k-th attempt before any (k+1)-th), as the finish scheduler does. An
  attempt counts only if its full cost fits. 90 % intervals come from the draws.
- **Code:** scripts/ensemble_policy_eval_lattice.py. **Chart:** ensemble_policy_eval_lattice_20261030.png.

## Results (expected correct of 172, two attempts; [5–95 %])

| Policy | 30k | 45k | 60k | 85k | 120k | 170k |
|---|---|---|---|---|---|---|
| 1 attempt | 40.3 | 60.2 | 70.0 | 70.4 | 70.1 | 69.8 |
| 1 attempt + follow-up | 39.1 | 58.5 | 71.8 | 72.2 | 71.8 | 71.5 |
| 2 attempts, first two distinct | 41.0 | 60.1 | 73.0 | 83.8 | 93.4 | 93.7 |
| 3 attempts, vote | 40.1 | 60.6 | 73.6 | 84.4 | 96.0 | 102.9 |
| **A-like (entry): 3 attempts + follow-ups, vote, shortest first** | 39.1 | 58.5 | 73.9 | 83.6 | 96.0 | 104.2 |
| **4 attempts, vote, stop on agree, shortest first, no follow-ups** | 40.4 [32–48] | 60.2 [53–68] | 73.9 [67–81] | 84.6 [78–91] | 96.2 [90–103] | 106.4 [100–112] |
| same + small tasks first (pass 1 ordered by grid cells) | **45.7** | 59.6 | 73.9 | 84.6 | 96.2 | 106.4 |
| same + cap 64k, no resume | 39.9 | 59.1 | 71.2 | 81.5 | 92.1 | 102.2 |
| same + cap 56k, no resume | 35.7 | 52.5 | 60.5 | 70.6 | 79.0 | 86.1 |
| same + cap 48k, no resume | 32.8 | 46.6 | 53.6 | 60.6 | 67.0 | 70.9 |

## Reading

1. **Inside the Kaggle budget (about 45–86k tokens per output), the policy barely matters.** Every multi-attempt policy is
   within about 2/172 of the others, well inside the ±7 intervals. The score there is set by how many outputs get a first
   answer, i.e. by tok/s and tokens per solve.
2. **Same-conversation follow-ups cost about 1.7/172 at 45k and give back about 1–2 at 60–85k.** The no-follow-up
   4-attempt policy matches or beats the entry's at every budget. The expected gain is about +1–2, not significant.
3. **Don't lower the cap or drop the resume.** Answers that ran past 64k and were resumed are right only 9 % of the time
   (494 of the 1,777 mains), yet cutting them costs 3–14/172. The correct ones among them are outputs nothing else solves.
4. **Small tasks first** (the smallest-grid quartile gives 10.6 solves per M tokens vs 6.4–7.2 for the others) helps only
   when the budget can't cover one pass (+5 at 30k). It's neutral from 45k up. It's cheap insurance if Kaggle tok/s comes
   in low.
5. Extra attempts beyond 3 and voting pay only above about 120k per output, which Kaggle can't reach.

## Caveats

- These are RTX runs. On L4 the per-output budget is the open number: 350 tok/s gives ~45k, 750 tok/s ~86k per output on
  ~344 outputs.
- The global-budget replay ignores lane concurrency and the deadline cut mid-answer.
- Pooled mains come from different scheduler arms; their first passes are independent draws from the same settings, but
  later tries were picked by each scheduler (a mild selection effect).

## Correction (10-30 18:55 CT): the Kaggle budget is higher than assumed above

The 45–86k-per-output estimate came from our box test arm: TP4, FP8 KV, INT8 dense, no MTP, about 350 tok/s late in a run.
Son's entry stack (DP2xTP2 + EP4, INT4 KV, MTP-1) measured **1,317 tok/s** steady in the 10-30 Kaggle rehearsal on Mark's
account (speed check: 64 lanes, KV 0.85, 0 preemptions, 6 min, early in the run with shallow contexts). Son measured
660–760 tok/s for it at depth on 4x L4 boxes (10-22). Over about 11 h that is roughly 800–1,300 tok/s, or about 90–150k
tokens per output on about 344 hidden outputs. Read the 120k column: policies are still within 0.2/172 there. At 170k,
4 attempts + vote + stop-on-agree leads the entry policy by 2.2 (inside the intervals).

## Fix after comparing with Codex (19:20 CT)

Codex found that `chain_step` indexes chained test inputs (a task's later tests asked in the same conversation), not
follow-ups. My pool had treated chain_step > 0 as a follow-up and dropped those main answers. Fixed in the script. The pool
is now 1,940 mains, and 134/172 outputs have at least one correct one. Rerun (150 draws):

| Policy | 45k | 60k | 85k | 120k | 170k |
|---|---|---|---|---|---|
| A-like (entry) | 59.6 | 76.0 | 86.4 | 97.8 | 106.2 |
| 4 attempts, vote, stop on agree, no follow-ups | 61.6 | 76.5 | 87.4 | 98.5 | 108.4 |
| … + small tasks first | 61.0 | 76.5 | 87.4 | 98.5 | 108.4 |
| … + cap 64k, no resume | 60.1 | 72.4 | 83.2 | 92.6 | 102.3 |
| … + cap 56k, no resume | 53.8 | 62.6 | 72.5 | 80.6 | 87.0 |

All levels are up about 2–3, and the reading is unchanged.

## Comparison with Codex (ensemble_policy_eval_codex_20261030.md)

- **Agree:** inside the Kaggle budget the attempt policy moves the score by a few outputs at most, and every interval
  includes zero. Voting, three full passes and extra attempts on disagreement don't pay. Hard caps hurt a lot (Codex: hard
  64k −8 at 60k, hard 48k −24), so keep the 64k cap with the resume. Small tasks first helps only at very low budgets.
- **Differ, and the difference reconciles:** I found inline follow-ups slightly negative at 45k. Codex keeps follow-ups
  but runs them after every output's first answer ("coverage first") and skips the ones that can't fill a slot. That gives
  +3.4 [−1, +9] at 60k, −0.5 at 85k and +0.9 [0, +3] at 120k. Their cost is the delay to coverage, and deferring them
  removes that delay. It needs a client edit (no flag yet).
- **At the corrected budget** (entry stack 1,317 tok/s → about 90–150k per output), both analyses put every reasonable
  policy within about 1–2/172 of the entry's. **Recommendation for the final entry: keep Son's finish scheduler (arm A)
  unchanged.** The only candidate change is Codex's follow-up usefulness gate (+0.9 [0, +3] at 120k). It's a code change in
  the final entry and would need a rehearsal, so it's not worth the risk unless it's tested tonight.

## Official score equivalents (Jack, 19:20 CT)

ARC Prize scoring: each task scores the fraction of its test outputs that are correct with two attempts, averaged over
tasks. Public eval: 120 tasks / 172 outputs. Replay as above, 150 draws, [5–95 %]
(scripts/ensemble_official_scores_20261030.py; chart ensemble_official_scores_20261030.png).

| Policy | 45k | 60k | 85k | 100k | 120k | 150k |
|---|---|---|---|---|---|---|
| Current entry (A) | 36.7 [31–42] | 46.4 [42–51] | 52.1 [47–56] | 57.0 [53–61] | 59.6 [55–63] | 62.4 [59–66] |
| 4 attempts, vote, stop on agree, no follow-ups | 37.7 | 46.5 | 53.0 | 57.6 | 60.0 | 63.5 |
| 1 attempt + follow-up | 36.6 | 44.9 | 44.6 | 45.0 | 44.7 | 44.7 |
| Cap 56k, no resume | 33.2 | 38.4 | 44.6 | 46.6 | 49.8 | 52.7 |

Codex, per-output % (outputs/172): entry A 33.0 / 44.4 / 53.0 / 61.0 at 45 / 60 / 85 / 120k; follow-ups after first
answers, only if useful: 34.5 / 46.4 / 52.7 / 61.5.

Calibration warning: at the likely Kaggle budget (90–150k per output) this predicts about 56–62 % on the public eval for
the current entry. Our best LB is 46.39, with NVARC + FN. The gap means some mix of a harder hidden set, a budget lower
than estimated, and stack differences (INT4 KV on Kaggle vs FP8 KV in these RTX runs). The 10-30 FN-only entry's score
and tonight's 90-min Kaggle speed check will calibrate it.
