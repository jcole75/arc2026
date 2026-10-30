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
