# Parallel L4×4 sweep plan if we join the team (drafted 2026-10-18)

Goal: with up to 7 Kaggle L4×4 sessions, replace one-leaderboard-probe-per-day with ~6 full-length runs per day scored
offline, then send only the winners to the leaderboard. Base config = the 10-19 entry
(`arc2-n16-auto-nvarc-inf16-v030`: n16, auto KV, host tier 32 GB, smallest-first, chain, follow-up, slot fix, NVARC
1800 s/key, 16 inference + 16 rescoring augs, DFS 1080 s, 32 train augs, 27B cap 102400).

## Step 0 — validation-mode notebook (build before the merge, ~half a day)
A Kaggle notebook only sees the small visible test set unless it is submitted, so the sweep needs a mode that:
- reads the public eval120 challenges (public data, attached as a dataset) instead of the visible test file;
- **scales the clock to the hidden set**: hidden ≈ 2× eval120 outputs ([[simulate-at-kaggle-attempt-count]]), so each
  arm gets ~half the 12 h wall (~5 h 40 min of solver time, same NVARC:27B split as the entry);
- scores `attempt_1`/`attempt_2` against the eval120 solutions inline, and writes `score.json` + per-output records
  (tokens, finish reason, which source answered which slot) to the output;
- is otherwise byte-identical to the submission notebook (`build_notebook.py --validation-eval120`; `--compare` the
  diff against the submission build must show only the input/clock/scoring cells).
Calibration: run the 39.31 notebook in validation mode on day 1 as arm A0, so offline scores can be compared with LB.

## Why token caps are in the sweep (offline evidence, 10-18)
Kaggle runs are coverage-limited (the 27B reaches ~57–68% of hidden outputs after NVARC), so what matters is
**solves per token**, not solves per output. Truncating our saved eval120 xhigh runs at lower caps:

| run (attempt 1) | cap | solves kept at 48k / 64k / 80k / 100k | tokens spent (64k / 80k) | solves per M tokens 48k / 64k / 80k / 100k |
|---|---|---|---|---|
| n24 fp8 chain seed 2 (10-13), 102k cap | 102k | 42 / 53 / 60 / 63 | 82% / 92% | 6.22 / 6.53 / 6.54 / 6.32 |
| vLLM 0.30 default full (10-08), 245k cap | 245k | 32 / 48 / 57 / 61 | 76% / 87% | 4.28 / 5.24 / 5.46 / 5.36 |
| low effort (10-11), 245k cap | 245k | 13 total | — | 2.6–2.9 (low effort is not the lever) |

- No solve in the 245k run needed more than 100k tokens; the solves-per-token curve is flat between 64k and 100k
  (+3–4% at 64–80k) and falls off below 48k. Expected gain from the cap alone: small (~+1–2 27B solves).
- The bigger possible effect is **memory**: shorter maximum contexts mean less KV cache per stream, which may let n20–24
  run without the preemption thrash that sank n24 (28.61/34.86) and n32 (31.94). That only shows on a real L4 run.
- Truncation is an approximation (a capped model may answer early, or waste the cap without answering); the sweep
  measures it directly.

## Day 1 sweep (6 arms + 1 session for the daily submission canary)
| arm | change from the base | question |
|---|---|---|
| A0 | the 39.31 notebook, validation mode | calibrates offline vs LB |
| A | base (10-19 entry) | does 16/16 NVARC aug help? (LB answer arrives the same day) |
| B | 27B cap 80k | cap alone |
| C | 27B cap 64k | cap alone, deeper |
| D | cap 64k + n24 | does the shorter context let more streams fit? |
| E | NVARC 32 inference + 32 rescoring augs | more NVARC augmentation (time cost on the 27B) |
| F | NVARC 32 → 64 train augs or 2400 s/key | more NVARC training |
Drop A0 if the 10-19 LB score and A's offline score already agree well enough to calibrate.

## Day 2
- Combine the winners (e.g. best cap × best NVARC), plus a second seed of the top two arms (offline noise on 172
  outputs is about ±3 outputs; we need that bound before trusting a 1–2 point difference).
- Submit the best offline config (one entry per UTC day; canary 8/8 before submitting, never resubmit on error).
- Day 3 onward: same loop, narrowing (cap 72k/56k, n20, NVARC time split).

## Before merging (user / team)
- Kaggle team-merge deadline; the combined count of submissions made so far must be within Kaggle's limit.
- How the merged team divides its daily submission; whose pipeline gets which days.
- Datasets: share our private weight/wheel datasets with the teammates' accounts (storage ~64 GB left; no deletions
  without the user's go-ahead).
- Quota: each extra account brings its own L4 hours; ARC-3 keeps ours.
