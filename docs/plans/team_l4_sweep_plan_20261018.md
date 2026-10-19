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

## Cap × concurrency rule (user, 10-18)
A lower cap pays mainly through concurrency: streams × (cap + prompt) must fit the KV pool (~1.9M tokens: ~59k/stream at
32 with FP8 KV; auto KV is already FP8) or the server preempts and thrashes (n24 at 102k: 360 tok/s with 418 preemptions
on the full-length vast L4 run, no better than n16's ~370). Pairs: 100k↔n16, 80k↔n20, 64k↔n24, 48k↔n32. Rough model for
64k/n24 if preemption-free at ~450 tok/s: ×1.22 throughput ×1.22 outputs per token ×0.84 solves kept ≈ +25% 27B solves
(~+2–3 LB). Estimates only; the sweep measures them.

## Day 1 sweep (6 arms + 1 session for the daily submission canary)
| arm | change from the base | question |
|---|---|---|
| A0 | the 39.31 notebook, validation mode | calibrates offline vs LB |
| A | base (10-19 entry) | does 16/16 NVARC aug help? (LB answer arrives the same day) |
| B | 27B cap 80k + n20 | cap paired with the stream count that fits the KV pool |
| C | 27B cap 64k + n24 | same, deeper (main bet) |
| D | 27B cap 48k + n32 | same, deepest |
| E | NVARC 32 inference + 32 rescoring augs | more NVARC augmentation (time cost on the 27B) |
| F | NVARC 32 → 64 train augs or 2400 s/key | more NVARC training |
Drop A0 if the 10-19 LB score and A's offline score already agree well enough to calibrate.

| G | Flash-Next prune25 + MTP-3 at a 64k/48k context, as many streams as fit (60-min speed canary, not a full arm) | does the lower cap lift Flash-Next past ~85% of 27B tok/s? |

### Flash-Next at lower caps (user, 10-18)
Same eval120 outputs, GH200 runs truncated at the cap (tokens nearly equal per pair):

| cap | 27B (shared 115 / 172) | Flash-Next prune25 (115) | prune12 (172) | unpruned (172) |
|---|---|---|---|---|
| 64k | 41 / 53 | 47 | 52 | 63 |
| 80k | 46 / 60 | 51 | 64 | 77 |
| 100k | 48 / 63 | 53 | 73 | 83 |

Prune25 keeps ~+15% solves per token at 64k (single seed; prune12 shows none at 64k). It breaks even on Kaggle if its L4
throughput reaches ~85% of the 27B's at the same cap. Measured so far: prune25 150–250 tok/s, prune50 ~330 (KV
residency: 8 streams at ~78k) vs 27B 360–490, so the lower cap would have to roughly double it. Test G first (1 h);
promote Flash-Next to a full arm only if G reaches ≥ ~0.85× the 27B rate at the same cap.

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

## Compute sources after the merge (user, 10-18: teammates' Kaggle quotas + GCP L4×4s)
- **Teammates' Kaggle accounts:** each needs read access to our private datasets
  (`jcole75/qwen38-27b-nvfp4-hf-snapshot-v2`, `jcole75/vllm0300-cu130-py312-wheelhouse`,
  `jcole75/arc2026-qwen38-opencode-runtime`; public sources are fine as is). Sharing is a dataset setting the user
  changes (or the teammate forks a copy into their own storage). The validation notebook then runs unchanged under
  their account; outputs come back via `kaggle kernels output` with their token, or they share the output.
- **GCP L4×4 (g2-standard-48, 4× L4 24 GB):** not a Kaggle session, so the notebook needs a small runner: pull the
  pinned Kaggle docker image if accessible (else a matching CUDA 13 / Python 3.12 image), mount our local dataset copies
  (`/media/jcole75/8T/arc2026-models`, wheelhouse, runtime, NVARC 4B) and the competition files at the `/kaggle/input/...`
  paths, and run the notebook with papermill. Same notebook bytes → comparable to Kaggle runs. Validate once against
  a Kaggle validation run of the same arm (scores and NVARC duration) before trusting GCP numbers.
- Smoke test of validation mode: `jcole75/arc2-val120-smoke-v030` (fast NVARC, clock ×0.17), pushed 12:50 CT 10-18;
  watcher unit `arc2-val120-smoke` → `work/submission_watch/val120_smoke_20261018.log`.

### Smoke result (10-18 14:08 CT, 74 min of L4×4)
- Validation mode works on Kaggle: hidden-rerun path on eval120, NVARC receipt (120 tasks, 172 queries, 104 non-zero
  grids), valid submission, inline score. **Fast NVARC (180 s/key, 16/16 inference/rescore augs, 8 train augs) alone:
  25/172 pass@2, 16.81% per task; NVARC phase 4,433 s.**
- The 27B did not start: the hidden path launches it only with ≥ 4,200 s left (2,911 s remained at ×0.17). Fixed gate,
  not scaled; irrelevant at ×0.5 unless NVARC runs past 17,400 s. The 27B side in hidden mode is not yet exercised —
  the first real arm (A0) does that.
- Calibration of the ×0.5 clock still rests on A0 vs the 39.31 LB (the smoke's NVARC settings differ from any scored
  entry, so its duration cannot be compared with hidden runs).

### 10-18 19:30 CT — quota reality check (changes the capacity math)
- Kaggle bills ~4 GPU-hours per L4×4 session-hour again (user). Per account: 60 h/week ≈ 15 L4×4 hours ≈ two 6 h
  validation arms. Our pool: 57:04/60 used after A and C ran ~1.8 h each and were stopped (no results); the rest of
  this week is free resubmissions of completed notebook versions only (no canaries), keeping ARC-3's ~1 h.
- After the merge: 7 teammate accounts ≈ 14 arms/week (~2/day), so **GCP L4×4 is the main sweep engine** and Kaggle
  quota goes to canaries. Consider ×0.33 clocks for screening arms (4 h) and ×0.5 only for finalists.
- Cap × concurrency and adaptive admission: test thrash behavior on the GH200 with an L4-sized KV pool first.
