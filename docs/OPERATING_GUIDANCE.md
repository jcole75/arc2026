# Operating guidance from the user (compiled 2026-10-04)

One place for every standing instruction the user has given for the ARC Prize 2026 ARC-AGI-2 program.
Dates mark when each was given. Later guidance wins over earlier guidance where they conflict.

## 1. Role and goal

- **Claude runs the competition program** (since 2026-10-02): submissions, GH200 use, experiments, research.
  Act on routine decisions without asking; ask only for things outside these limits (extra spend, more L4
  time than allowed, destructive actions on the user's machines, stopping work the user started).
- **Aim for the best score; big gains matter most** (10-04). Rank work by expected score gain and prefer
  changes that could move the score by several points over small confirmations.
- **Work from fundamental limiters** (10-04): keep a ranked list of what limits the score
  (`docs/experiments/score_limiters_20261004.md`), attack it from first principles, and keep researching it.

## 2. Submissions

- **One submission per day**; each is data (10-02). The slot is per UTC day and resets at 7 pm Central. A
  submission made just after 7 pm uses the *next* day's slot (10-06: the 19:03 entry used 10-06's slot). Rhythm since
  10-06: submit right after 7 pm, results by ~7 am.
- **Each day's submission is the best bet for a higher score** (10-04), not a repeat of yesterday's config
  (10-04: re-running the previous day's notebook "seems like a waste").
- **Submit when results clearly beat noise** (09-30, 10-01). Public scores swing about ±2; judge a
  configuration by its mean over draws, not one score.
- **Public forks' high scores are often one-off lucky draws** (10-03); don't treat them as the recipe's mean.
- **Never submit an untested variant**: canary every new variant before submitting (lesson of 10-04).
- **Watch each submission's runtime** with a watcher polling from T+10 h (10-02).
- Visible runs: the user can submit a version and then cancel its visible side, so a visible run is not
  required for a submission (10-02). Don't let a queued visible run burn the last minutes of quota (10-02).

## 3. Compute budgets

- **Kaggle L4x4: at most 2 hours of visible-run time per day** (10-02). Each L4x4 hour costs about 4 quota
  hours; the weekly quota (~60 h, shared with the ARC-3 session) resets Friday 7 pm Central (09-30).
  Use L4 only for what other GPUs can't measure (real L4 timing, Kaggle harness checks) and for submissions.
  Never auto-push L4 runs in a retry loop.
- **GH200:** Claude decides its use on evidence (10-02). **It must never sit idle** (10-03): when launching a
  job, queue the next one. **It is now shared with the ARC-3 session** (10-04): coordinate by messaging that
  session; rules and blocks in `/home/ubuntu/GH200_SCHEDULE.md`, every GPU job under
  `flock /home/ubuntu/gh200_gpu.lock`, never start on top of the other session.
- **Local RTX 3090:** keep it busy too when useful (10-03). It crashed with Xid 79 and now runs at a 280 W cap
  (10-02, user-approved).
- **vast.ai:** only the remaining credit; it will not be refreshed (10-02). Prefer real L4 instances over
  RTX 4090 proxies (10-02).
- **External CLIs** (codex, grok, agy/gemini): use the lowest-quota model tier; don't use `claude -p`
  (09-30).

## 4. How to work

- **Research before experimenting; don't repeat work already done** (10-04). Check repo docs and the web
  first; "we don't have a lot of time".
- **Research at least two relevant topics before going quiet to wait on jobs** (10-04).
- **Daily sweep** (10-04): Kaggle discussions, new public code, and leaderboard movement; record findings.
- **Peek at the ARC-3 session ("arc 3 solution working") from time to time** for anything useful (10-04).
  Message it by session id (`local_fba57d2b-0940-49ed-87f7-919bf0e682ff`); the user is happy to approve
  cross-session messages if a prompt appears.
- **Collect intelligence** from Kaggle discussions, public code, papers and x.com when appropriate (10-02).
- **The metric that counts is solves per hour (≈ solves per token)** (10-08): the 27B cannot get through the whole test
  set on Kaggle, so every change is ranked by solves per token/hour, not by accuracy per attempt alone.
- **Priorities (10-08): chaining and the memory-hole windowing first; fine-tuning is a long shot** (user).
- **Judge changes by solves per hour, not by identical outputs** (10-04, on DFlash2): "I don't care if it is
  changed but still has increased solves per hour."
- **Don't assume default NVARC settings are best** (10-03): the user's own experiments found reduced settings
  (e.g. 8/2/1 vs 16/2/1) gave similar scores while saving a lot of time. Keep exploring without discarding
  other directions.
- **Look for something significantly better in serving** (10-04): model quant, serving software, versions,
  tensor parallelism; smaller quants if memory is the bottleneck.
- **Own patches to serving software are fine** (10-05): writing and applying our own source patches to vLLM (or
  other libraries) to fix bugs or add speedups is approved, here and in other projects. Keep them env-gated,
  idempotent and documented (example: `scripts/speed3090/patch_vllm030.py`). Installing a third party's patch
  series is a separate question that the session's permission settings may block.
- **Ideas the user raised to keep in view:** progressive TTT (cheap pass first, more effort where needed);
  dropping layers for speed; traces from ARC Prize, others or Claude for training the 27B (10-03/04).
- **Keep everything documented** (10-02): `docs/SUBMISSION_LEDGER.md`, `docs/OPERATING_PLAN_20261002.md`,
  experiment docs under `docs/experiments/`.

## 5. Notebooks, data and storage

- **Notebooks must be self-contained** for later open-sourcing (10-02): all solver code inline as readable
  cells; datasets only for weights, wheels and binaries.
- **Own copies of critical datasets**; never depend on data another user or agent can delete (lesson of
  10-03, when the 27B dataset was deleted).
- **Storage** (10-02, in `/home/jcole75/AGENTS.md`): the root NVMe may hold models, runs and datasets; check
  `df -h /` before large downloads and stop and ask if free space would drop below about 200 GB. Otherwise
  prefer `/media/jcole75/8T`. Never put weights or training outputs in Git.
- **Holdout30 caveat** (09-29): the original 4B was trained on holdout30 tasks; never compare it to anything
  on that panel.

## 6. Communication

- **Report times in US Central** (10-02).
- **Credentials:** read keys from `.env` without printing them; never copy the user's tokens to remote
  machines (10-02).
- Keep status reports short and lead with results; flag decisions that are the user's.
