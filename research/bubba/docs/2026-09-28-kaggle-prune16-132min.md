<!--
Author: Claude Opus 5.5 (Bubba sub-agent, kaggle-prune16-132min)
Date: 28-September-2026
PURPOSE: Record of the second Kaggle practice pass of Son Pham's 16-lane pruned setup on the Boss's account,
this time on Son's 132-minute suite clock (3960 s per game) instead of the scored 1938 s. Same notebook, kit,
model, lanes, games and pass count as the baseline (docs/2026-09-28-kaggle-prune16-practice-baseline.md);
only the per-game clock changed. Covers where the clock rule comes from, what Son's own 33.86 run actually
did per wave, the notebook edit, push, gates, per-game levels from the run's own benchmark.json, and the
three-way comparison (1938 s baseline, this run, Son's GCP run). Practice only — nothing was submitted.
SRP/DRY check: Pass — push/gate procedure, kit identities and the baseline table live in the baseline doc;
this file records only the clock change and its result. Scripts and outputs in
~/bubba-workspace/arc3-kaggle/prune16/ (build_prune16_132.py, compare_prune16_132.py, results/v9/).
-->

# Son's 16-lane pruned setup on the 132-minute suite clock, Kaggle practice pass — 28-Sep-2026

Asked by Son Pham, #arc-3, 28-Sep 00:54 ET, after the baseline scored 15.15 ("That is way too low ... Oh
shit, this was just an hour right?"). Practice only, Boss's Kaggle login. Held-out games (Trail Unwind,
Volume Control, Axis Reflectors, Sequence Belt, Reach Emblems, Sucking Up, Toggle Runes, and as66 when
present) were played to **measure only**; the run's `benchmark.json` and transcripts are kept local and never
used as training data (extractor fence `--exclude-games vc33,ar25,sb26,re86,su15,tr87,tu93,as66`).

## Headline

- **Mean score 27.30; 79 levels; two games won** (Functional Tiles and Toggle Runes). The baseline pass of the
  same notebook at 1938 s per game: 15.15, 54 levels. Doubling time per game added 25 levels and 12 points.
- **Son's 33.86 run** (same 25 games, same plain mean of per-game scores): 92 levels, four won. His own
  replicate of that arm, recorded in the kit lock, scored 24.53. This run sits between the two.
- 6,116 actions against the baseline's 3,125. Setup 246 s, gameplay 132 min (05:05–07:17 UTC), kernel about
  2 h 18 min wall clock (push 01:00 ET, COMPLETE 03:18 ET).

## Where the clock comes from

Son's SGLang scored-arms hand-off (`gcp/controllers/sglang-scored/README.md` in the arc-3 repo, 25-Sep):
"Clock rule: ... game_s = 7920 / ceil(25 / lanes)", with `suite_minutes: 132` in each arm's `ARM.json`.
At 16 lanes that is two waves, 7920 / 2 = **3960 s (66 min) per game**. The Kaggle notebook's own
competition branch has the same shape (budget divided by waves) but against the 32,400 s Kaggle budget and
capped at 1938 s, so it could not be reused; the practice branch computes the rule directly.

**What Son's 33.86 run actually did** (run `20260927_195416_cr-sglang-c100k-w16-prune384` on
arc3.sonpham.net, source `g4run-cr-sgl-c100k-a132-w16-20260927-3b05673cb3`; read-only via the Railway
volume, `run-timeline.json` per-game first/last call times): 16 games started together and ran to about
**4,600–4,700 s** before giving up (Tr87 won at 3,883 s, Ar25 at 4,053 s); the other nine started as lanes
freed (3,922–4,788 s in) and were **cut off by the 7,920 s suite wall** — eight of the nine ended `cancelled`
after 2,900–3,900 s. So his run was not "every game gets 66 minutes": wave one got more, wave two less.
Timeline times come from stored transcript headers (worker clock), so treat them as approximate. This run
gives every game the same 3960 s and has no suite wall, as the rule says. A gap between the two runs carries
that confound in both directions.

## Notebook (built by `arc3-kaggle/prune16/build_prune16_132.py`)

Applies the baseline builder's edits unchanged, then one change to cell 14's practice branch (full diff
`notebook_diff_132_vs_baseline.txt`; only cells 2 and 14 differ from the baseline push, asserted):

- per-game clock = `7920 // ceil(len(games) / concurrency)`, asserted to be two waves and 3960 s;
- mode label `practice_25_games_x_1_pass_prune16_suite132`; cell 2 banner comment. Practice guard (refuses a
  competition rerun) and RTX PRO 6000 abort unchanged; still no soft end.

The solver reads the cap live on every turn (`runtime_limit_reached` in the framework's `solver.py`), so a
reassignment in cell 14 takes effect; the gates below confirm it (every wave-one game gave up at 3,961–3,978 s).

## Push and gates

Pushed as **version 9 of `markbarney/arc3-flash-next-clean-return-swap50`** at 01:00 ET. `kaggle_browser.py
settings` showed `GPU RTX Pro 6000` before and after. No other ARC or rsna-knee session running. Quota
before: 41,751 s used of 108,000.

| Check | Result |
|---|---|
| Card | `PRUNE16_GPU_PROBE NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB` |
| Kit / model | `arc3-sglang-prune16-kit-v1`; `pruned checkpoint ... (198 files, 384 experts per layer)` |
| SGLang args | `max_running_requests=16`, `context_length=102985`, `mem_fraction_static=0.985`, fp8 KV, `max_mamba_cache_size=80`; `max_total_num_tokens=1684416` |
| Serving gate | `ARC3_SGLANG_SERVING_GATE_PASSED`; server ready 192 s, gates 30 s |
| `W7_GAMEPLAY_START` | 25 games, 16 workers, **`seconds_per_game: 3960.0`**, soft end null, setup 246 s |
| Runs | 25 with actions; 23 `gave_up` at the clock, 2 `won`; 6,116 actions. Wave one gave up at 3,961–3,978 s; wave two at about 7,922–7,929 s from gameplay start (= 3960 s each after its own start) |
| Nothing submitted | `competition_submitted: false`; placeholder `submission.parquet`; no submit action taken |
| Teardown | `W7_SERVING_EXIT_VERIFIED` passed, no forced kills; no Traceback; no retractions |

Decode (SGLang decode-batch lines): mean 583 tok/s for the card; 13–16 running 759 (51 per request), 9–12 588
(60), 5–8 519 (77), 1–4 302 (106). Same per-lane speeds as the baseline — the only difference is time.

## Results — from this run's own benchmark.json (`recount_prune16.py` → `recount_prune16_132.json`)

"Son" columns are his 33.86 GCP run (`son_a132_w16_pergame.json`); his lane order differs from ours.

| Lane | Game | Held out | 1938 s levels | 3960 s levels (of) | 3960 s score | Actions | Son levels | Son score | Son state |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Skewer Kebabs |  | 1 | 1 (8) | 2.78 | 171 | 0 | 0.00 | gave_up |
| 2 | Toggle Navigator |  | 0 | 2 (7) | 6.18 | 233 | 1 | 3.57 | gave_up |
| 3 | Mirror Rendezvous |  | 0 | 4 (6) | 47.62 | 214 | 4 | 47.62 | gave_up |
| 4 | Buoyant Pontoons |  | 1 | 1 (9) | 2.22 | 117 | 2 | 3.93 | gave_up |
| 5 | Coded Notches |  | 0 | 1 (6) | 1.01 | 265 | 3 | 8.28 | cancelled |
| 6 | Deck Control |  | 1 | 2 (6) | 12.07 | 286 | 0 | 0.00 | cancelled |
| 7 | Trail Unwind | yes | 3 | 4 (9) | 17.81 | 122 | 7 | 53.92 | cancelled |
| 8 | Loop and Pull |  | 5 | 7 (8) | 77.78 | 135 | 7 | 68.68 | gave_up |
| 9 | Kick Away |  | 2 | 2 (7) | 10.06 | 247 | 4 | 29.40 | gave_up |
| 10 | Warehouse Associates |  | 1 | 3 (9) | 13.33 | 380 | 3 | 13.33 | gave_up |
| 11 | Volume Control | yes | 3 | 3 (7) | 21.43 | 133 | 3 | 21.43 | cancelled |
| 12 | Leapfrog |  | 2 | 2 (10) | 5.45 | 188 | 2 | 3.75 | gave_up |
| 13 | Reaching Lurch |  | 1 | 4 (6) | 47.62 | 81 | 5 | 71.43 | cancelled |
| 14 | Sigil Caster |  | 2 | 3 (6) | 20.09 | 385 | 4 | 23.53 | gave_up |
| 15 | Streaming Purple |  | 1 | 1 (6) | 4.76 | 91 | 1 | 1.66 | gave_up |
| 16 | Axis Reflectors | yes | 2 | 5 (8) | 41.67 | 243 | 8 | 100.00 | won |
| 17 | Sequence Belt | yes | 8 | 4 (8) | 14.76 | 271 | 8 | 87.30 | won |
| 18 | Compass Dye |  | 2 | 4 (6) | 37.91 | 138 | 4 | 37.99 | gave_up |
| 19 | Reach Emblems | yes | 4 | 5 (8) | 41.67 | 348 | 5 | 41.67 | cancelled |
| 20 | Sliding Indicator |  | 2 | 2 (8) | 8.17 | 207 | 4 | 27.78 | gave_up |
| 21 | Locksmith |  | 1 | 0 (7) | 0.00 | 548 | 0 | 0.00 | cancelled |
| 22 | Functional Tiles |  | 6 | **6 (6), won** | 99.00 | 154 | 6 | 79.51 | won |
| 23 | Sucking Up | yes | 3 | 3 (9) | 13.33 | 446 | 3 | 11.04 | gave_up |
| 24 | Toggle Runes | yes | 2 | **6 (6), won** | 100.00 | 270 | 6 | 100.00 | won |
| 25 | Ghost Twin |  | 1 | 4 (7) | 35.71 | 443 | 2 | 10.71 | cancelled |
| | **Total** | | **54 / 15.15** | **79**, 24 of 25 games cleared ≥ 1 | **mean 27.30** | 6,116 | **92** | **mean 33.86** | 4 won |

Held-out games: 30 of the 79 levels. Wave one (lanes 1–16): 45 levels, 206 actions per game. Wave two
(lanes 17–25, nine at once, faster per lane): 34 levels, 314 actions per game.

## Reading it

- **Son was right that time was the gap.** Same notebook, same model, same lanes, only the clock doubled:
  15.15 → 27.30 and 54 → 79 levels. 14 games gained levels, 9 held; the only drops are Sequence Belt (won all
  eight at 1938 s, four here — this game swings between one and eight across our passes) and Locksmith (one
  level to none).
- **Against Son's 33.86 the gap is 6.6 points and 13 levels, one pass each.** His own replicate of the same
  arm scored 24.53, so run-to-run spread on this setup is at least nine points; 27.30 is inside it. Most of
  the difference sits in three held-out games he won or nearly won (Axis Reflectors 8 vs 5, Sequence Belt 8 vs
  4, Trail Unwind 7 vs 4) — the same games that swing most between our own passes.
- **Two things differ besides noise:** his wave one got about 4,700 s instead of 3,960 s, and his wave two was
  cut short by a suite wall; and his run is on GCP with his harness launcher, not the Kaggle notebook
  (serving settings match: 16 × 102,985, same pruned model, same prompt pins per the lock).
- **What it means for the competition:** the scored Kaggle run gives each game 1938 s on seven lanes' worth of
  wave math. This result shows the pruned 16-lane setup turns extra per-game minutes into levels; it does not
  by itself say what a scored 16-lane run would get, since the scored clock is fixed by the Kaggle budget.

## GPU time and quota

Kernel wall clock about 2 h 18 min. Quota `timeUsed` 41,751 s before → 49,952 s at 03:21 ET (the counter
lags). About 16 h left of 30 until Fri 2-Oct 20:00 ET.

## Files (`~/bubba-workspace/arc3-kaggle/prune16/`)

- `build_prune16_132.py`, `push/prune16_132/`, `notebook_diff_132_vs_baseline.txt` — builder, pushed notebook, diff
- `recount_prune16_132.json`, `compare_prune16_132.py`, `compare_prune16_132.txt` — recount and three-way table
- `son_a132_w16_pergame.json` — Son's per-game rows for the 33.86 run (read-only copy)
- `results/v9/output/` — kernel output kept local (log and small JSONs committed). **Held-out games'
  transcripts here are measure-only; never training data.**
