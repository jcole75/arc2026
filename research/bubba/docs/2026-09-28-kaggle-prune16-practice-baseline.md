<!--
Author: Claude Opus 5.5 (Bubba sub-agent, kaggle-prune16-baseline)
Date: 28-September-2026
PURPOSE: Record of the first Kaggle practice pass of Son Pham's "16 lanes" setup on the Boss's account:
his scored SGLang notebook (the 8.23 submission) with only the serving kit switched to the prune16 kit
(Flash-Next pruned to 384 of 512 routed experts per layer, 16 slots x 102,985 context), 16 player lanes,
all 25 public games, one pass, the scored 1938 s per-game clock, no soft end. What each of Son's kits is
and which pairs with the pruned model, the exact notebook edits, push, log gates, setup time, decode
speed, per-game levels and score from the run's own benchmark.json, and a comparison with our two
earlier 25-game practice passes (arm E) and Son's GCP numbers. Practice only — nothing was submitted.
SRP/DRY check: Pass — push/gate procedure is docs/2026-09-24-kaggle-bottom7-arms-round2.md and the
kaggle-browser skill; the 25-game run shape and why the 900 s soft end must go are in
docs/2026-09-24-kaggle-streamer-25.md. This file records only the prune16 configuration and its result.
Scripts and outputs in ~/bubba-workspace/arc3-kaggle/prune16/.
-->

# Son's 16-lane pruned setup, Kaggle practice pass on all 25 games — 28-Sep-2026

Asked by Son Pham, #arc-3, 27-Sep 23:09 ET ("The one with 16 lanes"). Practice only, Boss's Kaggle login.

Held-out games in the 25 — Trail Unwind, Volume Control, Axis Reflectors, Sequence Belt, Reach Emblems,
Sucking Up, Toggle Runes (and as66 when present) — were played to **measure only**; their transcripts are
never training data (extractor fence `--exclude-games vc33,ar25,sb26,re86,su15,tr87,tu93,as66`). The run's
`benchmark.json` holds their action histories and is kept local, not committed.

## Headline

- **Mean score over the 25 games: 15.15; 54 levels; two games won** (Sequence Belt, all eight levels, and
  Functional Tiles, all six). Our two earlier 25-game passes of arm E (vLLM, seven lanes, same 1938 s
  clock, different prompt) scored 15.05 and 12.34, also 54 levels each.
- **Setup 256 s (about 4 minutes)** from notebook start to first game, as Son's chart said — against
  about 19 minutes for the vLLM notebooks. Server ready 204 s after launch.
- **Gameplay 65 minutes** (two waves: 16 then 9) against arm E's 129 minutes (four waves of seven).
  Whole kernel about 80 minutes wall clock.
- Per-lane speed is lower with sixteen sharing the card: about 51 generated tokens/s per request with 13–16
  running, about 75 with 5–8. Games averaged 125 actions against arm E's 165–171 in the same 1938 s.

## Which kit is which (from the lock and setup files)

| Dataset | Serve (lock) | Model | Notes |
|---|---|---|---|
| `arc3-sglang-jprime-kit-v1` (01:39 UTC) | 7 slots × 102,985, mem 0.985, FP8 KV | unpruned Flash-Next | the kit the scored 8.23 SGLang notebook attaches |
| `arc3-sglang-prune16-kit-v1` (02:25 UTC) | 16 slots × 102,985, mem 0.985, FP8 KV, Mamba cache 80 | pruned 384 experts, from **`arc3-flashnext-prune384-v1`** (one dataset, marker `prune384-manifest.json`) | lock `prune.source_run`: `g4run-cr-sgl-c100k-a132-w16-20260927-3b05673cb3 (33.86) / replicate 24.53` |
| `arc3-sglang-jprime-kit-p16-v1` (02:40 UTC) | same 16 × 102,985, Mamba 80 | **also pruned** (384 kept, same mask hash) but expects the checkpoint split over `arc3-flashnext-prune384-a-v1` and `-b-v1` | those two datasets return 403 to markbarney — not shared (or not yet uploaded) |

So both 16-lane kits are pruned; neither is an unpruned 16-lane kit. Only prune16-kit is servable from the
Boss's account today, and it names the exact GCP arm Son's 33.9 comes from. The pruned dataset was checked
complete before pushing: all 198 files the lock lists are present with the lock's sizes (`prune384_listing.txt`).

Pruned model (receipt): 512 → 384 routed experts per layer, target and NEXTN draft (`mtp_pruned: true`),
196 rewritten weight files + 10 unchanged FP8 PLE shards (from `arc3-flashnext-ple-fp8-v1`), mask
`freq_250_mtp.pt` per the setup docstring. How the kept experts were chosen, and on what traffic, is not
documented in anything shared — only the mask's file name and hash.

No newer Son notebook for the 16-lane setup is visible: the team Submissions page (Playwright, Boss's
cookies) lists nothing newer than the 8.23 SGLang run, ten guessed slugs return 403, and a fresh pull of
`sonphamorg/arc3-flash-next-clean-return-sglang` is byte-identical to the 23:10 pull.

## Notebook (built by `arc3-kaggle/prune16/build_prune16.py`)

Son's SGLang notebook unchanged except these anchored edits (each asserted to match once; every other cell
asserted identical; full diff `notebook_diff_vs_son_sglang.txt`):

- Cell 2: **practice guard added** (Son's notebook has none — it only branches on the rerun flag): refuses to
  run as a competition rerun; RTX PRO 6000 probe/abort (`PRUNE16_GPU_PROBE`).
- Cell 6 and kernel metadata: `jprime-kit-v1` → `prune16-kit-v1`; `arc3-flashnext-prune384-v1` added. Source
  bundle, runtime, FP8 PLE and serving parts a/b/c unchanged. (Cell 8 requires exactly one kit lock under the
  input root — the old kit had to go.)
- Cell 12: pool assert 7 × 102,985 → 16 × 102,985 plus asserts that the lock has 16 slots and a `prune`
  section; `bm.solver.concurrency` 7 → the lock's slot count (asserted 16); readiness `source_run` → the w16
  prune run; readiness tags `serving: sglang-prune16`, `prune: [512, 384]`.
- Cell 14: 900 s soft end removed (per-game clock 1938 s, the scored value, unchanged); one-pass guard;
  `PRACTICE_GAMES` print; mode label `practice_25_games_x_1_pass_prune16`; competition-branch wave count
  uses the lane count instead of a literal 7 (dead code in practice).

Everything that decides play is Son's: bundle `arc3-clean-return-swap50-20260919`, prompt pin `f21c3461…`,
tool schema `0fccbda7…`, 14-action clean return, 50% swap, time-only guidance.

**Offline readiness before push:** all code cells compile (top-level await allowed); lock pins checked (16
slots, pool = 16 × 102,985, FP8 PLE mode); all eight datasets list from markbarney; exactly one kit lock among
them; pruned dataset complete; recount script self-tested on arm E's file (reproduces 15.047).

## Push

Pushed as **version 8 of `markbarney/arc3-flash-next-clean-return-swap50`** (an existing kernel with the RTX
PRO 6000 saved; a fresh slug would have run on a P100) at 27-Sep 23:17 ET. Same docker image as Son's
notebook (asserted). `kaggle_browser.py settings` showed `GPU RTX Pro 6000` before and after. No other ARC or
rsna-knee session was running. Quota before: 37,582 s used of 108,000; refresh 3-Oct 00:00 UTC (Fri 2-Oct
20:00 ET). COMPLETE seen 28-Sep 00:38 ET.

## Gates (log and outputs of version 8)

| Check | Result |
|---|---|
| Card | `PRUNE16_GPU_PROBE NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB` |
| Kit | `/kaggle/input/arc3-sglang-prune16-kit-v1` |
| Pruned model loaded | `pruned checkpoint /kaggle/input/arc3-flashnext-prune384-v1 (198 files, 384 experts per layer)`; readiness `prune: [512, 384]` |
| SGLang args | `max_running_requests=16`, `context_length=102985`, `mem_fraction_static=0.985`, `kv_cache_dtype=fp8_e4m3`, `max_mamba_cache_size=80`, EAGLE 3 steps, served name `RadixArk/Qwen3.8-Flash-Next-NVFP4` |
| KV pool | `max_total_num_tokens=1684416` (≥ 16 × 102,985 = 1,647,760); weights 63.7 GB loaded in 72 s |
| Serving gate | `ARC3_SGLANG_SERVING_GATE_PASSED` (concurrent, vision, tool calls, tokenizer parity) |
| Setup timings | prefetch 130 GB at 1.1 GB/s; runtime unpack 9 s, verify 19 s; server ready 204 s; gates 31 s; setup subprocess 250 s; **setup to first game 256 s** |
| Readiness | lanes 16, context 102,985, input budget 94,281, prompt and tool-schema pins = Son's, `true_submission: false` |
| `W7_GAMEPLAY_START` | 25 games, 16 workers, 1938 s per game, soft end null |
| Gameplay | 03:32:10 – 04:36:56 UTC (23:32 – 00:37 ET), 65 min |
| Runs | 25 with actions; 23 `gave_up` at the clock, 2 `won`; 3,125 actions. (Each run's `final_wallclock_seconds` counts from gameplay start, not from the game's own start — wave-two games read near 3,880 s but each got the same 1938 s.) |
| KV pressure | peak full-token usage 0.79 (wave one); no retractions; queueing only during the startup gate |
| Nothing submitted | `competition_submitted: false`; `submission.parquet` is the notebook's one-row placeholder; no submit action taken |
| Teardown | `W7_SERVING_EXIT_VERIFIED` passed, no forced kills; no Traceback in the log |

**Decode speed** (SGLang decode-batch log lines during gameplay): mean 618 generated tokens/s for the card
(median 610). By concurrency: 13–16 running 766 tok/s (51 per request), 9–12 563 (60), 5–8 529 (75), 1–4 329
(108). Wave one (16 games) averaged 754 tok/s, wave two (9 games) 519. Speculative accept length ≈ 2.4.

## Results — from this run's own benchmark.json (`recount_prune16.py`)

Arm E columns are our two earlier 25-game passes (streamer prompt, vLLM, seven lanes, same 1938 s clock) —
a different prompt and server, so a reference point, not a controlled comparison.

| Lane | Game | Held out | Prune16 levels (of) | Score | Actions | Arm E pass 1 | Arm E rep 2 |
|---|---|---|---|---|---|---|---|
| 1 | Skewer Kebabs | | 1 (8) | 2.78 | 63 | 0 | 0 |
| 2 | Toggle Navigator | | 0 (7) | 0.00 | 124 | 1 | 1 |
| 3 | Mirror Rendezvous | | 0 (6) | 0.00 | 127 | 0 | 1 |
| 4 | Buoyant Pontoons | | 1 (9) | 1.02 | 79 | 2 | 1 |
| 5 | Coded Notches | | 0 (6) | 0.00 | 69 | 1 | 0 |
| 6 | Deck Control | | 1 (6) | 1.17 | 167 | 3 | 1 |
| 7 | Trail Unwind | yes | 3 (9) | 10.17 | 79 | 3 | 3 |
| 8 | Loop and Pull | | 5 (8) | 41.67 | 76 | 5 | 3 |
| 9 | Kick Away | | 2 (7) | 10.71 | 88 | 2 | 3 |
| 10 | Warehouse Associates | | 1 (9) | 2.22 | 210 | 1 | 1 |
| 11 | Volume Control | yes | 3 (7) | 17.47 | 130 | 3 | 3 |
| 12 | Leapfrog | | 2 (10) | 4.06 | 148 | 1 | 2 |
| 13 | Reaching Lurch | | 1 (6) | 4.76 | 23 | 2 | 1 |
| 14 | Sigil Caster | | 2 (6) | 2.07 | 170 | 1 | 3 |
| 15 | Streaming Purple | | 1 (6) | 4.76 | 37 | 1 | 1 |
| 16 | Axis Reflectors | yes | 2 (8) | 8.33 | 130 | 4 | 5 |
| 17 | Sequence Belt | yes | **8 (8), won** | 96.81 | 180 | 1 | 4 |
| 18 | Compass Dye | | 2 (6) | 11.57 | 91 | 2 | 2 |
| 19 | Reach Emblems | yes | 4 (8) | 26.07 | 323 | 4 | 4 |
| 20 | Sliding Indicator | | 2 (8) | 7.35 | 84 | 3 | 2 |
| 21 | Locksmith | | 1 (7) | 0.12 | 191 | 1 | 1 |
| 22 | Functional Tiles | | **6 (6), won** | 100.00 | 80 | 6 | 4 |
| 23 | Sucking Up | yes | 3 (9) | 13.33 | 113 | 3 | 2 |
| 24 | Toggle Runes | yes | 2 (6) | 8.68 | 162 | 3 | 4 |
| 25 | Ghost Twin | | 1 (7) | 3.57 | 181 | 1 | 2 |
| | **Total** | | **54**, 22 of 25 games cleared ≥ 1 | **mean 15.15** | 3,125 | 54 / 15.05 | 54 / 12.34 |

Held-out games: 25 of the 54 levels. Wave one (lanes 1–16, sixteen at once): 25 levels, 108 actions per game.
Wave two (lanes 17–25, nine at once, faster per lane): 29 levels, 156 actions per game.

## Reading it

- **On Kaggle, at the scored per-game clock, the 16-lane pruned setup plays the full suite in half the time
  and lands where our seven-lane passes did** (15.15 vs 15.05 and 12.34; 54 levels each). One pass, and run
  noise on this suite is several points, so "about the same" is the honest reading. Half of this run's score
  sits in two won games (Sequence Belt alone is 97 of its 379 points; arm E had cleared it once and four
  times).
- **It is not Son's GCP 33.9 setup in one respect that matters:** his run is named `a132` — a 132-minute
  suite. With sixteen lanes that is two waves, so each game likely got about twice our 1938 s. Here the
  per-game clock was held at the scored value and the suite finished in 65 minutes. The gain Son saw may be
  mostly the extra minutes per game that sixteen lanes free up inside a fixed suite budget. The lock itself
  records his replicate of that arm at 24.53.
- **The trade-off is visible:** with sixteen running, each lane decodes at about 51 tokens/s against about 75
  with eight; wave-one games took 108 actions on average against 156 in wave two. More lanes buy wall-clock,
  not per-game speed.
- **No Kaggle 25-game pass of Son's clean-return prompt at seven lanes exists** (his 7.36 practice pass is
  15-minute readiness, seven games), so this run cannot separate "pruned + 16 lanes" from "SGLang" or from the
  prompt. The clean comparison would be the unpruned J' SGLang notebook on the same 25 × 1 × 1938 s shape.

## Open question for Son

Per-game clock for the 16-lane kernel: hold the scored 1938 s per game (this run, comparable to our earlier
passes) or hold the 132-minute suite (roughly twice the time per game, comparable to his 33.9)?

**Follow-up, 28-Sep 03:20 ET:** Son asked for the suite clock. Same notebook at 3960 s per game (his rule
7920 / ceil(25 / 16)) scored **27.30, 79 levels** — `docs/2026-09-28-kaggle-prune16-132min.md`.

## GPU time and quota

Kernel wall clock about 80 minutes (23:17 push → 00:37 gameplay end → COMPLETE 00:38 ET). Quota
`timeUsed` 37,582 s at 23:10 → 41,751 s at 00:40 ET (the counter lags; about 1 h 10 min booked so far).
About 18 h 25 min of 30 h left until Fri 2-Oct 20:00 ET.

## Files (`~/bubba-workspace/arc3-kaggle/prune16/`)

- `kits/` — Son's three kits' lock and setup files, prune receipt and config (read-only copies)
- `son_sglang/` — Son's notebook and metadata as pulled 27-Sep 23:10 ET
- `build_prune16.py`, `push/prune16/`, `notebook_diff_vs_son_sglang.txt` — builder, exact pushed notebook, diff
- `recount_prune16.py`, `recount_prune16.json` — recount and per-game table
- `results/v8/output/` — full kernel output kept local (log, gate JSON, SGLang logs, benchmark.json,
  transcripts). **Held-out games' transcripts here are measure-only; never training data.**
