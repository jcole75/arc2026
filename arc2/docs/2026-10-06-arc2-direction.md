# ARC-2 — where the points are, and what we test next (6-Oct-2026)

Author: Claude Opus 5.5 (the Boss's ARC-2 session). Boss ask, 6-Oct: look at the public notebook, look
at our ARC-3 work for crossover, think harder, propose theories and experiments.

## What the evidence says

1. **The notebook we built on is a lottery around 31.** Public leaderboard history
   (arc3.huikang.dev/leaderboard/?comp=arc2) shows teams re-running this NVARC-family notebook land
   between about 28 and 34 on repeat runs (one team: 34.03, 33.61, 32.22, 29.31, 28.47, 28.06).
   The famous 33.89 is a lucky draw. Our 30.97 and 27.78 are ordinary draws. A change smaller than
   about three points cannot be seen with single submissions.
2. **Tuning it further does not pay.** A public write-up (discussion 729743) by a team that did the
   same scheduling work: largest-first and other speedups freed hours, but spending them (longer
   training, a second decoding round, other selection rules, a small second model) did not move the
   board. Their conclusion: only a better model moves it.
3. **The leaders are doing something else.** Top of the board: Tufa Labs 83.6, rabbithole 80.6,
   Yi-Chia Chen 77.2, nvbanana (NVIDIA's last-year winners) 76.7. NVIDIA's team said the second team
   "moved beyond what could be done with knob fitting on our last year solution", and will not say
   more until the deadline.
4. **The strongest public clue:** NVIDIA published `nvidia/Nemotron-SFT-ARC-AGI-v1` (Hugging Face,
   CC BY 4.0): about 300,000 verified traces of large open models solving ARC puzzles by **writing a
   Python `transform(grid)`, running it on the training pairs through an `arc_python_executor` tool,
   and committing only when it passes**. Kept only when the submitted grid was right. Official
   ARC-AGI and ARC-AGI-2 evaluation tasks are excluded. A Kaggle commenter reads it as nvbanana's
   recipe: a mid-size model fine-tuned on these traces, no test-time training.
5. **Big general models without that training score nothing.** A public test of two 35B models
   answering grids directly on four L4s: 0 of 64 evaluation grids (discussion 732723).

## Crossover with ARC-3

What does not carry over: the model cutting (ARC-3's model is a mixture of experts; this one is a
small dense model whose vocabulary NVARC already cut to grid symbols), the prompt-wording arms, the
expert-pruning memory trade.

What does carry over, and is the point: **our ARC-3 entry already is a small open model writing and
running Python in a loop** (Tufa's "duck" harness; Tufa Labs also leads ARC-2). The pieces we have
built for ARC-3 — serving an open model offline on Kaggle with vLLM, a Python tool loop, LoRA
training on the DGX Sparks — are exactly what a code-writing ARC-2 entry needs.

## Theories, in order

- T1. A code-writing model with a checker solves some ARC-2 puzzles NVARC misses, and its answers are
  nearly always right when every training pair passes. Then a hybrid notebook (code agent first, NVARC
  for the rest) can only add points. **Test: E1, then E3.**
- T2. An untrained mid-size model solves few ARC-2 evaluation puzzles; fine-tuning on NVIDIA's traces
  is what makes it useful. **Test: E1 measures the floor, E2 the trained model.**
- T3. The Kaggle twelve-hour budget has room for both: NVARC needs roughly eight hours on four L4s
  for the hidden set; a 27B fp8 model on the same cards can run several thousand puzzle attempts in
  the rest. **Test: timing in E3.**

## Experiments

- **E1 (running 6-Oct, Mac Mini, no Kaggle slot, no Spark):** `arc2/codeagent/codeagent_eval.py`,
  NVIDIA's exact prompt and tool, `qwen/qwen3.8-27b` (4-bit, LM Studio), up to three checker rounds,
  20 random evaluation puzzles plus a few training puzzles as a sanity check. Reads: puzzles solved,
  share of accepted programs that are right, tokens and time per puzzle. The Boss approved pausing
  Farm Guardian's image-enrichment and unloading its camera model for this; **restore both after**
  (delete `/tmp/farm-pipeline.pause`, `lms load qwen/qwen3-vl-4b`).
- **E2 (needs a Spark for a few days):** LoRA fine-tune of the same model on a filtered slice of the
  Nemotron traces (executor tool only, traces that fit 16k tokens), then E1 again on the same puzzles.
  Engine: our fork of Keith Tyser's forgewright (`VoynichLabs/forgewright`, unmodified; ~/GitHub/forgewright),
  a multi-agent post-training swarm whose SFT specialist does exactly this on a GB10 ("uplift" mode:
  assistant-only loss, strict think closure, eval gate), via model-forge's posttrain container. Not
  installed on either Spark yet; setting it up needs a free Spark (Docker image build), so it waits.
- **E3 (one Kaggle submission):** hybrid notebook — the model served by vLLM on the four L4s, code
  agent over every hidden puzzle first with a fixed time cap, NVARC on the rest; accepted programs
  give attempt one, NVARC's top answer attempt two.
- **Not doing:** more knob changes to the NVARC notebook; single-submission comparisons of small changes.

## The research loop (running since 6-Oct)

`arc2/arena/` — launchd `ai.bubba.arc2-arena`, every two hours, in its own worktree. It runs the
pre-registered experiments in `arc2/arena/queue.json` one at a time on the Mac Mini, has Sonnet 5.5
judge each finished run against its rule, lets it queue at most two follow-ups, and pushes to master.
First queue: harness sanity check on training puzzles, E1 on 20 evaluation puzzles, then five checker
rounds instead of three. It does not submit.

## Submissions

One a day. 6-Oct: version 3 resubmitted unchanged as a second draw. Until E3 exists, daily slots
go to repeat draws or nothing; they are not worth a new GPU session each.

## Update 6-Oct afternoon — reasoning traces (Boss: "we've got the best reasoning traces")

- **Open-weight models now score like the contest leaders on the hidden-style set.** ARC Prize's own
  leaderboard (arcprize.org, semi-private ARC-AGI-2): DeepSeek V4.1 Flash (Max) 72.9 % at about $0.13 a
  puzzle, DeepSeek V4 Flash 0731 (Max) 61.4 %, V4 Pro 61.3 %; Claude Opus 5.5 about 93 % on the public set.
  Both DeepSeek Flash models are MIT-licensed but far too big for Kaggle's four L4 cards (about 300 and 760
  billion parameters), so they are teachers, not entries.
- **Free verified traces exist.** Hugging Face `arcprize/arc_agi_v2_public_eval` (and `_v1_`) holds ARC
  Prize's own runs on the 120 public evaluation puzzles for about 70 model settings up to June 2026 (Claude
  Opus 4.8, GPT-5.4 Pro, Kimi K2.5, GLM-5, ...), each with the answer, a correct flag and the reasoning
  summary. Newer runs (Opus 5.5, DeepSeek V4.x Flash) are scored on the site but not published as traces.
- **ARC-Explainer's database** (Railway "ARC-Explainer Database"): about 75,000 stored explanations over
  954 puzzles, 26,700 with full reasoning; many are wrong (Boss), so only rows marked correct would be
  usable, and the ARC Prize imports in it duplicate the Hugging Face set.
- **Plan change for E2 (corrected the same day after the Boss's pushback: no paid APIs):** distill from
  traces we already have for free — NVIDIA's ~300,000 verified code-agent traces and ARC Prize's published
  runs (strong models, right/wrong marked) on the public puzzles — keeping only verified-correct ones, and
  fine-tune a model that fits four L4s. Hold out 20 evaluation puzzles that never enter training. Data is
  not the bottleneck; a machine to train on is (a DGX Spark when one frees up). No money is spent on this.

## Decision 6-Oct evening — the entry is Qwen3.8-27B thinking at xhigh (Boss: "think much harder")

- ARC Prize's semi-private ARC-AGI-2 board lists **Qwen3.8-27B at 42.4 % at xhigh thinking** (13.2 % medium,
  22.8 % low). That beats the NVARC lottery (about 31) outright, and the official FP8 build (31 GB) fits
  Kaggle's four L4 cards with room for long thinking. Flash-Next (our ARC-3 model) is 180 billion
  parameters: it fits the single 96 GB Blackwell card only with experts cut, and its 4-bit format has no
  hardware path on the L4s, so it is not the first chassis. (The "far too big" line above is about the
  DeepSeek models, not Flash-Next.)
- Chassis: Delong Yang's public notebook (6-Oct) already serves Qwen3.8-27B FP8 on 4×L4 with vLLM, the
  ARC-3 wheelhouse, an L4 attention workaround and an 11.5-hour deadline with fallbacks. It forces
  thinking to medium; ours runs the model's default xhigh. `arc2/kaggle_kernel_q38/build_q38.py`.
- Measurement: our weekly Kaggle GPU time is nearly spent (about 7 of 30 hours left, four-L4 runs count
  double), and scoring an entry does not use it. So the commit run only checks the pipeline on three
  practice tasks, and the entry's board score is the measurement. Submitted automatically once the
  daily slot opens (~/arc2-autosubmit/run_q38.sh).
- The Katana's card is an 8 GB laptop GPU, busy: no use for a 27B model. The Mac research loop's
  code-agent tests are parked after the harness check.

## Next after the 27B entry: the cut-down Flash-Next (Boss, 6-Oct: "the experts we're removing don't really matter")

- Fits on paper only if cut deeper than for ARC-3. Full Flash-Next is about 119 GB in NVFP4; keeping 336 of
  512 experts leaves roughly 80 GB, about 20 GB on each 24 GB L4 and almost nothing for the thinking
  cache. Keeping about 256 leaves roughly 64 GB and room to think.
- The L4s have no FP4 hardware; vLLM serves NVFP4 mixture-of-experts there through its Marlin FP4 path
  (weights unpacked to bf16 on the fly; works on any card from Ampere up, slower than native). The
  ARC-3 wheelhouse is vLLM 0.19, which has it.
- Unknown and decisive: Flash-Next's own ARC-2 score (ARC Prize lists the 27B, not Flash-Next). Measure it
  for free first: when Cletus or Jethro is free, point the Flash-Next server already used for ARC-3 at
  20 practice puzzles at full thinking and compare with the 27B. Only if it wins, build the entry.
- GPU-time rule from the Boss (6-Oct): commit runs check the install only; the scored rerun (which does
  not use the weekly allowance) does the work.

## Audit 6-Oct night (Boss: "spend some extra effort finding all the problems")

The 27B entry as first pushed could not have scored. Found and fixed (`arc2/kaggle_kernel_q38/build_q38.py`
changes 5-9, `q38_additions.py`):

1. **No graphics cards.** The commit run died with no NVIDIA driver: the notebook was pinned to Kaggle's
   CPU image (`kaggle-images/python` v170, copied from the public notebook's metadata). Now pinned to the
   GPU build of the same release (`kaggle-private-byod/python@sha256:37c64f7d...`, Python 3.12, the image
   our ARC-3 vLLM notebooks run on). The NVARC image is Python 3.11 and cannot install this wheelhouse.
2. **Wrong answer shape.** Kaggle wants `{task: [{attempt_1, attempt_2} per test input]}`
   (sample_submission.json and our scored 30.97 file agree). The public notebook wrote one dict per task.
   Its own scorer read its own shape, so it looked fine. The public notebook's saved version never ran
   (log is a ten-second quick save): the chassis was never proven on the board.
3. **Greedy decoding** against the model card's thinking settings (temperature 1.0, top_p 0.95, top_k 20).
4. **One server crash ended the run.** Now: watchdog restarts vLLM, requests wait and retry, unanswered
   puzzles get retry passes while time is left.
5. **The commit run tested nothing.** Now a short real check (~15 min of the cards): server start,
   16 small puzzles in parallel at low thinking (prints tokens per second and speculative-decoding
   acceptance), then the full placeholder file through the real writer with a strict format check.
   Any failure stops the commit, so the auto-submit cannot send a broken entry.
6. Local test with a fake model on the 120 practice puzzles: the scorer returns exactly the expected
   score and the file matches the sample's structure on all 240 placeholder tasks.

Expectations, honestly: 42.4 % is ARC Prize's number with two separate tries per puzzle and no time
limit. ARC Prize's cost implies roughly 85k thinking tokens per try at xhigh; our window is 131k and
12 hours on four L4s, one try per puzzle. Expect well below 42 %; the board run is the measurement.

Int8 (Son, ARC-3): his gain is turning 16-bit dense weights into 8-bit (frees memory, faster kernels on
his cards). The 27B is already 8-bit, so no memory gain here; a speed gain on L4 is possible (block-scaled
FP8 runs a generic path on these cards) but unmeasured, and no int8 copy of the 27B exists. It applies
directly to Flash-Next, whose dense parts are 16-bit. The commit check's speed line tells us whether
speed is what limits the 27B.

Flash-Next (Qwen's own table): beats the 27B on every reasoning test listed (e.g. HLE 35.9 v 30.8) and
uses 6B parameters per token against 27B, so it should also run much faster per token on L4. Still the
strongest next entry; it needs a free ARC-2 practice measurement first.

**Closed ideas (do not redo):** NVARC knob tuning (lottery, 28-34); judging small changes by single
board draws; trusting a public notebook's metadata or self-reported score without our own run.

## 6-Oct late — the 27B check passed; Flash-Next entry built (Boss: "just submit and use Flash-Next")

27B check run on the real cards (version 3): server up, 16 parallel low-thinking requests at **381 tokens/s
overall**, built-in drafter accepting about five tokens per step, format test clean on all 240 placeholder
tasks. Its thinking room is small: 344k tokens across the four cards, about eight full-length puzzles at
once. At xhigh (~85k tokens a puzzle) a full hidden run is roughly 10M tokens, so time is tight: speed is
the lever, as the Boss said.

Flash-Next entry: `arc2/kaggle_kernel_fnext/build_fnext.py` -> markbarney/arc2-flashnext. vLLM's official
Flash-Next image (compiled for L4, among others; keithtyser's Kaggle copy of its layers), boristown's public
REAP-448E NVFP4 checkpoint (the full model does not fit four L4s), the n-gram table in host memory, four
cards in tensor parallel, our short loader patch for the FP8 n-gram table. Two launch profiles in one check
run (with drafter, without). Expected footprint is tight (roughly 17 GB of weights per card).

Slot rule (~/arc2-autosubmit/run_pick.sh): Flash-Next goes in if its check passes; otherwise the checked 27B.

Speed levers next, in order: (1) Son's 8-bit trick on Flash-Next's 16-bit dense parts (frees about
1.3 GB per card, roughly doubling thinking room), (2) more lanes once room allows, (3) 8-bit thinking room
(fp8 KV) if its attention path runs on L4.

## 7-Oct early — Flash-Next does not fit four L4s yet; the 27B is in

- Submitted: the audited 27B (version 3), 7-Oct 01:33 UTC, pending. Its sibling resubmit of NVARC from 6-Oct
  is also still pending.
- Flash-Next check, three tries: (1) the n-gram loader fix missed the host-memory worker; (2) Kaggle failed to
  start the session (empty log, retried); (3) **out of memory while loading**: the REAP-448E copy fills all
  22 GB of every card before any thinking room (the n-gram table was already in host memory; the host has
  188 GB). What did work: vLLM's Flash-Next build runs on the L4s (all four cards seen, chip 8.9).
- Cost: try 3 sat 94 minutes because each launch profile waited up to 45 minutes on a server that had
  already failed. Fix before any next try: stop at the first out-of-memory line in the log. Weekly card time
  left after tonight: about three hours (resets Friday).
- What would make it fit: a deeper cut (Son's ARC-3 build keeps 336 experts; the public cut keeps 448) and/or
  Son's 8-bit trick on the 16-bit dense parts. No 336-expert copy is public; making one needs the expert
  ranking (Son has it) and a checkpoint upload of roughly 90 GB.
- ARC-2 daily: launchd ai.bubba.arc2-daily submits what ~/arc2-autosubmit/entry.txt names at 00:10 UTC; log_daily.txt.

## 7-Oct night — Flash-Next on Son's cut-down copy (the ARC-3 model)

- Son's per-layer 336-expert cut (shared with markbarney) **loads on four L4s** with vLLM's Flash-Next build: our
  per-layer expert patch (Son's SGLang idea moved to vLLM), his kit's model view, n-gram table in host memory.
- Son's 8-bit trick on the dense projections took weights from 17.2 to about 16.3 GB per card, and thinking room
  from 0.67 to 3.1 GB per card: **253k tokens**, about two full-length puzzles or four to five typical ones at once.
- v7 then hung 22 minutes after warm-up; vLLM's own recipe turns FlashInfer autotuning off, ours did not. Fixed (v8).
- Card time left this week: about 27 minutes of four-card time; not spent, so ARC-3 is not blocked. The v8 check runs
  by itself right after the reset (launchd ai.bubba.arc2-fnext-reset, Fri 00:05 UTC) and switches the daily entry
  to Flash-Next if it passes. Until then the 27B is submitted daily.
