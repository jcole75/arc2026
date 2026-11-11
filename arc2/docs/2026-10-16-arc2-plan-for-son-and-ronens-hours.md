<!--
Author: Claude Fable 5.1 Low (outcome note: Claude Opus 5.5 Low)
Date: 16-October-2026
PURPOSE: The plan for the last seventeen days of ARC-2 (final submissions close 2-Nov-2026): where we stand on the
board, what has changed since the 11-Oct plan, what the public evidence now says the lever is, and exactly what Son's
and Ronen's Kaggle hours buy. Written for the Boss, Son and Ronen. Replaces section 10 of
2026-10-11-arc2-status-and-plan.md as the working plan; the earlier docs stay as the record.
SRP/DRY check: Pass - no code; the measurements quoted live in IMPROVEMENT_LOG.md, the 11-Oct and 15-Oct docs and
bubba-workspace docs/arc2-tps-autoresearch/LEDGER.md. This file only decides.
-->

# ARC-2: the plan for Son's and Ronen's hours (16-Oct-2026)

> **Outcome, same day (16-Oct 17:30 UTC, Claude Opus 5.5 Low): the Qwen-first bet in this plan was tested and lost.**
> The rehearsal on Ronen's account showed the program pass running about level with NVARC's rate and direct thinking
> below it, so Qwen-first as a whole does not beat NVARC. The offline replay then showed most of Qwen's right answers
> are puzzles NVARC already solves, and the two-card split loses at every setting. **The shape now is NVARC first,
> with the program pass as its tail on NVARC's blank or unsure puzzles**, worth a few points only if NVARC leaves two
> or more hours of the clock. Details and numbers: the 11:05 and 17:30 UTC entries of 16-Oct in `IMPROVEMENT_LOG.md`.
> Sections 3 and 5 below are kept as the record of the reasoning; the "Tonight" and "Saturday" steps are superseded.

## The answer first

**Stop treating NVARC as the thing to improve. The board now says the way up from 31 on four L4s is Qwen 3.8 27B
with a good harness, not a better NVARC.** One competitor (mikelou1, 33rd) reports 36 and then 40 on the board with
Qwen alone, no NVARC, and says his own practice-set measurement projected 60 before a kernel bug cost him twenty points.
Two others report 21.5 (open notebook) and 26.8 with plain Qwen. Our Qwen entries scored 16 and 19 because our run
fits only part of one try per puzzle into twelve hours. Everything we measured on our own machines says the same:
Qwen's right answers are the ones NVARC misses, programs that pass the examples are right six times in eight, and the
bottleneck is tokens per hour on the L4s.

So the hours go to one thing: **measuring, on the real four L4s, how many right answers per hour each Qwen harness
shape gets on the 120 practice puzzles**, and submitting the shape that wins. Not to fine-tuning, not to NVARC reruns.

Three decisions follow, each explained below:

1. **Tonight's expiring hours (about 30 across Son and Ronen, gone at 20:00 EDT Friday 16-Oct):** two long dress
   rehearsals of the Qwen-first notebook on the practice puzzles, one per account. They are built and tested. Nothing is
   lost if they fail, and they answer the question the whole plan turns on.
2. **Each week after (about 80 quota hours across the three accounts):** Ronen's account runs the dress rehearsals,
   markbarney runs the one entry every two days, Son's account runs only what Son wants to run.
3. **Not doing:** fine-tuning anything before 2-Nov. The public evidence against it arrived this week (section 4).

## 1. Where we stand (board read 16-Oct 04:00 UTC)

- **680th of 2,939 at 30.97.** Bronze (top 10%) is 31.81, silver (top 5%) is 32.5, gold (top 15) is now 55.
  548 teams are above us; 170 share our exact score.
- The plateaus are one notebook rerun by hundreds of teams: 182 teams at 30.56, 182 at 30.14, 170 at 30.97, 157 at
  31.39, 152 at 29.72. Reruns of that notebook land from 27 to 34. Our seven draws: 30.97, 27.78, 27.22, 29.44, and
  29.03 for the hybrid, plus 16.11 and 19.03 for plain Qwen.
- **Top of the board** (all private code): Tufa Labs 88.06, Yi-Chia Chen 83.89, rabbithole 80.56, nvbanana (NVIDIA)
  77.08, then a long tail down through Kajetan Schweighofer at 54.44 and Jack Cole in the forties.
- **Clock.** Entry and team-merger deadline 26-Oct. Final submissions 2-Nov. One entry a day, one pending at a time,
  about two days to a score: **eight or nine more board reads at most.** Two final picks.
- **Hours** (tracker, 16-Oct 00:00 EDT): markbarney 1.9 h left and reserved; Son 19.3 h left (6 h reserved for ARC-3,
  13.3 spendable); Ronen 17.0 h, all spendable. All three refresh to 30 h at 20:00 EDT Friday, and again on 23-Oct
  and 30-Oct. Four L4s bill at double rate, so 30 h of quota is 15 h on the cards. **Scoring runs are free**; only the
  commit run bills. Through 2-Nov the team has roughly 30 expiring hours plus three refreshes of about 80, call it
  130 hours on four L4s in all.

## 2. What changed since the 11-Oct plan

- **The hybrid scored 29.03** (14-Oct, NVARC first, Qwen on the blank and unsure puzzles in the last hours). That is
  inside the rerun spread. One draw cannot show a two-point gain, and we do not have the draws to find one. The
  NVARC-first shape gives Qwen too little time to matter.
- **Speed tuning plateaued** at about 260 tokens a second at real depth (Son's target was 1,000). The lossless gains
  found (DFlash2 drafter, sharded sampling, draft-head vocabulary trim) were cancelled at depth by memory and
  acceptance. Son's own read on 14-Oct: throughput work has not borne fruit, worth one more weekend at most.
- **Symbolic guards on NVARC's candidate pool** (Kajetan's trick, 15-Oct): one more puzzle offline, built into a
  separate notebook, not submitted. The pool ceiling says re-ranking has at most five points of room on the practice
  set and realistically one or two.
- **The public thread "Qwen3.8-27B / Flash-Next: results within Kaggle's limits?"** (discussion 748082, read 16-Oct):
  - Hiểu Vy (50th): 26.81 with the plain 27B; Qwen Flash 8.61; his best entry is an NVARC fine-tune (34.86).
  - Adarsh (370th): 21.5 with an open REPL program-writing agent on the FP8 27B (thinking budget 41k, two samples,
    ten concurrent, MTP depth 2, a server-flag ladder with fallbacks). A rerun with a small change dropped to 13.
  - mikelou1 (33rd): "Qwen scored about 25", then "36%", then "40%, not an NVARC ensemble, my program doesn't have
    time for that; a tiny kernel issue made it score 40 instead of the 60 projected by CV." He will not open-source it.
  - FOYSAL (117th): NVARC and Qwen complement each other, correlation 0.43; NVARC wins on simple puzzles, Qwen on
    complex ones. He also notes NVARC loads its 4B four times, one copy per card, which is why the two cannot share
    the cards at once.
  - Cho Royou (11th): the 27B is enough; the later lever is reinforcement fine-tuning, which he cannot afford either,
    so he fine-tunes small 4B models with LoRA.
- **A public NVARC fine-tune failed** (Dmitrii Gluzdov, 305th, discussion 748895): 1,369 new rule families written by
  frontier models, 41k puzzles, 342k training examples, two recipes, 57 to 69 hours on an A100 each. On the practice
  set the base solves 17 of 172 test outputs directly and every fine-tune 15 to 20. On the board: base 30.83, the
  fine-tunes 27.92 to 29.17. His conclusion is ours from April: NVARC is saturated; plain fine-tuning on top adds
  nothing. (Our April LoRA runs went from no change to 7.9 points worse on a 30-puzzle subset.)
- **The Jack Cole conversation.** Son's terms (16-Oct, #arc-2): both solutions open-sourced so a medal counts, Jack
  leads ARC-2, Son leads ARC-3, ARC-2 compute requests go through Son. The Boss is setting up a call for Friday
  evening. This plan is written so that it holds with or without him: it is the measurement he would ask for first.

## 3. Why Qwen-first, in our own numbers

Everything here was measured on our machines and is in the log, so none of it depends on trusting the forum.

- **Coverage is the problem, not intelligence.** On Jethro, one uncapped try per practice puzzle reached 96 of 120
  in 24 hours and scored 19.0%. Of the 83 answers that finished thinking on their own, 25 were right (30%). ARC Prize
  measured the same model at 42.4% on its hidden set with no clock. Our two board entries at 16 and 19 are what one
  partial try looks like under twelve hours on four L4s.
- **Length predicts correctness.** Natural answers were right 57% of the time under 40k thinking tokens, 39% at
  40-66k, 33% at 66-90k and 8% past 90k. Right answers had a median of 61k tokens, wrong ones 89k. A 90k cap loses
  almost nothing and frees a third of the tokens.
- **Programs are cheaper and surer when they land.** The program-writing solver (Qwen writes a Python transform, it is
  run on the example pairs, the mismatch goes back, a program counts only when every pair passes): on 10 training
  puzzles it solved 6 and every accepted program was right; on 45 hard practice puzzles that NVARC gets none of, it
  solved 7 against 12 for direct thinking, union 14, verified precision 6 of 8. A verified solve costs a median of 33k
  tokens; a failure burns the 60k cap; a direct solve costs 45-85k.
- **Qwen's answers are the ones NVARC lacks.** On the 88 practice puzzles both reached, NVARC scored 28.7 points and
  Qwen 22.8, the union 40.8. Qwen's right grids were absent from NVARC's own candidate pool in 14 of 15 cases. So
  the two cannot be merged by re-ranking; Qwen has to run.
- **The budget arithmetic.** At 260 tokens a second, twelve hours is about 11 million tokens. 240 hidden puzzles at
  one 75k try each is 18 million. That is why plain Qwen scores 16-19 for us. A 30k program-first pass over all 240
  is 7 million tokens and, at the rates above, should land more right answers than NVARC does on the easy half,
  with the direct pass taking the rest of the clock. mikelou1's 40 is the existence proof that this arithmetic can be
  made to work on these cards; his "60 by CV" says the harness, not the model, is the limit.

## 4. Why not the other things

- **Fine-tuning NVARC's 4B.** Two independent failures now (ours in April, Dmitrii's this week, 342k examples and 69
  A100 hours for nothing on the board). Hiểu Vy's 34.86 shows a recipe exists, but he has not said what it is, and
  finding it is a multi-week search with a 30-puzzle noise floor of about 5 points. Not before 2-Nov.
- **Fine-tuning the 27B on ARC puzzles** (Son's 14-Oct suggestion, and most likely what nvbanana did with NVIDIA's
  304k verified traces, which are on our SSD). Right idea, wrong month: a 27B LoRA on the traces is days on an H100
  node we do not have. Jethro is a single Blackwell workstation card and is running Son's ARC-3 Flash-Next server
  around the clock. Kaggle sessions stop at twelve hours and four L4s train a 27B at a crawl. **This is the post-deadline
  project**, and the traces, NVARC's 103k synthetic puzzles and Dmitrii's 41k are already downloaded for it.
- **Kajetan's small transformer.** His public recipe is 17-19% on ARC-2 alone; his 54 on the board is an unpublished
  upgrade (more pretraining data, then per-puzzle tuning). The free next step, an overlap check of his pool against
  NVARC's, stays on the list for a spare evening; it is not a use of GPU hours.
- **More NVARC reruns.** Another ticket in the 27-34 lottery. The guards ride along on whatever is submitted next.
- **Flash-Next.** Hiểu Vy's 8.61 and the memory arithmetic (a mixture-of-experts model touches most experts every
  step at sixteen lanes) say no. Parked for good unless Son's ARC-3 kernels ship for the L4s.

## 5. The plan

### Tonight, Friday 16-Oct, before 20:00 EDT: the expiring hours

Two dress rehearsals of the Qwen-first notebook on the 120 practice puzzles, under the real clock on four L4s, with
every finished answer scored as it lands. Both notebooks exist and pass their fake-server tests; the hybrid shell
(`arc2/kaggle_kernel_hybrid2`) has a `qwen_first` plan and a `direct` and a `synth` mode, and the long-thinking builder
(`arc2/kaggle_kernel_longthink`) has the practice-set measuring stick (`--evalbench-min`).

- **Ronen's account (17 h of quota = 8.5 h on the cards):** the **program-first then direct** shape. A 30k-token
  program pass over all 120 puzzles, smallest first, then direct long thinking with a 90k cap on what is left, for
  six hours of the clock (12 h of quota). The read is right answers per hour by phase, and the share of verified
  programs that are right. Pushed from the Mac with Ronen's token, which is already here.
- **Son's account (13.3 h spendable = 6.5 h on the cards):** the **direct-only** shape at the best known server
  setting (vLLM 0.19, MTP depth 6, sixteen lanes, 90k cap, natural-first voting, up to two samples), five hours of the
  clock. This is the control. **Son runs it himself or says yes to us running it**; it is his account and his
  reserve, and the request goes to him in #arc-2 with the ready-built notebook name.
- **Rules for both** (the Boss, 12-Oct, after bench10 burned four and a half hours measuring nothing): read the live
  log within fifteen minutes of start, arm an overtime alarm, cancel on an empty log.
- **What the two numbers decide.** Compare right answers per hour on the practice set against NVARC's known rate
  (about 31 points in nine to ten hours). If program-first beats direct-only, that is the notebook; if neither beats
  NVARC's rate, NVARC stays first and Qwen stays the tail, and the hours go to speed after all.

### Saturday 17-Oct onward: one shape, one entry every two days

- **Build the Qwen-first submission** from whichever shape won, with NVARC's guarded notebook as the time-safe tail
  on the cards Qwen releases, or dropped if it cannot fit. Fake-server test on the Mac, one short commit check on
  Ronen's account, then submit from markbarney. First board read about two days later.
- **Each iteration costs one dress rehearsal** (about 2.5 to 3 h of quota on Ronen's account, 75 to 90 minutes on the
  cards) and one commit run (about 2 h of quota on markbarney). Ronen's 30 h a week pays for eight to ten rehearsals;
  that is the whole iteration budget, and it is enough.
- **The practice set is the judge, not the board.** mikelou1 projects from CV and so do we. The board is read for
  sanity (the rerun spread is three points either way); no decision rests on one board draw.
- **The free work in between**, on the Mac and Jethro when its card is idle, in this order:
  1. The harness's token economy: the concise-thinking instruction from ARC-3's experiment (halved reasoning on the
     same model), the program pass's round cap and prompt, and two short samples against one long one. Measured on
     the 45-puzzle hard set and the 35 lookalikes already built on the SSD.
  2. The split design: NVARC on two cards for the whole clock (it is four independent copies, so this is a setting,
     not a port) while Qwen runs four-bit on the other two. Replay it offline first from the saved pools and the
     Jethro Qwen runs: NVARC's smallest 60% of puzzles plus Qwen on the rest.
  3. The pool re-ranker over NVARC's candidates (one or two points, free).
  4. Kajetan's overlap check, if an evening is spare.
- **Son's hours stay Son's.** Beyond tonight, his 24 spendable hours a week go to ARC-3 or to whatever speed idea he
  wants to try on the L4s. Any ARC-2 request for his account goes through him, as he asked.
- **Jack Cole.** If he joins by 26-Oct, he gets this document, the two rehearsal results and the repo, and he picks
  the shape. If he does not, nothing here changes.

### The last week, 27-Oct to 2-Nov

- Freeze the notebook by 29-Oct. The final two picks are the best Qwen-first entry and the best NVARC draw (30.97),
  unless two Qwen-first draws both beat it, in which case both picks are Qwen-first.
- Open-source on Son's terms: the builders are already in this repo; the writeup for the paper track is a separate
  job and ARC-3 is the stronger subject for it.

## 6. What a good outcome looks like, honestly

- **Floor:** 31, the NVARC draw we already have, with the guards.
- **Expected if program-first measures as our data says:** the mid-to-high thirties, which is silver (32.5) with
  room, and about four hundred places.
- **Reach:** forty or more, where mikelou1 is with the same model on the same cards. That needs his token economy,
  which we have not found yet, and it is what the weekly rehearsals look for.
- **Not on the table before 2-Nov:** the fifties and up. Those entries trained a model.

## 7. The ask of each person

- **The Boss:** none beyond what is already his: the Jack Cole call, and a word to Son that tonight's control run on
  his account is wanted. Entries go out from markbarney on the two-day rhythm without further approval, per the
  no-gates rule.
- **Son:** run (or let us run) the direct-only control tonight before his hours lapse; keep speed work to ideas that
  cut tokens per step at depth, since lanes are spent; route ARC-2 requests for his account as he prefers.
- **Ronen:** his account is the rehearsal account for the rest of the contest. He needs to do nothing; the token is
  on the Mac. If he wants to drive a run himself, the builders are in `arc2/kaggle_kernel_hybrid2` and
  `arc2/kaggle_kernel_longthink`.
- **Dr. Opus / Claude sessions:** build tonight's two notebooks, watch the logs, read the results Saturday morning,
  post them to #arc-2, and start the weekly loop. Credit by model and effort in every file.

## Sources

- Board and submissions: Kaggle CLI, 16-Oct 04:00 UTC. Hours: bubba-workspace `tools/kaggle/kaggle_gpu_hours.py`,
  16-Oct 00:00 EDT.
- Our measurements: `arc2/IMPROVEMENT_LOG.md` (12-13 Oct entries), `arc2/docs/2026-10-11-arc2-status-and-plan.md`
  sections 6-11, `arc2/docs/2026-10-15-nvarc-guards-and-next-levers.md`, bubba-workspace
  `docs/arc2-tps-autoresearch/LEDGER.md`.
- Public: Kaggle discussions 748082 (Qwen results), 748895 (NVARC fine-tune), 749035 (Pareto front); Adarsh's open
  notebook `madarshbb/arc-agent-sub-q38-direct-b98k-c16-792ef9`; Kajetan Schweighofer's `kschweig/transductARC`;
  NVIDIA's `Nemotron-SFT-ARC-AGI-v1` dataset card; #arc-2 Discord, 13-16 Oct.
