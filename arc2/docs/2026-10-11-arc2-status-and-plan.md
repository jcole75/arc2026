# ARC-2: where we stand, the public ceiling, the ARC-3 overlap, and the plan (11-Oct-2026)

Author: Claude Opus 5.5. The Boss asked on 11-Oct for status, the best public notebooks, our latest entry, the overlap
with ARC-3, and how to move forward. This was a read-only pass: nothing was submitted, started, stopped or pushed.
The Boss also said Son and he will merge their ARC-2 teams, so rule questions about sharing Son's ARC-3 parts are
set aside. The team-merger deadline is 26-Oct.

## 1. Standing (board read 11-Oct 20:43 UTC)

- **610th of 2,743 at 30.97**, from our first entry on 3-Oct. 158 teams share 30.97, and ties go to the earlier entry.
- Lines on the visible board: bronze (top 10%) about 31.81, silver (top 5%) about 32.22, gold (top 15) about 41.81.
  The prize places (top 8) start at 60.
- Top of the board: Tufa Labs 88.06, rabbithole 80.56, Yi-Chia Chen 77.22, nvbanana (NVIDIA's CPMP and Darragh, who won
  last year) 77.08, _hans 69.03, Albert Ruehlman 67.36, Dawid Kopiczko 62.92, ARC Raiders (with Keith Tyser) 60.00.
- The visible board uses about half of the 240 hidden puzzles. The final standings use the other half, so a lucky
  visible score does not carry over.
- Dates: the entry and team-merger deadline is 26-Oct, final submissions close 2-Nov, and ARC-2 writeups are due seven
  days after that.
- Submitting: one entry a day. Since about 8-Oct a team can have only one entry pending at a time, and Kaggle staff
  quote about 33 hours of queue (discussion 747515). That means about one scored result every two days, or roughly
  ten more before the deadline at most.
- Son's own ARC-2 team: 30.14, 863rd, last entry 2-Sep.

## 2. Our six entries

| Submitted (UTC) | Entry | Visible score |
|---|---|---|
| 3-Oct 14:13 | NVARC public notebook (mikelou1's 33.89) plus our scheduling additions, v3 | **30.97** (best) |
| 4-Oct 10:58 | same, second decode pass removed, v4 | 27.78 |
| 6-Oct 17:30 | v3 again, to measure the spread | 27.22 |
| 7-Oct 01:33 | Qwen3.8-27B FP8, thinking xhigh | 16.11 |
| 8-Oct 00:10 | same 27B again | 19.03 |
| **8-Oct 18:20** | NVARC v4 again (recovery entry). **The latest.** | **29.44** |

Nothing has gone in since then. The daily submitter and the Flash-Next after-reset job were switched off on 9-Oct (their
schedule files are renamed "boss-no-auto-submit"). The Mac research loop has been on hold since 10-Oct: it wakes
every two hours and does nothing. Its two evaluation-puzzle runs failed after four restarts each.

## 3. The public notebooks

- The top of the code list is one family: last year's winning NVARC pipeline (a small Qwen3-4B model trained on each
  puzzle at test time). Most entries are forks of mikelou1's "ARC AGI2 LB33.89 Minimal Perfpatch", which is our base too.
- The best one shown is "Failed in AIMO" (Koushik Rudra, 837 votes) at 33.89, and it uses the same NVARC model. After
  it comes a cluster at 32.22 (mikelou1's own notebook now shows 32.22), then 31.81.
- Reruns of this family land anywhere from about 28 to 34. Our four draws were 30.97, 27.78, 27.22 and 29.44. The board
  shows the same thing: 171 teams sit at 30.56, 171 at 30.14, 158 at 30.97 and 140 at 31.39, all draws of one notebook.
  Copying the 33.89 again buys another ticket in that lottery, not a better method. **Nothing public scores above
  about 34.**
- **Newest public notebooks (read 11-Oct 22:20 UTC):** fresh NVARC copies score 29.03 to 31.39 (the same lottery). Qwen
  entries score 10.42 to 15.69 (HyperQwen V7 Fast, Adarsh's 27B agent). DSL and program-search solvers score 0.83 to
  5.42. Nothing beats 30.97 or brings a new method with a score.
- Qwen 3.8 notebooks: Adarsh's 27B agent scored about 15 (public). Delong Yang's 27B FP8 notebook is the base of our
  27B entry. The Silverhead Engineer's tool-reasoning notebook is new and has no score yet.
- From discussion 748082 (10-11 Oct): Hiểu Vy (32nd, 34.86) says plain Qwen 27B scored 26.81 on the board and "Qwen
  Flash" scored 8.61, and that their best is a fine-tune of the NVARC model. mikelou1 says Flash-Next scored about 25
  and hopes to reach 40. Our 27B entries scored 16 and 19, so our 27B setup is about eight points behind the best
  public report.

## 4. What the last three days measured (Jethro, on the 120 practice puzzles, not the board)

- 27B (4-bit) with thinking capped at 36k tokens, up to six tries per puzzle and voting: 14.6% (finished 10-Oct). The
  cap cut off 95% of the answers.
- 27B with no cap, one try per puzzle, for 24 hours: it reached 96 of 120 puzzles and scored **19.0%** (finished today
  at 19:08 UTC). Of the 83 answers it finished on its own, 25 were right (30%). Right answers needed less thinking:
  a median of about 61k tokens, against about 89k for wrong ones. Of the answers finished within 40k tokens, 4 of 7
  were right.
- This is a different measurement from the 8-Oct board score of 19.03, with different puzzles, cards and settings.
  The two numbers match by chance.
- **First look at the overlap with NVARC**, on the 16 practice puzzles that both have results for: NVARC solved 3,
  Qwen solved 1, and none are shared. Qwen also solved 291dc1e1, one of the six puzzles where NVARC produced no valid
  answer in April, and 53fb4810, where NVARC ran out of time. With only four solves between the two methods, this is
  a reason to run the full check (plan step 1), not a result.
- The 27B server on Jethro is ours: Bubba has run ARC-2 on Jethro since the 9-Oct decision by the Boss and Son. It has
  been idle since the run ended and still holds the card, and the molecule contest's training is waiting for it (3 PM
  coordinator report, escalated). Bringing it back later takes one restart.

## 5. Overlap with ARC-3

- **Standing.** ARC-3: 7th of about 4,170 (39.24, team Son & Mark & Ronen). ARC-2: 610th. The same teams lead both:
  Tufa Labs (1st in ARC-2, 2nd in ARC-3), Yi-Chia Chen (3rd, 1st), NVIDIA (4th, 6th), Majkel1337 (11th, 4th). They have
  made their ARC-3 strengths work on ARC-2's cards. We have not.
- **Same models and serving parts.** Both contests run Qwen 3.8. Our ARC-2 Flash-Next notebook is built from Son's
  ARC-3 cut (336 experts, 8-bit dense parts, SGLang kit) and Keith Tyser's Flash-Next runtime, which was made for the
  ARC-3 Duck notebooks. It loads on the four L4s, but its check run never happened: first the weekly quota ran out,
  then the jobs were switched off. With the teams merged, Son's cut can be used here. Our 27B notebook uses a public
  ARC-3 wheelhouse.
- **Different cards.** ARC-3 scores on one 96 GB Blackwell card with native 4-bit support. ARC-2 scores on four 24 GB
  L4s that have no 4-bit hardware, and those count double against weekly hours. ARC-3's speed does not carry over by
  itself.
- **Same harness idea, not yet used on ARC-2.** ARC-3's duck harness has the model write and run Python in a loop.
  NVIDIA's public ARC-2 traces follow the same pattern: write a transform, run it on the example pairs, and answer only
  when every pair passes. A forum post reads those traces as nvbanana's recipe. Our ARC-2 Qwen entries think and
  answer instead. Our Mac version of the code loop exists but has never run on Kaggle. On 10 practice training
  puzzles it solved 6, and every program it accepted was right.
- **Same training lesson.** ARC-3's LoRA round 3 trained on moves with no reasoning, and play collapsed from 7 levels
  to 2. ARC-2's April fine-tunes on top of NVARC ranged from no change to 7.9 points worse on a 30-puzzle subset. Yet
  Hiểu Vy's 34.86 comes from a fine-tune of NVARC, so the problem was our recipe, not the method. In both contests the
  teacher matters: train only on verified traces that carry reasoning, and only behind a held-out check.
- **Same scarce resources.** One DGX Spark (Jethro; Cletus has been dead since 9-Oct), Son's time, and Kaggle hours. ARC-3
  runs mostly on Son's and Ronen's accounts. ARC-2 sits on markbarney with a 24-hour reserve, which rests on the 9-Oct
  belief that scoring runs use up weekly hours. That is unsettled: markbarney's hours did not move from 10-Oct 00:27 to
  11-Oct 18:51 while our 8-Oct entry was scored somewhere in that window. The two knee entries sent today will settle
  it when they score. After the merge, teammates' hours can also go to ARC-2.
- **Tooling.** ARC-3's leaderboard history collector already handles ARC-2 (a snapshot was prepared but not
  published). ARC-3's Kaggle-runs record only watches ARC-3 notebooks.
- **Paper track.** This is a separate Kaggle hackathon: $75k (50/20/5), plus a $375k bonus for scores above 4.5 out of 5.
  It takes one writeup of at most 1,500 words documenting an ARC-2 or ARC-3 submission, due 9-Nov. We have not joined
  it. ARC-3 is the obvious subject.
- **Son's speed repo (added 11-Oct 22:00 UTC).** `sonpham-org` is a personal GitHub account, not an organization, so
  access goes repo by repo. Son made the private `sonpham-org/arc3-speed` at 21:36 UTC and pointed us at it in #arc-2
  ("all the learning from kernel optimization"). The Boss accepted the invite, our account has write access, and the
  repo is cloned at `~/GitHub/arc3-speed`. It holds Son's ARC-3 serving-speed work on Flash-Next (SGLang fork, RTX PRO 6000):
  kernel sets with a ledger of every change and its numbers, profiling tools, and Kaggle packaging. Its README also has
  a ten-step method written for an agent speeding up Qwen 3.8 27B. The method transfers, but most of the kernels are
  built for the Blackwell card. For a dense 27B, Son's notes name the first lever: 8-bit integer weights with one scale
  per 128 inputs. That was their biggest exact-quality win, about three times as accurate as FP8 at the same speed. The
  second is 8-bit activations, the one lossy change that paid off. Our 27B runs Qwen's block-scaled FP8 build, which goes
  through a generic path on the L4s, so this is where to look first. Keep the repo private: its README says nothing
  from it goes into a public repo.

Other `sonpham-org` repos our account can reach: autoresearch-arena (private, write), arc-3, arc-agi-3,
try-harder-harness and AmnesiaBench (public, write), plus the account's other public repos (read).

## 6. Done on the Boss's go (11-Oct, 21:50-22:05 UTC)

**Step 0, Jethro's card.** The idle 27B server was stopped at 21:50 UTC (the container was stopped, not removed; to undo, run
`docker start bubba-arc2-qwen27b` on Jethro). The molecule contest's fold 0 seed 2 training started on the card at
21:52.

**Step 1, the free check.** Script and inputs: `scratchpad/overlap/` of this session. The data is our own outputs:
April's NVARC run copied from the Alienware, and Jethro's NVARC and Qwen runs.

- **The practice sets match well enough.** The 2025 and 2026 public evaluation sets share all 120 puzzle ids, and 114
  are identical in puzzle and answer. Six differ (4a21e3da, abc82100, b6f77b65, d8e07eb2, f560132c, faa9f03d) and were
  dropped from the comparison. Re-scored April NVARC gives 38.67 of 120 (32.2%), 51 of 167 outputs, matching April's
  log. Ten outputs were right only on NVARC's second attempt, and 13 outputs were blank.
- **NVARC is steady puzzle by puzzle.** On the 48 puzzles in both NVARC runs (April's 4090 and Jethro), the
  solved-or-not verdict agrees on 47. So the board's 28-to-34 spread is not per-puzzle chance on our side. It more
  likely comes from run time on Kaggle's machines (how many puzzles finish inside the clock).
- **The two methods are complementary.** On the 88 identical puzzles Qwen's long-think run reached, NVARC scored 28.67
  points and Qwen 22.83. Their union is 40.83, which is **12.2 points above NVARC**. NVARC alone solved 18, Qwen alone
  13, and both solved 13. About half of Qwen's solves are puzzles NVARC misses. Against the capped 36k vote run on all
  114 identical puzzles, the union is 7.7 above NVARC.
- **Merge replay.** Attempt 1 is NVARC's top answer. Attempt 2 is Qwen's answer when Qwen finished thinking on its own
  and NVARC either left the output blank or gave its top answer less than half of its samples. Qwen's turn goes to blanks
  first, then the least sure NVARC answers. The replay counts the tokens each answer cost.

| Qwen speed vs today | Qwen tokens per 88 puzzles | gain over NVARC, percentage points (answers used) |
|---|---|---|
| today (27B, about 3.5 h left after NVARC) | about 1.3M | **+1.7 to +2.8** (5-7) |
| 2x | about 2.5M | +2.7 to +3.2 (12-21) |
| 3x | about 3.8M | +2.7 to +4.9 (22-32) |
| 4x | about 5.1M | +5.5 to +6.1 (31-44) |
| 6x or more | 7.6M+ | +7.8 to +9.5 (42-74): about 32.6% to 42% |

**Reading.** At today's speed the hybrid adds about two to three points, right at the go mark. The gain then climbs
with every speed-up, because the leftover hours, not Qwen's accuracy, decide how many of NVARC's weak puzzles Qwen can
answer. So **speed is the lever**, and section 7 works out where to find it.

**The same curve with rules fixed in advance**, so the story does not rest on a threshold fit to this data:

| Qwen speed vs today | "blank only" (no tuning) | "blank or share under 0.3" (the cliff in the separation check) |
|---|---|---|
| today | +1.1 | +1.7 to +2.8 |
| 2x | +1.1 | +2.7 to +3.2 |
| 4x | +1.1 | +5.5 to +6.1 |
| 6x or more | +1.1 | +6.1 to +7.2 (ceiling: 56 Qwen answers, 6.2M tokens per 88 puzzles) |

The honest range is therefore about +2 at today's speed, about +3 at twice the speed, and about +6 at four times, with
the ceiling near +7. The fitted 0.5 rule's higher top rows (+8 to +9.5) are not counted on.

**Caveats.** The "less than half of its samples" threshold was chosen on the same data, so the middle rows are
optimistic. The "blank only" rule needs no tuning and gives +1.1 points. Each puzzle had one Qwen sample, so single
puzzles are noisy. Qwen 3.8 came out after these practice puzzles were published and may have seen them in training.
Two things argue against a big inflation: a plain 27B scored 26.81 on the hidden board (Hiểu Vy), above our 19%
practice score, and our own board runs (16 and 19) had other problems.

**Follow-up checks (same evening):**
- **Qwen's right answers are new answers.** NVARC had generated Qwen's right grid in only 1 of the 15 outputs where
  Qwen alone was right. So Qwen's answer needs its own slot. Letting NVARC rank Qwen's grid among its own candidates
  would mostly throw it away.
- **NVARC's vote share is a fair warning light** (separation 0.70 on a 0.5 to 1 scale). Where its top answer has under
  30% of the samples, NVARC is right only 18% of the time; above that, 47%.
- **Who wins what.** Puzzles only NVARC solves are larger (median about 2,400 grid cells) than puzzles only Qwen
  solves (about 1,800) or both solve (about 1,700). Qwen also thought much longer on puzzles it failed: a median of
  about 100k tokens on NVARC-only puzzles and 87k on unsolved ones, against 59k to 65k on puzzles it solved.
- **NVARC's real run time.** Tong Hui Kang's public monitor (arc3.huikang.dev) records the time from submit to score
  for every entry. Our v3 (with the second decode pass) took at most 11 h 54 m, and v4 (without it) at most 10 h 23 m.
  These are submit-to-score times, queue included, so they are upper bounds on the run itself. Since v3 and v4 score the
  same within noise, the second pass buys nothing. **At least 1.5 hours are free for Qwen without costing NVARC a
  point.** If v4's figure includes any queue, the real slack is larger. For comparison, nvbanana's entries run 8 to 10 hours, and Tufa's and most others'
  run the full 12.
- **The 27B's layout.** It has 64 layers, but only 16 keep a full memory of the text (4 key-value heads of width 256).
  The other 48 are linear-attention layers with a fixed-size state. So the memory per thinking token is about 64 KB at
  16-bit precision, or half that at 8-bit.

**Verdict: go,** with the speed work built in rather than added later.

## 7. Ideas, ranked (11-Oct night, after the free check)

**Target:** a medal (silver or bronze, top 5-10%) on an average run, with an outside shot at the gold line. Prize
places (60 and up) stay out of reach. ARC-3 keeps its people and its box. Every idea below builds on the old NVARC
notebook as attempt 1 and adds Qwen where NVARC is weak.

1. **The hybrid itself.** NVARC v4 runs first. It needs at most about 10.5 of the 12 hours, and the dropped second
   decode pass gave nothing. Qwen then answers, in this order: puzzles NVARC left blank or timed out on; puzzles where
   NVARC's top answer has under 30% of its samples; smaller puzzles first. Attempt 1 stays NVARC's top answer.
   Attempt 2 is Qwen's answer when Qwen finished thinking on its own; otherwise it is NVARC's second. At today's speed
   that adds about two points, and each speed-up below adds more.
2. **More answers in flight: memory sizing, from Son's method (step 3 in the arc3-speed README).** The 27B's attention
   memory pool held about 344k tokens across the four cards. At 60k to 90k tokens per answer, that is only four to six
   answers thinking at once, and the cards' bandwidth sits idle. The repaired Kaggle notebook (8-Oct) is set to just
   four concurrent requests. That limit explains why speed collapses on long thinking.
   - **Checked against the server (11-Oct):** Jethro's vLLM logs show about 38.7 KB per token of pool with an 8-bit
     attention memory (for example, 59.99 GiB holds 1,662,619 tokens). That is close to the config estimate of 32 KB
     plus the linear-attention state overhead.
   - **The Kaggle notebook already runs 8-bit attention memory**, on the Triton attention backend because FlashInfer's
     8-bit attention is Hopper-only. So that lever is spent.
   - **4-bit weights free about 12 GB.** The 31 GB FP8 build becomes 19.4 GB for josephayanda's public GPTQ copy, which
     keeps the drafter head in 16-bit and runs on L4 through Marlin kernels. That is roughly +300k tokens of pool, about
     twice the answers in flight. Per answer-token, weight reads also drop by about a third, so expect roughly twice the
     speed at depth. Our Jethro measurements were made on a 4-bit build, so the quality is the one we measured.
   - **Also measure** two pairs of cards serving separately against all four together. The L4s talk over PCIe with no
     fast link, so fewer cross-card syncs may win.

   The yardstick is Son's: total tokens per second over wall time with all lanes busy, at realistic depth.
3. **Fewer tokens per answer.**
   - **A cap.** Three-quarters of Qwen's right answers finished within 80k tokens, and the long ones are mostly wrong.
     The replay prefers an 80k cap to none.
   - **A concise-thinking instruction from ARC-3's own experiment** (arc-3 docs, compact-reasoning A/B, 17-Sep). On the
     same 27B it cut reasoning length about in half and tokens per action by 32%. Shorter thinking also makes every
     later token cheaper, because the memory to read stays smaller.

   This needs a check that accuracy holds, on practice puzzles.
4. **Use NVARC's tail (part of the hybrid's build, not a separate one).** As soon as NVARC's queue is empty and only
   its last two puzzles are running, start a 4-bit Qwen server on the two idle cards (it fits two L4s). Start the second
   pair when NVARC finishes. This early server is also what lets a puzzle NVARC times out on go straight to Qwen.
5. **Later: the ARC-3 program loop.** Qwen writes a program and tests it on the example pairs. A program that passes
   every example is near-certain, so it can take attempt 1, and the puzzle can stop early. That is the pattern of
   NVIDIA's public traces, which a forum reading ties to the 77-point team. Our Mac test got 6 of 10 training puzzles,
   and every accepted program was right. It needs an evaluation-puzzle test first, behind ideas 1-3.
6. **Flash-Next: parked behind one measurement, not dropped.** On these cards, with many answers in flight, a
   mixture-of-experts model touches most of its experts every step, roughly twice the 27B's weight reads at 16 lanes.
   So the estimate says it will not beat the 27B where the hybrid needs speed. But that is an estimate, and mikelou1
   reports about 25 on the board from an unoptimized Flash-Next, the same "speed is the lever" story as the 27B. The
   already-built check (about an hour of the four L4s) settles it: measure its total tokens per second at the hybrid's
   lane count next to the 4-bit 27B.
7. **Fine-tuning NVARC (Hiểu Vy's 34.86) waits for a free Spark.** Jethro goes to the molecule contest for about a day.
   Our April recipe failed, so this would be a new recipe, not a retry.
8. **Board timing.** One entry can be pending at a time, and each takes about two days to score. So hybrid v1 goes on
   the board as soon as it passes its card check, at today's speed with ideas 1 and 3's cap. v2 adds ideas 2 and 4
   about a week later, then two or three repeats of the best version. The final two picks are the best hybrid and the
   best NVARC.
9. **Card hours.** Each speed measurement is about an hour of the four L4s, which is two hours of quota. After the
   merge, Son's and Ronen's accounts (about 46 hours left this week between them) can carry the measurements, which
   keeps markbarney's hours for entries.
10. **Paper track (outside ARC-2).** Enter the ARC-3 work (7th of about 4,170) before 9-Nov. It is the strongest story
    we have.

### The earlier plan (superseded by the ideas above)

**Goal:** a medal on ARC-2 without taking anything from ARC-3. Bronze and silver sit about 1 to 3 points above
NVARC's average. Gold (about 42) and the prize places (60 and up) are out of reach in three weeks.

0. **Give Jethro's card back** to the molecule contest by stopping our idle 27B server. ARC-2's next steps do not
   need it.
1. **Free check, about a day:** on the 120 practice puzzles, count what Qwen solves that NVARC misses, using results
   we already have. For NVARC that is the April 4090 run on the Alienware (113 puzzles) plus Jethro's partial run; for
   Qwen it is Jethro's two runs. The 2026 practice set differs slightly from April's (172 test outputs against 167),
   so the first job is to match the puzzle lists. Puzzles that are not in both sets get dropped, or the gate below
   measures nothing. Then replay the merge offline. Attempt 1 is NVARC's top answer. Attempt 2 is Qwen's answer where NVARC left
   the puzzle blank, ran out of time or was unsure; otherwise it is NVARC's second answer. Qwen gets only what fits in
   the hours NVARC leaves, roughly 20 to 30 answers per 120 puzzles, and only answers it finished on its own. **Go if
   this shows about two points or more.** If it does not, ARC-2 rests at 30.97 and the time goes to ARC-3.
2. **Cheap, in parallel:** run the Flash-Next check that is already built (about an hour of the four L4s). It shows
   whether Son's cut serves on these cards and how fast. Flash-Next does about a fifth of the 27B's work per token, so
   if it is much faster it could answer several times as many puzzles in the same leftover hours. A small
   practice-puzzle comparison then decides which model fills the hybrid's second half.
3. **If step 1 says go, build one hybrid notebook.** NVARC runs first on its usual budget (about eight of the twelve
   hours). Then the Qwen model takes the rest of the time on the puzzles NVARC left blank or unsure, shortest first,
   since shorter thinking is more often right. **Verify the eight hours first.** The figure is our own 6-Oct estimate,
   and Kaggle hides scored run times, so it has never been measured on the 240 hidden puzzles. If NVARC needs the
   whole twelve hours, there is no room for a hybrid. Our notebook's fair-share budget can cap NVARC, but that may cost
   NVARC some of its own points. The replay in step 1 should include that cost. The two halves need different Python versions, so the Qwen half runs
   from an unpacked runtime, as the Flash-Next notebook already does. NVARC must release the cards before the model
   loads. The steps are a local test with a fake model, one short check on the cards, then the submission. Two or three
   entries will show whether it clears the noise. The first board read comes about two days after the first submit.
4. **Not doing:** more NVARC reruns (they cannot move the hidden half), or restarting the Mac loop. The daily
   submitter stays off. Fine-tuning is out for now only because no Spark is free. It is not a dead end: a public team
   reached 34.86 with an NVARC fine-tune. If a Spark frees up, it is the next lever after the hybrid.
5. **Later, only if the hybrid pays:** replace Qwen's think-and-answer with the ARC-3-style loop that writes a program
   and tests it on the same puzzles. A program that passes every example is the confidence signal attempt 2 needs.

**Decision for the Boss, today:** stop our idle 27B server on Jethro so the molecule contest can train (step 0). It
is the only time-sensitive item. Steps 1 to 3 follow on his go: step 1 needs no cards, step 2 needs about an hour of
them, and step 3 is the build.

(Steps 0 and 1 are done; see section 6. Step 2, the Flash-Next check, is folded into idea 6.)

**Decision for the Boss, 11-Oct night:** go on building hybrid v1 (ideas 1, 3 and 4) and the speed measurements
(the 4-bit 27B per idea 2, and the one Flash-Next check per idea 6) on the merged team's card hours.

## 8. Build plan, following Son's split (11-Oct night; replaces section 7's order)

Son's split (#arc-2, 8-Oct 22:07): **Son makes Qwen at least 3x faster on the four L4s. We build the solver as if we
already had 3x the tokens and time, and tune it on a small set of hard-but-solvable practice puzzles.** The Boss also
asked for program synthesis in the style of Johan Land. Son's ARC-3 speed recipe (submitted ARC-3 notebook, 39.24) is a
4-bit model, a quantized draft model that guesses ahead (speculative decoding), 8-bit dense layers, trimmed experts,
compressed attention memory, lanes sized to memory, and a startup cache. Its kernels are built for the ARC-3 card, and
Son is porting the approach to the L4s himself.

1. **Time-safe shell first.**
   - A complete answer file is written in the first minutes and rewritten atomically after every puzzle.
   - New work stops at about 10.5 h, and everything is shut down with the final file written by about 11 h.
   - A watchdog kills a hung model server and still writes the file.
   - Every puzzle has caps on thinking tokens and minutes.
   - The pieces already exist in the repaired 27B notebook (8-Oct). The stop logic gets tested locally with a fake
     model, at zero card hours.
2. **Qwen program-writing solver.** Qwen writes a Python transform, which runs on the example pairs. The mismatch goes
   back to Qwen for a capped number of rounds. A program counts only if it reproduces every example. Shorter thinking
   per round comes from ARC-3's concise instruction and a cap. A direct think-and-answer is the fallback.
3. **Tuning set.** Use a small set of hard-but-solvable practice puzzles. Measure on Jethro when it is free, or on the
   Mac, and use no Kaggle hours for tuning.
4. **The old notebook as the floor.** Verified programs run first and take attempt 1. NVARC then answers the remaining
   puzzles on its own time-aware budget and skips puzzles a program already solved, which also lowers the time risk.
5. **Son's serving drops in when ready.** Until then, use the current 27B setup with a 4-bit model.
6. **Cards and entries.** Card time goes only to short checks of the new parts. One entry, sent only when the practice
   numbers say it beats 30.97 on paper. No repeats.

**Does Son's ARC-3 speed recipe carry over to ARC-2? (checked 11-Oct night)** ARC-2 runs a dense 27B (16 full-attention
plus 48 linear-attention layers) on four 24 GB L4s (Ada, no FP4 hardware, PCIe with no fast link). Each puzzle is one
prompt followed by 60-90k tokens of thinking, 240 puzzles under a hard 12 h stop. ARC-3 runs a 125B MoE on one 96 GB
Blackwell card, playing multi-turn games with images.
- **Carries over:**
  - Lanes sized to memory. This is the biggest lever: the notebook runs 4 lanes because the pool fits about 4 to 6
    long answers.
  - 4-bit weights, but as int4 Marlin, not NVFP4, since the L4 has no FP4 hardware.
  - The MTP draft model. It is already on. Tune the draft length at depth; a hot-vocabulary draft head is optional.
  - Startup cache, a minor gain.
  - Measurement discipline: tokens per second at depth, 2 runs to screen, 4 to decide.
  - **Cache hygiene, once the program loop makes ARC-2 multi-round.** The 27B is a hybrid like Flash-Next, so the same
    fragile linear-attention state caching applies. Send history verbatim and drop old thinking so re-reads stay small.
- **Does not carry over:**
  - Expert trimming, because the 27B has no experts.
  - Son's custom kernels, which are built for the Blackwell card and his SGLang fork.
  - 4-bit attention memory. His kernels target Flash-Next's sparse attention, and we already use 8-bit.
  - NVFP4.
  - The image and window-cut fixes.
- **ARC-2 only:** the four cards talk over PCIe, so splitting one model across all four may lose to two copies on two
  pairs of cards (4-bit fits two L4s). Measure it. Also, int4 Marlin turns compute-bound at many lanes on L4, where FP8
  tensor cores may win, so measure both at the target lane count.
- **Plan adjustments:**
  - The NVARC-first or Qwen-first order is decided by practice-puzzle numbers inside one hard deadline, not assumed.
    Qwen-first gives synthesis more time but shrinks NVARC's budget, which may cost it points.
  - Verified-program precision is so far measured only on easy training puzzles. Measure it on evaluation puzzles
    before letting programs take attempt 1.

**Tuning set from ARC-Explainer's difficulty data (11-Oct night).**
- **Source.** ARC-Explainer (`arc.markbarney.net/api/puzzles/stats`) has per-puzzle results from about a hundred model
  runs per puzzle (median 106), covering 114 of the ARC-2 practice puzzles. Median model accuracy per puzzle is 22%, and
  4 puzzles were never solved.
- **NVARC and Qwen win different kinds of puzzles.** Puzzles only NVARC solves are LLM-hard (median 17% of model attempts
  right). Puzzles only Qwen solves are LLM-easier (33%), and both solve the easiest (41%).
- **Difficulty bands**, as points for NVARC / Qwen / union:

  | Band (share of model attempts right) | Puzzles | NVARC | Qwen | Union |
  |---|---|---|---|---|
  | easy (>35%) | 21 | 11.8 | 16.5 | 18.5 |
  | medium (15-35%) | 48 | 15.5 | 13.0 | 23.5 |
  | hard (5-15%) | 21 | 4.0 | 1.5 | 5.5 |
  | very hard (<5%) | 14 | 2.3 | 1.3 | 2.3 |

  Most of the union's gain sits in the medium band. Nothing pays below 5%.
- **The hard-but-solvable tuning set:** 45 practice puzzles that NVARC misses and that 10-40% of model attempts get
  right. Qwen already solves 12 of them (b99e7126, b10624e5, 5961cc34, b5ca7ac4, f931b4a8, 3e6067c3, 898e7135,
  291dc1e1, 7b5033c1, 7b3084d4, b0039139, 9385bd28). The other 33 are where more tokens or program writing must win
  points.

  The list: b99e7126 b10624e5 d59b0160 5961cc34 b5ca7ac4 f931b4a8 3e6067c3 898e7135 edb79dae 291dc1e1 64efde09 7b5033c1
  cb2d8a2c 7b3084d4 7491f3cf 4c416de3 20270e3b e376de54 97d7923e 332f06d7 16de56c4 67e490f4 2c181942 142ca369 409aa875
  cbebaa4b 28a6681f b0039139 89565ca0 35ab12c3 247ef758 c7f57c3e 271d71e2 e87109e9 a47bf94d 4c7dc4dd 8698868d 221dfab4
  5dbc8537 9385bd28 6e4f6532 20a9e565 a25697e4 3dc255db b9e38dc0.
- **Synthetic sets:** superseded by section 9. The hidden-set stand-in is NVIDIA's practice-seeded synthetic puzzles,
  not ARC-Heavy. RE-ARC Bench stays for the loop's mechanics and as a memorization check.

## 9. The hidden set, synthetic data and NVIDIA's writeup (12-Oct)

The Boss asked what the hidden set looks like, what synthetic data we have, and what NVIDIA's 2025 solution teaches.
Scripts: `scratchpad/overlap/scripts/frontier_join.py` of this session. NVIDIA's paper, README and prompts are saved
on the SSD under `kaggle/arc2-refs/nvarc`.

**The practice set predicts the hidden set.**
- **Frontier models.** For models that answered nearly every practice puzzle, ARC-Explainer's two-try practice score
  matches ARC Prize's verified hidden-set (semi-private) score:
  - Claude Opus 4.6 Thinking Max: 83 of 120 (69%) on practice, 68.8% verified.
  - Gemini 3 Deep Think, first version: 48 of 120 (40%) on practice, 45.1% verified.
  - Opus 4.8 Max and Gemini 3.1 Pro are left out. They skipped 11 to 31 puzzles, most likely the hard ones.
  - This rests on two data points, not a validated relationship. The verified figures come from news reports of ARC
    Prize's verification, not from ARC Prize's own page.
- **What "slightly out of distribution" means.** The hidden puzzles are new puzzles of the same make and difficulty: new
  concepts and new combinations, not harder ones. The practice set is a fair difficulty yardstick. The risks are tuning to
  those exact 120 puzzles and models that have already seen them.
- **NVARC's practice score is likely flattered by its own training.** NVIDIA built part of its synthetic data from
  descriptions of the practice puzzles. Its public synthetic set is filed by the base puzzle of each mix; the first
  folder is practice puzzle 0934a4d8, with at least 200 lookalikes. NVARC scores 32.2% on practice against 28.9 on
  average over our four board draws, but that gap has two causes that are not separated: the training leak, and puzzles
  that do not finish inside Kaggle's 12-hour clock. Plan against the board figure.
  - Effect on the merge replay (section 6): on the hidden set, NVARC leaves somewhat more puzzles blank or weak, so Qwen
    inherits a few more slots. Qwen's own practice score may also be flattered if Qwen 3.8 saw these puzzles. Neither
    effect pushes the replay's gain in an obvious direction, so it stands as an estimate.

**NVIDIA's 2025 writeup (the NVARC paper).**
- **The win was the data, not the model.** Approaches overfit the 1,000 training puzzles, so NVIDIA built synthetic
  puzzles in four stages:
  1. Write descriptions. Human descriptions from H-ARC and BARC covered 716 training puzzles. NVIDIA wrote 29 practice
     puzzles' descriptions by hand (20 to 30 minutes each), and Claude Sonnet 4.5 described the other 91 practice
     puzzles and all 1,000 training puzzles.
  2. Have a model mix two descriptions into a new, harder puzzle (266,593 mixes, gpt-oss-120b).
  3. Write an input-grid program with unit tests (126,901 kept). Acceptance was about 70% for mixes of training puzzles
     and 50% for mixes of practice puzzles.
  4. Write the output program 20 times and keep only puzzles where the programs agree. That left 103,253 puzzles of
     about 30 pairs each.
- **Distribution beat volume.** Adding BARC data (ARC-1-derived, the ARC-Heavy family) gave 12.9%. Their own mixes gave
  13.8 to 17.5%. Dropping BARC and adding more practice-seeded mixes gave 27.6%.
- **Model.** Qwen3-4B with a 16-token vocabulary, fully fine-tuned on 3.2M augmented samples (4 nodes of 8 H100s for
  27 h). At test time: a LoRA per puzzle, depth-first decoding, and rescoring under 8 augmentations. Their practice score
  tracked the board despite the description leak. Tiny Recursive Models added nothing in the end.
- **Public material:**
  - 103k synthetic puzzles with programs (338 MB on Kaggle).
  - 3.2M augmented puzzles (1.3 GB).
  - The text artifacts with all descriptions and programs (42 GB).
  - Prompts and scripts (GitHub 1ytic/NVARC).

**NVIDIA's 2026 clue.** Nemotron-SFT-ARC-AGI-v1 (Hugging Face, 18 GB) holds 304k verified multi-turn traces.
- **What they are.** Nine open models (Kimi K2.5, Qwen3-235B, DeepSeek V3.2 and others) solve 73k puzzles by reasoning
  and running Python. A trace is kept only when the answer was right.
- **Sources.** Practice puzzle ids are excluded. Seeds are ARC-2 training, NVARC's augmented puzzles and 20 community
  sets.
- **Blends.** Curated blends hold 67.5k and 207.6k traces. Reasoning without tools makes up 68%; reasoning plus Python,
  28%.
- **Link to the board.** This is most likely what the 77-point nvbanana entry trained on.
- **Licence.** The card's header says "pending review"; its body says CC BY 4.0.

**Johan Land's solver, puzzle by puzzle.** ARC-Explainer holds his V6 results. It is a frontier-model, program-writing
ensemble on paid APIs with no 12-hour limit, so every figure here is an upper bound, not a forecast.
- **Overall.** It solved 74 of the 120 practice puzzles in two tries, and 69 of the 108 we compare on.
- **Who covers what.**
  - It gets 16 of the 17 puzzles only Qwen solves and 28 of the 55 that neither of ours solves.
  - It gets only 9 of the 17 that only NVARC solves, and it misses about ten that NVARC solves.
  - So test-time-trained guessing (NVARC) and code writing (Qwen, Johan Land) cover different puzzles, and the hybrid
    keeps both.
- **Tuning set.** Of the 33 tuning puzzles Qwen misses, Johan Land solves 23; those 23 are the target list. The other 10
  (20a9e565 221dfab4 247ef758 3dc255db 4c416de3 4c7dc4dd 64efde09 89565ca0 a25697e4 b9e38dc0) stay as a stretch and do
  not drive choices.
- **Ceiling.** NVARC plus Qwen plus Johan Land would reach 80 points on the 108, against 34 for NVARC and 50 for NVARC
  plus Qwen. That is a ceiling, not a target.

**The other sources ARC-Explainer links, and what each is good for.**
- **Verified programs for 116 of the 120 practice puzzles** (cristianoc's abstraction dataset, a typed Python DSL with
  reusable abstractions). These go into a helper library for Qwen's programs. Used as prompt examples, they would hand
  over the answers to the very puzzles we tune on, so the tuning check runs on lookalikes instead.
- **RE-ARC Bench** (David Lu's 120 hardest RE-ARC generators, recoloured and rotated, with a new seed every draw;
  ARC-Explainer runs it). Its puzzles are fresh and unseen, but its concepts come from ARC-1. Use it for the loop's
  mechanics and as a memorization check, not as the hidden-set stand-in.
- **ARC-Heavy (BARC lineage) and ConceptARC.** These are easier ARC-1-style sets, and NVIDIA found BARC hurt. ARC-Explainer
  has no model runs on them, so they cannot be matched for difficulty. Not a stand-in.
- **ARC-CDG** (cdg.openai.nl, curriculum lessons). Too simple to stand in for the hidden set.
- **H-ARC human descriptions** of ARC-1 training puzzles: the seed of NVIDIA's first stage.

**How we use it.** None of this needs training in the next three weeks.
1. **Lookalike tuning set.** Take NVIDIA's synthetic puzzles built from the 23 target practice puzzles, plus those built
   from the 12 Qwen already solves as a regression guard, plus one fresh RE-ARC Bench draw. Whether all 23 targets have
   their own folders gets checked when the set is downloaded. If some do not, their lookalikes come from the mixes that
   used them as the second puzzle. If Qwen scores far lower on the
   lookalikes than on the practice originals, its practice score is memory, and tuning moves to the lookalikes.
2. **Program precision.** NVIDIA's synthetic puzzles have about 30 pairs each. Show Qwen four, then test its passing
   program on the rest. That rate decides whether a program takes attempt 1 over NVARC, and it spends no practice puzzles.
3. **Helper library.** Collect the common operations (objects, flood fill, symmetry, crops, recolours) from the verified
   practice programs and NVIDIA's generator programs, and give them to Qwen's Python. Programs and thinking get shorter,
   which is the speed lever on our side of Son's split.
4. **Worked example.** Put one or two short write-test-fix traces from NVIDIA's set in the prompt as the example of the
   loop.
5. **Fine-tuning is the bigger lever,** and it was NVIDIA's route in both years. Options are Qwen on NVIDIA's code traces,
   or NVARC's model on more lookalikes (Hiểu Vy's 34.86 is a fine-tuned NVARC). It needs a Spark for days, so it comes
   after the deadline-safe build and only if a Spark frees.

**Downloads this needs (to the SSD; not yet done):**
- NVIDIA's synthetic puzzles (338 MB).
- The abstraction dataset (a small Git repository).
- NVIDIA's traces (18 GB; the curated blends alone if space is tight).
- The 42 GB artifacts only if we need NVIDIA's descriptions of the practice puzzles.

## 10. 12-Oct decisions and the plan from here (01:45 UTC)

**The Boss's calls (12-Oct, 01:00-01:40 UTC):**
- Speed is the priority.
- ARC has priority on Jethro over the molecule contest.
- Program synthesis is parked.
- Bigger speed budget, on markbarney only, since it is the only account in ARC-2.
- Jethro does accuracy checks, not speed tests.

**Done on those calls:**
- **Reserve cut.** markbarney's ARC-2 reserve went from 24 h to 14 h: 12 h for the scoring run plus 2 h for our short
  version run. The setting is `version_h` in `~/bubba-workspace/tools/kaggle/kaggle_gpu_hours.py`, and
  `docs/kaggle-gpu-hours.md` is updated. Spendable this week went from 4.4 h to 14.1 h.
- **Speed loop notes updated.** The loop's `PROGRAM.md` (in `~/bubba-workspace/docs/arc2-tps-autoresearch/`) now says
  markbarney only, several measurements per run (startup is about 16 of each run's 40 minutes), and no Jethro speed tests.
- **Jethro speed sweep stopped** (01:40 UTC). Bubba's helper had restarted our 27B server there for draft-depth and
  cache sweeps. The container is stopped, and notes are on Jethro (`runs/speed-sweep-20261011/STOPPED-...txt`) and in
  `skills/dgx-spark/SKILL.md`. The molecule training is untouched and still on the card.

**Bubba's speed loop (Son's ask, from 00:50 UTC).**
- **How it runs.** A fresh Opus every 30 minutes runs one 40-minute bench on Kaggle 4xL4 (`tools/arc2_tps_bench`).
  Each bench costs about 1.3 h of quota, because 4xL4 bills at double rate (confirmed: v1's 16 minutes cost 0.54 h).
- **Runs so far:** one on Ronen's account landed on 2xT4 and was void. v1 on markbarney crashed in its bench cell (a
  numpy import clash after the wheelhouse install), but it logged the startup phases: wheel install 6.5 min, compile
  2 min, warmup 2 min, about 16 min to first token. v2 was running at 01:23 UTC.
- **Baseline to beat:** 381 tok/s on short prompts with 16 lanes. The KV pool is 344k tokens, so only about 5 lanes fit
  at 60k context and 2 to 3 at 110k. The pool sets the lane count at long context.

**My thoughts to Son (#arc-2, 01:02 UTC):**
- His 1,000 tok/s target is about two full xhigh tries per task, the setting where ARC Prize measured 42%.
- Measure at depth only.
- The order of tricks to try: K4V4 (after checking its sm_89 kernel path), int4 Marlin weights, 2xTP2 against TP4,
  async scheduling and graph sizes, then MTP depth.
- Run a quality gate on every lossy trick.
- Cap thinking near 90k: answers past 90k were right 8% of the time, against 33-57% below it.
- The run shape follows the speed: below about 600 tok/s, NVARC goes first; around 1,000, Qwen alone with two tries.

**Plan, in order:**
1. **Accuracy checks on Jethro.** These are mine.
   - **Baseline:** Jethro's own 27B setup (NVFP4 weights) with FP8 KV, xhigh thinking, a 90k cap and natural-first
     answers.
   - **Screen (fast, about 30-40 minutes per setting):** prefill a fixed set of long real traces under each lossy
     setting and compare token log-probabilities with the baseline (mean log-likelihood shift and top-1 agreement).
   - **Confirm (overnight, only for a setting the Kaggle loop wants to ship):** a paired accuracy run on about 24
     practice puzzles the baseline solves naturally, 2 samples each, comparing the right-answer and natural-finish
     rates.
   - **Compare like with like.** The lossy format tested must be the one the L4s would run.
   - **Sharing the card.** The checks share the card with the molecule training. If that is too slow, pause the
     molecule queue (the Boss: ARC has priority).
   - **Reporting.** Each verdict goes to #arc-2 for Son.
2. **The notebook's Qwen half moves to plain long thinking,** with two tries per task, a 90k cap and natural-first
   voting (the Jethro w4-vote notebook's prompt, parse and force-close functions). It runs inside the time-safe shell
   already built (`arc2/kaggle_kernel_hybrid2`: atomic answers, a hard stop, either engine order, 5 of 5 fake
   end-to-end tests and a full notebook simulation passing). It takes whatever server flags the speed loop finds.
   Below about 600 tok/s, NVARC runs first; around 1,000, Qwen alone.
3. **Parked:** the program-writing solver (`arc2/synth`, 6 of 6 tests, two easy puzzles verified on the real 27B), the
   lookalike set (`kaggle/arc2-refs/lookalikes-tuning35` on the SSD) and the downloaded NVIDIA data.

Nothing is committed or pushed yet: `arc2/synth/`, `arc2/kaggle_kernel_hybrid2/` and this doc.

## 11. The 4-bit options (12-Oct, 02:00-03:00 UTC)

**The Boss (02:05 UTC):** get to 1,000 tok/s, which he expects to be worth about 40 and a silver medal. "There's definitely a
4-bit option, Dr. Opus. We're counting on you."

**What the Kaggle stack can and cannot do.**
- The notebook's vLLM is the stock PyPI 0.19.0 wheel. The wheelhouse's SHA256 equals PyPI's, so this is inspected, not
  inferred. 0.19 has no 4-bit KV cache: fp8 is its smallest.
- 4-bit KV arrived later. `turboquant_*` and `nvfp4` came in 0.20, and `int4_per_token_head` in 0.26: int4 with one
  Hadamard rotation and one fp32 scale and zero point per token per head. In 0.31 (5-Oct) the TRITON_ATTN backend lists it
  and accepts every GPU, so on the L4 it is a vLLM upgrade plus one flag, not a kernel port.
- Its code file is byte-identical in 0.26, 0.31 and Jethro's build, so a check on Jethro is like-for-like.
- 0.31 pins torch 2.13 (CUDA 13; the L4 driver 580 supports it). It also adds `speculative_config.attention_backend` and
  `kv_cache_dtype`, so the MTP drafter can be pinned to Triton explicitly.
- Son's ARC-3 K4V4 is custom SGLang kernels for one RTX PRO 6000 (sm_120), so it does not transfer. His method does.
- 4-bit weights work on 0.19 today. The candidate is RedHatAI/Qwen3.8-27B-INT4: compressed-tensors W4A16, group 128, AWQ
  plus GPTQ. The GDN layers, lm_head and MTP layer stay BF16, so MTP keeps working. It is 19.5 GB against 30.9 GB for FP8,
  has calibrated FP8 KV scales, and RedHat reports 98.5% of BF16's GPQA score and 98.7% of its AIME25 score.
- Bubba's loop measured the real Kaggle KV pool at about 1.09M tokens. The 344k "KV cache size" line undercounts on this
  hybrid model. That is about 15 lanes at 60k, so the pool binds at real depth and 4-bit KV about doubles the lanes.
- Other speed candidates for the loop: z-lab/Qwen3.8-27B-DFlash2, a 3.8 GB block-diffusion drafter. Its card shows
  acceptance 5.3 against MTP's 4.7 on MATH-500 and 1,368 against 1,023 tok/s at concurrency 8 (their hardware). vLLM
  0.26+ has `dflash`. There is also RedHat's DSpark drafter.

**Accuracy checks on Jethro (running).** Code is in `arc2/accuracy/`. Son's metrics are from arc3-speed
`tools/live/kl_compare.py`: mean |delta logprob|, share moved over 0.5, top-1 agreement and recorded-token logprob.
- **Corpus.** `gen_traces.py` records the 27B's own xhigh thinking, token-exact. It uses the w4-vote notebook's prompt,
  sampling and forced close, with a 90k cap, streamed to disk.
  - 24 practice puzzles: the 19 that q38-longthink solved naturally, plus 5 others.
  - Unsloth NVFP4 weights with fp8 KV, MTP 3 (acceptance about 3.3-3.6), 24 lanes, about 200-300 tok/s.
  - Started 02:21 UTC. It ends when the longest sample ends, around 05:00 UTC.
- **Screen.** `after_gen.sh` then runs `run_screen.sh`: one server per setting, the corpus scored teacher-forced, every
  setting compared with the control. The summary goes to `~/arc2/opus-acc/runs/screen1/summary.txt`.
  - Control: the official FP8 weights with fp8 KV, TRITON_ATTN.
  - Floor: the control scored again with different batching.
  - Settings, in order: INT4 weights; int4 KV; both together; int8 KV; BF16 KV (the reference); turboquant k8v4;
    Jethro's NVFP4 weights.
- **Gate, written before any number.** F is the floor and R is BF16 KV against the control, the fp8 cost already shipped.
  - PASS: drift at most R + F, mean recorded-token logprob down less than 0.01, and top-1 agreement within one point of
    R's.
  - FAIL: drift over 2(R + F), or logprob down more than 0.03.
  - Anything in between goes to a paired accuracy run on Jethro.
- **Molecule pause.** Son's CASMI trainer on Jethro was paused at 02:25 UTC with SIGSTOP, on "ARC has priority". It
  doubled generation speed. The claim heartbeat still runs. Resume with
  `kill -CONT $(cat ~/arc2/opus-acc/casmi_paused_pids.txt)` once the screen ends.

**Kaggle 4-bit speed bench.** `arc2/kaggle_bench_4bit/`: `build_bench4.py` with `bench4_cell.py`.
- Kaggle refuses internet on 4xL4 for this competition ("Internet cannot be enabled for this competition with the
  current accelerator"). So vLLM 0.31.0 comes from an offline wheelhouse: the output of the CPU-only notebook
  markbarney/arc2-vllm031-wheelhouse, which uses no GPU hours and runs `pip download` in the same docker image. The same
  wheelhouse would serve a submission.
- Kernel markbarney/arc2-tps-bench4, internet off. Setting C uses josephayanda's public GPTQ W4A16 model already on
  Kaggle (the w4-vote notebook's model), so nothing has to be uploaded. The Jethro screen tests RedHat's INT4 instead.
  Josephayanda's copy is Kaggle-only, and the Mac-to-Jethro link (about 3.5 MB/s) makes a copy to Jethro slow, so it
  waits.
- **Settings.** A is FP8 weights with fp8 KV, the new version's own baseline. B is int4 KV. C is 4-bit weights with int4
  KV; it falls back to fp8 KV if int4 KV fails to start.
- **Measurement.** Each setting runs 16 then 32 lanes at about 20k context. Decode tok/s comes from /metrics over a
  75-second window once every lane decodes and nothing waits, along with MTP acceptance, ms per step and the engine's KV
  capacity lines. Cap 85 minutes, about 2.8 quota hours.
- Tested against a fake server: `test_bench4.py` passes.
- It is pushed only when Bubba's v3 run ends (about 03:50 UTC), one run at a time.

**The long-thinking notebook (built and tested, not pushed).** `arc2/kaggle_kernel_longthink/build_longthink.py`
assembles the submission-shaped notebook from our w4-vote notebook. That notebook is Delong Yang's pipeline at xhigh,
with the forced close at the cap and voting.
- **What it adds.** The natural-first rules from the Jethro long-think run, embedded verbatim from bubba-workspace
  `tools/arc2/jethro_vote_run.py`. A 90k thinking cap, up to three samples a task (a third only for unsettled tasks),
  and no new sample in the last 45 minutes.
- **Server choices.** Official FP8 or josephayanda's GPTQ W4A16 weights. vLLM 0.19 (the wheelhouse dataset) or 0.31
  (our offline wheelhouse, which adds `int4_per_token_head` and pins the drafter to Triton). KV format, lanes and MTP
  depth are settings too.
- **Commit runs.** `--evalbench-min N` makes a commit run the real pipeline on the public evaluation set for N minutes.
  It reports tokens/s per five-minute window from /metrics, plus how the finished samples scored. That is Son's
  real-conditions measuring stick, with answers.
- `test_longthink.py` passes. It execs the notebook's cells against a fake server:
  - natural tasks settle after two samples and score right;
  - all-forced tasks draw a third sample and are still parsed;
  - every request stays inside the context window;
  - the submission is valid;
  - the measuring stick runs.

**First speed numbers (12-Oct, 03:38-05:01 UTC; full rows in the speed ledger).**
- **Bubba's v3 real-pipeline baseline** (vLLM 0.19, 16 lanes, xhigh): 260 tok/s from ready and 210 from kernel start.
  It goes from 330 to 230 tok/s as context grows. Steps take 180-225 ms, and MTP acceptance drops from 4.5 to 3.25 past
  30k. The pool is at 95% with 16 lanes by 60k.
- **bench4 v2 on 0.31, 16 lanes at about 20k.**
  - fp8 KV: 361 tok/s, 187 ms/step. About 0.19's speed, so the upgrade alone buys little.
  - int4 KV: 321 tok/s, 216 ms/step. The step is 15% slower and the pool 57% larger.
  - 32 lanes were not measured cleanly: added lanes starved behind decoding ones, and the pool overflowed. Steady
    stretches with 19-23 lanes ran 310-390 tok/s, about the same as 16 lanes. Lane scaling is not settled yet.
- **0.31 turns prefix caching on (GDN cache in 'align' mode).** Correction from bench5: turning it off barely changed
  the pool a lane uses. The real per-lane cost is about 23-25k tokens of GDN state with MTP6 or DFlash2. Off is
  harmless, but it decides whether the forced close at the thinking cap recomputes the whole context.
- **bench5 (running from 05:05 UTC):** MTP 6 against DFlash2 at 8, 16 and 32 lanes started clean, prefix caching off,
  with one profiler window at 32 lanes. If throughput stays flat as lanes grow, the step time scales with tokens, and
  4-bit KV (more lanes) does not help. The profile then says which kernels to attack.

**Where the step time goes, and the first accuracy verdict (12-Oct, 05:00-07:20 UTC).**
- **bench5 (MTP 6, fp8 KV, prefix caching off, clean fills, 16k):** 8 lanes 283 tok/s at 119 ms/step; 16 lanes 381 tok/s
  at 182 ms. The step grows about 8 ms per lane, so throughput saturates near 550 tok/s whatever the lane count.
  1,000 needs a cheaper step, not more lanes.
- **Per lane, vLLM reserves (1 + k) GDN state pages** (about 34k attention-token equivalents at k=6), so lanes are also
  expensive in memory. 4-bit KV does not shrink the states.
- **Profile at about 13 lanes, about 151 ms of kernels per step:**
  - Marlin FP8 weight-only GEMMs: 40 ms;
  - NCCL all-reduce over PCIe: 36 ms;
  - Triton attention: 31 ms;
  - lm_head GEMMs: 18 ms;
  - logits all-gathers: 11.5 ms;
  - GDN: 6 ms.
  MTP's six sequential drafts make the logits path cost about 30 ms.
- **bench6 (DFlash2) died of OOM at its first batch.** It needs utilisation 0.90, and it is parked.
- **bench7 (running):** 4-bit weights as the only change.
- **Jethro gate:** RedHat INT4 weights are BORDERLINE: drift 0.067 against a floor of 0.016 and a BF16-cache
  reference of 0.026, top-1 96%, the model's own thinking 0.012 nats a token less likely. A paired accuracy run decides,
  and only if the speed gain is worth it.

**The new best, and where the rest of the time goes (12-Oct, 07:30-08:30 UTC).**
- **bench7 v2, 4-bit weights only:** +6-7% (16 lanes: 408 against 381 tok/s). Small gain and a BORDERLINE drift, so
  dropped for now.
- **bench8, the DFlash2 drafter (z-lab, k=7) on the 4-bit weights:** 474 tok/s at 16 lanes and 379 at 8. That is +16-29%
  over MTP 6 and lossless. It needs utilisation 0.90 and 4096 batched tokens, or it dies of OOM at the first batch.
- **Profile at 16 lanes:** communication is now half the step (all-reduce 62 and the logits gather 11, of about 155 ms
  of kernels; an earlier "gathers 21" counted the same gather twice). The four L4s talk
  through the host bridge at about 4.4 GB/s, and no NCCL setting helped. The next gains need custom collectives
  (quantized all-reduce, sharded sampling) or a different split of the cards. This is Son's ARC-3 kernel territory.
- **Jethro screen, final:** int4 KV PASS (drift 0.036), but not wanted for speed. RedHat INT4 weights BORDERLINE (0.067),
  dropped on speed, not accuracy. NVFP4 (Jethro's own weights) measures 0.057 even on its own traces, so any
  weight-format swap costs about 0.06 here.
- **471 tok/s is a 16k-depth number.** At submission depth the pool holds about 8 DFlash2 lanes, not 16 (334 tok/s at
  8 lanes and 16k). The real figure needs the Friday pipeline run.
- **bench9 (running):** DFlash2 on the official FP8 weights, the shippable lossless setting.
- **Hours:** about 0.5 h are left of this week's spare markbarney GPU time after bench9; the next refresh is Fri 16-Oct
  20:00 EDT. A real-depth pipeline run (about 80 min, about 2.7 h of quota) waits for the refresh.

**Afternoon 12-Oct: what the next Kaggle hours test (Dr. Opus).**
- **Posted to Son in #arc-2** with the Boss's go: the results, a correction of the earlier "23 lanes" answer, and a
  question whether arc3-speed already has a quantized all-reduce or sharded-sampling path.
- **vLLM 0.31 already ships sharded sampling** (`--enable-batch-sharded-sampling`, an all-to-all in place of the
  logits all-gather), and our model and DFlash2's runner support it. Worth about 5% at 16 lanes, lossless.
- **At real depth, memory caps the DFlash2 lanes.** Each lane keeps eight fp32 copies of the recurrent (GDN) state,
  about 0.3 GiB a card, and DFlash2 leaves a smaller pool (8.61 against 10.69 GiB a card for MTP6). So DFlash2 fits
  about 13 lanes at ~45k average depth where MTP6 fits ~17, which shrinks its edge. vLLM's own startup log says
  about 0.9 GiB a card goes unused; an explicit 9.2 GiB pool claims most of it.
- **Built, held for the Friday refresh:** bench10 (sharded sampling, the explicit pool, more NCCL settings and a
  two-pair timing for TP2 x DP2) and two full-pipeline notebooks: the safe one at 12 lanes and a tuned one at 14
  lanes that is used only if bench10 confirms its parts. Every five-minute window of the full run now records
  preemptions and drafter acceptance, so the depth effect is visible.

**Evening 12-Oct: hours freed, tests moved up (Dr. Opus).**
- **Scoring a competition entry does not use our weekly Kaggle hours; only the commit run does.** Kaggle's own
  numbers show it: six ARC-2 entries scored inside one week the allowance couldn't have paid for, and the hours read
  flat while knee entries scored. The hours tracker had held back time for scoring, so this freed about twelve hours
  this week. Its web page had also gone stale (a lapsed login) and is fixed.
- **Son's "wawa" (INT8 weights and math):** borderline on accuracy, the largest drift of anything tried. bench10
  measures its speed.
- **Running now:** bench10 (the A/B comparison) and the real-depth dress rehearsal (12 lanes). Son's lanes x context
  sweep, including his pass plan as a memory-based admission switch, is built and runs next. Then a submission.
- Full handoff with run names and how to read them: top of bubba-workspace docs/arc2-tps-autoresearch/LEDGER.md.
