# Stand-in solver tests of harness ideas (a)-(d), 2026-10-28

Requested by Lattice for Jack (10-28 12:20 CT). Copies of the two reports sent to .lattice-inbox. Scripts: scripts/standin_harness/.

## Harness ideas (a)-(d) on the Haiku stand-in: results (10-28, 12:56 CT)

The Luna table follows in a separate file in about 1 h. The Luna baseline is already in: **20/42 attempt_1 (48%)**, about 2.6 min and 37k tokens per output at max effort.

## Setup
- **Tasks:** ARC-AGI-2 public eval only. 30 tasks / 42 outputs: 24 tasks with Flash-Next's per-task solve rate >= 0.5 (from fn_eval_solverates_20261025), plus 6 multi-test tasks at 0.2-0.5.
- **Solver:** a Claude Haiku subagent. It got the prompt as a file under an opaque name (T00..T29), with no task ids. Solutions were never exposed. I audited every transcript: the only tool calls were reading the solver's own prompt and job files, writing its answer and sol.py, and running check.py.
- **Scoring:** one pass per arm per output, scored offline on attempt_1. Every arm is paired against **baseline pass 1** (ARC Prize system prompt, reasoning only, no tools) on the same 42 outputs.
- **Baseline:** pass 1 = 24/42 (57%), pass 2 = 22/42, either pass correct = 29/42.

## Results
| idea | correct | vs baseline p1 (wins/losses) | mean output tokens per output |
|---|---|---|---|
| baseline (ARC Prize prompt) | 24/42 | n/a | 74k |
| (b) ledger prompt (h_m15_minimal_ledger) | 20/42 | 3 / 7 | 80k |
| (c) direct answer, written in the same turn before any code runs | 25/42 | 5 / 4 | (included in the row below) |
| (c) same context: program run on all demos, up to 3 fix rounds, **submit the program's output when all demos pass** | **32/42** | **9 / 1** | 98k (+33%) |
| (c) as above, but the solver's hand-copied final grid | 29/42 | 7 / 2 | |
| (c) repaired answer vs its own direct answer | 32 vs 25 | **7 / 0** | |
| (c) two attempts: direct + repaired | 32/42 | baseline's 2 passes: 29/42 | |

(c) detail: 40/42 programs passed every demonstration, and 32/40 of those were right on the test (80% precision when train-passing).

### (a) Later test inputs of multi-test tasks (12 outputs)
| arm | correct | wins/losses | cost |
|---|---|---|---|
| independent solve (baseline p1) | 6/12 | n/a | 74k tokens |
| rule transfer (fresh solver, given the rule text written while solving test 0) | 7/12 | 2 / 1 vs independent; 2 / 0 vs chained | **34k tokens** |
| chained (the same conversation continues with the next test input) | 5/12 | 1 / 2 vs independent | about 46k extra tokens |

### (d) Answer selection from a pool of 3 no-tool samples (baseline p1, baseline p2, ledger p1)
| rule | solved (either attempt) |
|---|---|
| first two samples | 29/42 |
| dedupe + vote (count), top 2 | 30/42 |
| dedupe + vote, attempt_2 = the candidate whose rule overlaps least with attempt_1's | 29/42 |
| oracle (any sample correct) | 30/42 |

## Reading
1. **(c) direct-first + same-context repair is the only clear win:** +9/-1 against the baseline, sign test p ≈ 0.01. Against its own direct answer it converted 7 and broke 0. Submit the program's output rather than the model's copy, because hand transcription cost 3. Cost is +33% tokens.
2. **(b) ledger hurts this solver** (3 wins, 7 losses). This matches the 10-26 batch, where prompt checklists traded blank answers for wrong ones.
3. **(a) rule transfer at least matches chaining** on accuracy (7 vs 5, n=12, within noise) and needs about 1/3 of an independent solve's tokens. The token saving is the robust part.
4. **(d) is flat**, because a pool of 3 has almost no headroom (oracle 30 vs 29-30). Testing (d) properly needs a bigger pool, 8 or more samples.

## Caveats
- Haiku runs as a tool-using agent and writes Python well. So (c) measures the value of executed feedback for a capable coder; whether Flash-Next can write the turn-1 program is the separate check you flagged.
- The panel leans easy (Flash-Next solve rate >= 0.5) so that the baseline lands in the 20-70% band; n=42, so treat ±3 as noise.
- Files: `/tmp/claude-1000/-home-jcole75-arc2026/93ba9d46-e260-4c23-9483-f92edd347b67/scratchpad/hx` (out/<arm>/T##_k_p#.json, work/hC/*/sol.py). Scripts were copied to `scripts/standin_harness/` (analyze.py, audit.py, check.py, panel42_idmap.json).

## Harness ideas (a)-(d) on the GPT-6 Luna (max) stand-in: results (10-28, 15:41 CT)

Same panel and scoring as the Haiku file (20261028-1256-harness-haiku.md): ARC-AGI-2 public eval, 30 tasks / 42 outputs, one pass per arm, attempt_1, paired against **baseline pass 1** (ARC Prize prompt, reasoning only).

Solver: `codex exec -m gpt-6-luna -c model_reasoning_effort=max`, one isolated directory per job, prompt given as a file, no task ids, solutions never exposed.

**Baseline:** pass 1 = 20/42 (48%), pass 2 = 19/42, either pass correct = 24/42. That is about 2.6 min and 36k tokens per output, so it sits closer to Flash-Next level than Haiku (57%).

## Results
| idea | correct | vs baseline p1 (wins/losses) | tokens per output |
|---|---|---|---|
| (b) ledger prompt | 18/42 | 6 / 8 | 39k |
| (c) direct answer, written before any code runs | 23/38* | 6 / 2 (baseline 19/38) | (included in the row below) |
| (c) same context: run on all demos, up to 3 fix rounds, **program's output when all demos pass** | **32/38*** | **13 / 0** | 60k (+67%) |
| (c) as above, but the model's own final grid | 28/38* | 11 / 2 | |
| (c) repaired answer vs its own direct answer | 32 vs 23 | **10 / 1** | |
| (c) two attempts: direct + repaired | 33/38* | baseline's 2 passes: 23/38 | |

\* **4 code-repair outputs are missing:** T00_0, T01_0, T01_1, T02_0. My first prompt version stopped Codex from reading prompt.txt. I killed those jobs and the reruns hadn't finished by the 20-minute cutoff, so all (c) rows are on the remaining 38.

(c) detail: 37/38 programs passed every demonstration, and 31/37 of those were right on the test (84% precision).

### (a) Later test inputs of multi-test tasks (12 outputs)
| arm | correct | wins/losses vs independent | cost |
|---|---|---|---|
| independent solve (baseline p1) | 5/12 | n/a | 36k tokens |
| rule transfer (fresh session + the rule Luna wrote for test 0) | 4/12 | 3 / 4 | **32k tokens** |
| chained (`codex exec resume` of the test-0 session, next input inline) | 5/12 | 2 / 2 | about 46k extra (82k cumulative per session) |

Transfer vs chained: 1 win, 2 losses.

### (d) Answer selection from a pool of 3 no-tool samples (baseline p1, baseline p2, ledger p1)
| rule | solved (either attempt) |
|---|---|
| first two samples | 24/42 |
| dedupe + vote, top 2 | 24/42 |
| dedupe + vote, attempt_2 = the candidate whose rule overlaps least with attempt_1's | **25/42** |
| oracle | 27/42 |

## Reading (both solvers)
1. **(c) direct-first + same-context code repair wins clearly on both.**
   - Haiku: +9/−1 against the baseline; 7/0 against its own direct answer.
   - Luna: +13/−0 against the baseline; 10/1 against its own direct answer.
   - Train-passing programs are right on the test 80-84% of the time.
   - Always submit the program's output, not the model's transcription: that is worth +3 on Haiku and +4 on Luna.
   - Cost is +33% tokens on Haiku and +67% on Luna.
2. **(b) ledger is negative on both** (Haiku 3/7, Luna 6/8). Drop it for these solvers.
3. **(a) is a wash on accuracy.**
   - Haiku: transfer 7, chained 5, independent 6 (of 12).
   - Luna: transfer 4, chained 5, independent 5.
   - The robust part is cost: transfer is about 1/2 to 1/3 of an independent solve and cheaper than chaining. n=12 cannot resolve accuracy differences of ±2.
4. **(d) is small:** at most +1 on Luna (most-different-rule pick, 25 vs 24) and +1 on Haiku (vote, 30 vs 29). A pool of 3 caps headroom (oracle 27 / 30); testing (d) properly needs 8 or more samples per output.

The open question for Flash-Next is whether it can write the turn-1 program at all. Earlier notes say Flash-Next keep-256 can't write a follow-up code turn, but programs requested inside the first turn were right 16/20 when train-passing. So the transferable form is: program in turn 1, harness runs it on the demonstrations, then submit its output when it passes and fall back to the direct answer when it doesn't. That is the (c) "direct + repaired" two-attempt layout without the repair turns.

Files: `/tmp/claude-1000/-home-jcole75-arc2026/93ba9d46-e260-4c23-9483-f92edd347b67/scratchpad/hx` (out/{B,L,C,Cfirst,LT,LCh}/, luna_jobs/*/log). Scripts: `scripts/standin_harness/`.

## Real-model smoke of `arc2_loop --mode select` (local 3090, Qwen3.8-27B W4A16, 10-28 evening)

The farm S1 arm command was run as fnx_acc builds it, on 3 eval tasks (4 outputs). Run dir: `/media/jcole75/8T/arc2026-runs/select_smoke_20261028`.

- **Without `--tail-resume`:** 1/4. 2ba387bc had its program pass 4/4 demonstrations, agree with the direct answer, and be correct (21k tokens). The other 3 outputs hit 65,536 tokens inside thinking, with no code and no grid.
- **With `--tail-resume --tail-resume-total 98304 --tail-force-tokens 4096`, on the 3 capped outputs:** 2/3.
  - 20270e3b test 1 finished on its own after 25k more tokens. Its program passed 4/4 demonstrations, matched the direct answer, and was correct.
  - e8686506 was forced. Its program passed 2/2 demonstrations and was correct.
  - 20270e3b test 0 was forced. Its program failed the demonstrations and its written grid was wrong (5x9 against a 5x10 truth).
- **Combined:** 3/4 with resume against 1/4 without, at about 94k tokens per resumed output. farm_box_score parsed both runs, and the usage includes the resume calls.

## Flash-Next follow-up (10-29): code line closed
Lattice's farm c2 P06 run (Flash-Next r64 settings, temperature 0.6, `--program`): 62 of 127 outputs correct against 65 for temperature 0.6 alone, using 11.6M tokens against 8.9M.

The offline check on the P06 records (`/media/jcole75/8T/arc2026-runs/farm_c2_20261029/b*/.../v_P06`):
- **Verified programs:** 14 of 101 checked replies had a program that passed every demonstration. 13 matched the model's own grid (8 correct, 5 incorrect).
- **One disagreement:** db695cfb, where the program was correct and the model's grid was not.
- **Why so few pass:** about 40 of the 59 failing programs did not compile. 25 are IndentationErrors, where Flash-Next drops one indentation level inside a loop or `if`; the rest are pseudo-code lines.
- **Indentation repair:** re-indenting and keeping only candidates that pass every demonstration fixed 5 programs. 4 were correct, but the model's grid was already correct in all 4, so the gain is 0.

Unlike the stand-ins (Haiku, Luna), Flash-Next gets no accuracy from code, so select mode (S1/S2) stays unrun.
