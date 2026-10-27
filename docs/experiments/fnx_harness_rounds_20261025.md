# Flash-Next harness rounds for the > 60 % goal (from 2026-10-25)

Setup (all rounds): RTX PRO 6000, FN keep256_reapsum_tau, INT8 dense, FP8 KV, TP1, 40 lanes, 64k cap, 98,304 context,
ARC Prize prompt, xhigh, chain-tests, panel_v60 (60 unused eval outputs; seed noise ±5), every variant's client on the
same server at once (fnx_acc FNX_ACC_VARIANTS). Scorer: scratchpad hv_score.py (a1, a1|a2, two-variant unions, and the
second-attempt view: P(solve | control's first answer failed)). Adoption rule: union with control ≥ control + 4 of 60,
or conditional yield ≥ 0.15 (first-pass rerun yield is ~0.09).

## Round 1 (hv-r1a, hv-r1b; 10-25 14:44–16:52 CT, $3.40)
| variant | a1 | a1∣a2 | capped | mean tokens | union with control | conditional yield |
|---|---:|---:|---:|---:|---:|---:|
| A0 control | 17 | 17 | 32 | 55.1k | — | — |
| A1 digits grid format | **8** | 8 | 46 | 60.4k | 19 | 2/63 = 0.03 |
| A6 self-check follow-up | 17 | 17 | 35 | 54.1k | 23 | 6/63 = 0.10 |
- **Digits format: closed** (−9 of 60, beyond noise; more cap-outs). The only change was how the grids are written, so
  this fits Jack's 10-25 hypothesis that the model was tuned on the ARC Prize harness format itself.
- **Self-check: no effect of its own.** Its follow-up turn filled slot 2 with no extra solve (17 → 17). The +6 union is
  the second independent first pass on another server (yield 0.10 = the known rerun rate), not the self-check.
- **Lost to a launcher bug** (fnx_acc always passed --resume, which direct_arm refuses with views / colour perms / two
  answers; fixed in 6b2feff7): A2 rot90, A3 colour-perm, A4 two-answers. Rerun as round 1c (queued, same seed, with a
  second control).

## Second pass: continue capped reasoning vs fresh rerun (sph-resume / sph-noresume; 10-25 14:38–17:50 CT, $2.6 each)
Full 172 eval outputs, 3-h timed window, first pass then tail pass (`--tail-priority finish`, 2 tries), same seed and
stack as above.
| arm | solved /172 | attempt_1 | attempt_2 only | answered | first pass capped | tail tries | tokens (first / follow-up / tail) |
|---|---:|---:|---:|---:|---:|---:|---|
| fresh rerun (noresume) | 58 | 53 | 5 | 82 | 96/172 | 82 | 9.19M / 0.83M / 2.09M |
| **continue capped (resume)** | **70** | 67 | 3 | 130 | 89/167 | 118 | 8.57M / 1.23M / 1.64M |
- **Continuing capped outputs beats a fresh rerun by +12 of 172** at the same budget (answered 130 vs 82: a capped first
  pass already holds most of the work). This confirms the entry's continue-capped second pass (Son's setting); fresh
  reruns are the wrong use of spare time. 70/172 (40.7 %) is the best timed FN number on this panel so far (63 earlier).
- 3 resume tries hit "no room for the prompt" (prompt + carried reasoning > 98,304 context); small, fixable by
  trimming the carried reasoning.
- More than half of first passes cap at 64k here (40 lanes on one RTX); length is the main limiter, which is what the
  RL line targets.

## Prompt familiarity probe (Jack's hypothesis: Qwen tuned on the ARC Prize harness prompt; 10-25 17:15–17:58 CT, GH200)
scripts/prompt_familiarity.py: mean log-prob per token from one prefill (vLLM prompt_logprobs), stock FN NVFP4 on the
GH200. Stopped after 1 full task + 1 partial to free the GPU for the fast stack; rows in prompt_familiarity_fnx_nvfp4_20261025.jsonl.
| template (task 135a2760) | instruction text | grids |
|---|---:|---:|
| ARC Prize original | **−1.77** | **−0.73** |
| paraphrase 1 | −3.24 | −0.97 |
| paraphrase 2 | −3.50 | −0.96 |
| original sentences, shuffled order | −3.65 | −1.06 |
(task 136b0064, original: instruction −1.77, grids −0.87.) The original wording is ~1.5–1.9 nats/token more predictable
than equally plain paraphrases, and the **same words in another order lose all of it**, so the exact sequence is
memorised, not just natural. The grids are also more predictable under the original framing. Consistent with tuning on
ARC Prize harness traces; keep the exact prompt for the entry and the RL rollouts. (n = 1–2 tasks; the gap is large
relative to task-to-task spread, but a full 6-task run is still to do.)

## 10-25 19:00 CT — research dive 18:50 (continue-capped-depth), read in full; acted on
- Dive: keep the whole trace and give it more room (Delethink / summaries / PDR lose wherever live working memory
  matters; every ARC measurement we hold says dropping reasoning loses). Proposals: P1 a 131k context for the resume
  pass (+2 to +6 est.), P2 head+tail trim only as an overflow fallback, P3 close the bounded-context families (adopted:
  no Delethink / summary / stripped-thinking / notes-solver second passes), P4 order the tail by solves per M.
- 0ci desk read on sph-resume (free):
  | tail try | tries | solved | per try | per M tokens | re-capped | median room |
  |---|---:|---:|---:|---:|---:|---:|
  | 1st resume | 61 | 10 | 0.16 | 9.1 | 5 | 24.9k |
  | 2nd resume | 57 | 2 | 0.04 | 3.7 | 33 | 16.4k |
  The first resume rarely runs out of room (5/61 re-capped), so P1's gain must come from the second resume, which
  re-caps 33/57 at ~16k room and yields 0.04/try. Expect the low end of the dive's range (+1–3). Test queued anyway
  (cheap): sph-resume131 = sph-resume with a 131,072 context (server and client), same seed.
- P4 consequence: a second resume (0.04/try) ranks below any attempt-#2 arm with ≥ 0.05/try; the program-second and
  round-1c arms are compared against that bar.

## Program-second in the tail (sph-progsec; 10-25 15:05–19:20 CT): not exercised
sph-resume + `--program-second`, same seed: 68/172 vs 70 (noise). The program-second path only runs on fresh tail
reruns, and with continue-capped resumes taking the tail it fired 4 times (0 programs found, 114k tokens). Inconclusive,
not negative. The fork's program pilot found FN at xhigh spends a 12k budget deliberating instead of writing code
(fixed there by a no-think code turn); the GH200 run's G1/G2 arms test first-pass `--program` on panel_v60.

## 10-25 20:55 CT — research dive 20:50 (isolated-repair-vs-same-context), read in full; acted on
- Split by trace state: an *unfinished* (capped) trace is working memory, so keep it (resume +12). A *committed wrong*
  answer anchors anything in the same context (self-check 17 → 17; Hourglass's same-context structured repair falls
  below self-refine, 41.5 vs 60.6 GPT-5.5). Repair must be isolated (fresh call: prompt + answer + stated rule + code +
  diffs), ≤ 2 rounds, then a fresh restart (DDI).
- Adopted now: **P3** (any repair loop: ≤ 2 rounds in one context, then fresh), **P4** (closed: same-conversation
  check / reconsider / alternative follow-ups on answered outputs). **P1** sent to the fork's 3090 arc3style_repair
  pilot (add isolated arm I; pre-registered I ≥ S > P on the 23 wrong answers, decision at ≥ 3 of 23).
- **P2** (`--repair-answered`: isolated transcribe-and-repair on answered outputs NVARC doesn't confirm, replacing
  second resumes, which yield 0.04/try) waits on P1's verdict before the ½-day build.

## GH200 harness variants on the fast stack (q72, 10-25 17:58–21:06 CT)
Pennyroyal SGLang serve-only (ARC-3's stack: 37.5 % non-uniform prune + int3, NEXTN-3, FR-Spec off, exact acceptance),
18 lanes, ~1,310 gen tok/s; panel_v60, seed 20261031, 64k cap, xhigh, chain tests; four clients at once. Absolute
scores are lower than the RTX stack (control 10 vs 17 of 60), so read the deltas only.
| variant | a1 | capped | mean tokens | programs found / verified / right | union with control | conditional yield | variant-only / control-only |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 control | 10 | 44 | 58.6k | — | — | — | — |
| G3 transpose view | **14** | 42 | 57.0k | — | **18** | 8/70 = 0.11 | 8 / 4 |
| G2 program + transpose | 10 | 47 | 60.0k | 12 / 12 / 9 | 14 | 4/70 = 0.06 | 4 / 4 |
| G1 program + colour perm | 8 | 51 | 61.1k | 8 / 8 / 7 | 13 | 3/70 = 0.04 | 3 / 5 |
- **Transpose view:** +4 as a first answer (inside the ±5 noise) and the best second-attempt yield (0.11, about the rerun
  rate). Worth the full-172 confirmation on the entry stack together with round 1c's rot90 / colour-perm arms (RTX).
- **Program arms:** asking for transform(grid) costs length (more cap-outs, 47–51 vs 44) and no net solves. But a program
  that passes the training pairs is right **16 of 20** times (80 %; the 27B's was ~50 %). So a verified FN program is a
  strong *selector*: it can rank or confirm candidates for slot 1 (e.g. against NVARC), not a solver by itself.

## Round 1c (hv-r1c; 10-25 18:30–22:00 CT, RTX, same stack/seed as round 1a): the lost variants rerun
| variant | a1 | a1∣a2 | capped | mean tokens | union with control | conditional yield |
|---|---:|---:|---:|---:|---:|---:|
| A0 control (2nd replicate) | 13 | 13 | 39 | 55.8k | — | — |
| A2 rot90 view | 12 | 12 | 37 | 55.7k | 20 | 7/67 = 0.10 |
| A3 colour permutation | 15 | 15 | 38 | 54.9k | 18 | 5/67 = 0.07 |
| A4 two answers | 15 | 16 | 39 | 58.5k | 19 | 6/67 = 0.09 |
- The same control at the same seed gave 17 (round 1a) and 13 (round 1c): replicate spread ±4 on 60, as expected.
- **No view / permutation / two-answers arm beats noise as a first answer**, and as a second attempt each yields
  0.07–0.11 per try, the same as a plain independent rerun (0.09–0.10). With the GH200 transpose arm (0.11), the
  pattern is consistent: augmented views act as an independent resample, nothing more, and they lose to a first
  continue-capped resume (0.16 / try). **Round 1 closed with no adoption**; the entry's continue-capped second pass stays.
- Day summary of the >60 % goal's harness search: wording (closed earlier), grid format (digits −9), self-check, views,
  colour perms, two answers, programs as solvers: none above noise. Only kept: continue-capped (+12 vs rerun) and
  verified FN programs as a *selector* (right 16/20 when they pass the training pairs). The model-side levers (RL on
  moderate eval tasks; pruning + RL for L4 throughput) carry the rest of the goal.

## 10-25 23:10 CT — research dive 22:47 (agreement-selection-slots), read in full; P1 done, P2 built
- Dive: with ≤ 4 candidates per output, selection is worth +0–3/172; agreement is mainly an *allocation* signal (Land:
  early-agreeing outputs right 36/37). P4 adopted (closed: judge councils, judge synthesis, augmented-pair program checks).
- **P1 desk — FN–FN agreement precision** (all paired independent FN first passes on disk: 4 screen seeds × 122,
  r1a/r1c controls, sph-resume/noresume; 932 pairs where both answered):
  | | value |
  |---|---:|
  | agree rate | 0.69 |
  | precision when two answers agree | **0.938** (605/645) |
  | single-answer precision when they disagree | 0.40 |
  | P(either right ∣ disagree) | 0.80 |
  4-seed vote on the screen: top answer with 4/4 votes right 20/20, 3/4 26/28, 2/4 8/10, 1/4 1/8. Clears the dive's
  85 % bar, so "confirmed" is a real state.
- **Finding in the client:** `finish_candidate()` (the entry's tail) skipped outputs whose NVARC top *differs* from slot
  1 but still gave second attempts to outputs where NVARC *agrees*, and it orders second attempts fewest-thinking-tokens
  first, i.e. the confident, likely-right outputs first. A rerun that agrees with slot 1 leaves slot 2 blank and so
  earns a further try.
- **P2 built:** `--confirm-skip` (direct_arm; tests/test_direct_arm_confirm_skip.py): with `--tail-priority finish`, no
  further tail tries on an output once NVARC's top or one of our reruns equals slot 1. Off by default; adoption needs an
  entry-shaped timed run with NVARC present (the RTX panels have no NVARC), expected +1–3/172 by moving tries to
  unconfirmed outputs.

## 10-26 00:00 CT — 131k resume test: invalid run, re-queued
sph-resume131b set only FNX_ACC_CONTEXT=131072 (the client's limit); the server stayed at max-model-len 98,304, so 49
requests failed (41 "Bad Request" from tail resumes sized for 131k, 8 "no room") and the run scored 60/172. Not a result.
Re-queued as sph-resume131c with FNX_ACC_MAX_LEN=131072 too (the fork's server-context env).

## 10-26 01:10 CT — research dive 00:50 (fn-code-turn-bounded-thinking), read in full; acted on
- fnxrep-001 interim (FN repair, 27B-style no-think 8k code turn): code on 28/63, ~20-token stubs ("def", "<tool_call>"),
  1 train-passing, 0 conversions. Dive: FN's no-think is an untrained mode (effort-tier models collapse in no-think,
  HRBench); use Qwen's budget cut (thinking on, cut, stop sentence + </think>, answer in a separate completion) or a
  run_python tool (FN's `<tool_call>` stubs), as Hourglass compiles code with reasoning on.
- P1 (3-mode hand check on 10 outputs) and P2 (fnxrep re-run with the adopted mode; bar ≥ 0.05 conversions/try and ≥ 4
  net on 63) sent to the fork session that owns fnxrep. P3 (program-reproduces-a1 as a --confirm-skip state) waits on a
  working code turn. **P4 adopted**: closed for Oct 30: no-think FN code turns, program requests inside the first pass,
  code turns that share one cap with their reasoning.

## 10-26 01:45 CT — FN repair closed for Oct 30 (fnxrep-001/002, fork session, $2.65)
- fnxrep-001 (27B-style turns on FN keep256): arm P 1 train-passing program on 63 wrong answers, 0 conversions; arm I's
  35 isolated repair turns all deliberated to the 36,864 cap without code.
- fnxrep-002 mode check (10 isolated code requests each): budget (medium + 6,144 + stop sentence) 0/10 parsable; tool
  (run_python) 0/10, its "code" was English; prefill 2/10 ("def transform(grid) = grid", "return grid"). Read by hand,
  not a parser artifact. Gate (≥ 8/10) failed → repair closed.
- Scope: keep256 (50 % REAP) FN asked to transcribe its answer into code in a *separate turn*. The GH200 G1/G2 arms (ARC-3's
  37.5 % prune, program requested inside the first turn at full thinking) found 20 programs, 16/20 right when
  train-passing, so FN can write programs inside its main reasoning; the selector idea (P3 of the 00:50 dive) survives
  only in that form. Whether the 50 % mask dropped code experts or the turn structure is to blame is not separated.
- Side effect: keep256 INT8 model now in the GCS cache (90.4 GB).

## 10-26 01:50 CT — 3090 repair pilot verdict (27B, fork session): same-context wins; isolated closed
Pre-registered I ≥ S > P; observed **P > I = S**. On the same 20 repair turns: P 10 train-passing / 6 right / 7 cap-outs
(531k tokens) vs I 2 / 1 / 17 cap-outs (724k). On the 23 wrong first answers: conversions P 3, S 0, I 0. Without its
reasoning the 27B re-derives the task inside the repair turn and runs out of budget; Hourglass's isolation result does not
transfer (its stages pass a compact rule; the 27B's rule lives in its trace). The 20:50 dive's P1/P2 are closed for the FN
entry; what survives: same-context 27B repair (+3/−1 on 35, ~16–17k tokens/output) for a 27B entry, and first-turn FN
programs as a selector (q72 arms). Details: docs/experiments/arc3style_repair_3090_20261025.md.

## 10-26 03:10 CT — 131k resume context (sph-resume131c, valid run; server and client at 131,072)
| | 98k (sph-resume) | 131k (sph-resume131c) |
|---|---:|---:|
| solved /172 | 70 | **72** |
| answered | 130 | 126 |
| errors ("no room") | 3 | 0 |
| first resume: tries / solved / per try / per M / median room | 61 / 10 / 0.16 / 9.1 / 24.9k | 55 / 10 / 0.18 / 8.9 / 34.5k |
| other tail tries: solved / per try | 2 of 57 / 0.04 | 1 of 42 / 0.02 |
+2 of 172, inside noise, at the dive's predicted +1–3; it removes the "no room" failures and gives first resumes ~10k more
room. Free on one RTX; on 4×L4 the open question is KV pressure late in the run (0cj). Candidate for the entry only after
an L4 check of KV peak / preemptions; not adopted yet.

## 10-26 07:55 CT — research dive 06:50 (r2b-temperature-split) read; P2 loop desk done → loop rollback closed
Dive priors for round 2b: temperature 0.6 ≈ ±0 (low T loops more on pruned models), the 2×32k split −4 to −8 (truncated
parallel chains lose to continuing one chain), no multi-temperature second attempt (P4 adopted). Pre-registered read
(P1): adopt B1 only at ≥ B0 + 5, or ≥ B0 at ≤ 0.9× tokens with cap-outs not higher; close B2 at ≤ B0 − 3.
**P2 loop desk** (first-pass traces of sph-resume + round 1c; Pipis 30-gram × 20 and a looser 20-gram × 10):
| outcome | traces | 30×20 loops | 20×10 repeats |
|---|---:|---:|---:|
| capped | 242 | **3 (1.2 %)** | 35 (14 %) |
| answered | 165 | 0 | 32 (19 %) |
Strict loops are rare in capped traces, and the loose repeats are as common in answered ones (grid rows repeat). FN's
cap-outs are slow progress, not loops: the loop-rollback idea (P3) is closed, and RL's cap penalty is not paying for loops.

## 10-26 12:10 CT — round 2b (hv-r2b, RTX keep256, panel_v60 seed 20261031, 64k cap): nothing adopted
| variant | solved | wrong | no-grid | capped | tokens/output | vs B0 (+/−) |
|---|---:|---:|---:|---:|---:|---|
| B0 control | 15 | 9 | 1 | 35 | 55.6k | — |
| B1 `--temperature 0.6` | 14 | 16 | 0 | 30 | 51.5k | +4 / −5 |
| B2 `--max-tokens 32768 --attempts 2` | 9 | 0 | 0 | 51 | 62.3k | +1 / −7 |
| B3 `--joint-tests` | 12 | 9 | 0 | 39 | 46.6k | +5 / −8 |

Pre-registered rules: B1 adopt only at ≥ B0+5, or ≥ B0 at ≤ 0.9× tokens → 14 at 0.93× fails, **not adopted** (lower
temperature turns caps into committed wrong answers: 16 vs 9). B2 close at ≤ B0−3 → 9 vs 15, **closed**: two 32k tries cap
out on 51 of 60 outputs, so splitting the 64k budget loses the long traces that solve. B3 joint tests saves 16 % tokens,
but 12 vs 15 is below control, and solves per M tokens are 4.29 vs 4.49, so **not adopted**. Per-output flips (4–8 each way) sit
inside the control-vs-control disagreement seen on this panel (r1a vs r1c controls agreed on 9 of 21 solved). Scorer:
scratchpad r2b_score.py (best outcome per output over attempts; joint-test records split per output).

## 10-26 12:25 CT — loop share of cap-outs (dive 06:50 P2, desk): 0 %, loop rollback CLOSED
`scripts/loop_share.py` on 204 FN keep256 first-pass traces (hv-r2b B0 + B1, hv-r1a A0, hv-r1c A0; 112 capped, 52 solved,
36 wrong, 4 no-grid). A loop is a word n-gram with ≥ 5 alphabetic words (grid rows excluded) repeated ≥ R times. Strict
30×20 and loose 20×10 both found **0 loops in every class**. Sanity check on the 35 B0 cap-outs: no 10-gram repeats more
than twice in any trace (median max 1). The top repeats are ordinary restatements ("Maybe output count = number of
connected components of the …"). Under the pre-registered rule (< 10 % → close), the loop-rollback / temperature-bump tail (P3) is
closed. FN cap-outs are slow, non-repeating search, not degenerate loops, which is consistent with continue-capped
resume paying 0.16/try. Semantic loops (re-deriving with new wording) are not excluded by this detector.

## 10-26 13:45 CT — round 3 pre-registered (dive 12:50 P3; hv-r3, RTX keep256, panel_v60 seed 20261031)
Desk gate first (0df): over 942 pairs of independent FN keep256 first passes that both answered the same output (8 runs of
r1a/r1b/r1c/r2b, augmentations mapped back), the second run repeats a **wrong** first answer 30 % of the time (100/335).
It repeats a right one 79 % of the time (478/607). The gate was < 15 % → close, so arm A proceeds.
- Arm `--tail-notx` (direct_arm, tests/test_direct_arm_tail_notx.py): a fresh second-slot tail rerun of an answered output
  gets the slot-1 grid with "It was not accepted … do not repeat this answer unless every training pair forces it".
- Both variants run the entry-style tail on one server: FNX_ACC_TAIL=1, TAIL_RESUME=1, TAIL_PRIORITY=finish, 64k cap, 98k
  context, a 5 h window. They differ only in the flag.
- Adopt C1 only if all hold:
  - distinct-from-slot-1 share of its slot-2 reruns ≥ C0 + 20 pts;
  - per-try solve of slot-2 reruns ≥ 0.07;
  - union (slot 1 ∪ slot 2) solved ≥ C0 + 4/60.
- Also report the no-grid share of C1's reruns (anchoring risk).
- Arm B (`--resume-branches 2`) is not built yet.

Calibration for the round-3 gate (scripts/r3_score.py on sph-resume, 10-25 full-172 tail pass, 167 outputs): attempt_2
reruns 50, distinct from attempt_1 0.42, per-try correct 0.04, no-grid 0.58; union 70 (attempt_1 67). So C1 needs a
distinct share of about 0.62 and per-try correct ≥ 0.07 to pass.

## 10-26 16:50 CT — round 4 pre-registered (dive 12:50 P4; hv-r4, RTX keep256, panel_v60 seed 20261031, entry-style tail)
`--resume-branches 2` (direct_arm; tests/test_direct_arm_resume_branches.py, 2 tests; suite 39 pass): a capped output whose
first resume caps again gets its second try as another resume from the ORIGINAL cap point with a new seed, instead of a
fresh from-scratch rerun on the tail budget. Same token cost, different mechanism. D0 control vs D1 on one server, same
seed/panel/cap/tail flags as hv-r3 (TAIL=1, TAIL_RESUME=1, PRIORITY=finish, 64k cap, 98k context, 5 h window).
Adopt D1 only if all hold (scripts/r3_score.py "GATE r4"): branch-2 resumes correct ≥ 0.06 per try; ≥ D0's fresh
second tries + 0.03 per try; union ≥ D0. Calibration (sph-resume 10-25): fresh second tries of unanswered outputs are
the 0.02–0.04/try tail. D0 also gives a third keep256 control at this seed (control-vs-control noise).

## 10-26 17:20 CT — task-based budgets: desk check (quidbuckingham / Jack / HermesAstra in #arc-2)
8 FN keep256 first-pass runs on panel_v60: 31 of 60 outputs never correct in any run (22 capped in every run); they took
59 % of all first-pass tokens. In the full-172 tail-pass runs (sph-resume family, 184 resumes), resumes converted
never-correct panel outputs 3/52 (6 %), always-capped 3/43 (7 %), other panel outputs 3/17 (18 %). Cheap features do not
separate never-correct from sometimes-correct: median output cells 400 vs 441, tests/task 1.84 vs 1.45, train pairs 3.10
vs 2.86. Correct first passes end at median 35k, p75 51k, p90 62k, max 65k tokens (111 correct), so the 64k cap already
truncates correct answers. Conclusion: a feature-based difficulty predictor would need to beat the behavioural signals
(capped; confirmed) that resume ordering and --confirm-skip already use; worth one desk study (research loop) on richer
features (noise density, component counts, output size), not a bet.

## 10-26 17:20 CT — DRM × FN ensemble estimate from existing records (Jack: "the DRM model I trained might do better")
DRM answers exist only on holdout30 (50 outputs; DRM's held-out test set; 2 attempts per output). FN from the six
full-172 tail-pass runs (dl_sph2), restricted to those 50:

| set | correct /50 |
|---|---:|
| DRM best (drm569 local reproduction 09-04; w1280 g3 s1750 airv128 replay gives the same 10) | 10 |
| FN best single run (sph-resume131c) | 18 |
| FN any of 6 runs | 26 |
| DRM ∪ FN best run | 24 (DRM adds 6) |
| DRM ∪ FN any run | 29 (DRM adds 3: 4c416de3:0, b6f77b65:0, b6f77b65:2) |

DRM solves a different slice than FN and is cheap compute (it ran free beside the September entries). Needed before an
entry decision: DRM answers on all 172 outputs (run on the 3090) and a slot rule: DRM's grid in attempt_2 when it differs
from FN's attempt_1 (FN's own attempt_2 adds ~3/172 in sph-resume, so displacement is cheap), or attempt_1 when FN has
none; score the union against sph-resume131c (72/172). Caveat: 50 outputs; holdout30 is 29 % of the set.

## 10-26 17:30 CT — DRM in attempt_2: slot-policy estimate on holdout30 (no selection needed)
FN = sph-resume131c; NVARC = nvarc93k_t16_r256a32_holdout30 (the best of 11 saved 93k holdout30 runs, top-1 7/50);
DRM = drm569 local reproduction (g3, 10/50). Scratchpad script 18:05.

| policy (50 outputs) | correct |
|---|---:|
| FN alone (attempt_1, attempt_2) | 18 |
| 41.81 merge: attempt_1 FN (NVARC top if blank); attempt_2 NVARC top if it differs, else FN attempt_2 | 18 |
| DRM top in attempt_2 if it differs from FN attempt_1 (DRM top in attempt_1 if FN blank), else NVARC top | **21** |
| NVARC top in attempt_2; DRM only where NVARC agrees with FN attempt_1 (or FN blank) | 20 |
| oracle over FN attempt_1/attempt_2, NVARC top, DRM top | 24 |

Where FN attempt_1 is incorrect or blank (34/50): DRM top correct 5, NVARC top 2 (1 shared), FN attempt_2 2.
Reading: a fixed slot rule gains +3/50 on this sample with zero judging. Open: (a) 50 outputs; (b) NVARC-93k is weak on
holdout30, so the entry's NVARC (Son's, in the s56k kernel) may win more attempt_2s on the full set; need its submission;
(c) DRM full-172 answers (w1280 g30 run armed on the 3090 after the llama.cpp profile; ~17 h, or g3 ~11 h).

## 10-26 17:50 CT — round 3 result (hv-r3): `--tail-notx` NOT ADOPTED, and it hurts
| arm | first pass correct / incorrect / no grid / capped | attempt_2 reruns | distinct from attempt_1 | correct per try | no grid | union |
|---|---|---:|---:|---:|---:|---:|
| C0 control | 13 / 11 / 0 / 36 | 98 | 0.29 | 0.122 | 0.58 | 21 |
| C1 `--tail-notx` | 15 / 10 / 0 / 35 | 90 (55 flagged) | 0.19 | 0.044 | 0.79 | 19 |
Unanswered-output tries: C0 resumes 3/36 (0.083), fresh reruns 1/12; C1 resumes 1/35, fresh 0/9.
Gate: distinct −10 pts (fail), per-try 0.044 (fail), union 19 vs 21 (fail). Showing the rerun the attempt_1 grid with
"it was not accepted" anchors it: fewer distinct answers and far more no-grid stops. The not-X idea is closed. Side
finding: C0's attempt_2 reruns were correct 12/98 (0.122) here, above the 0.04 sph calibration (different box, 40 lanes,
panel_v60), so rerun value varies by run; the resume/rerun yields for unanswered outputs stayed ~0.08.

## 10-26 18:10 CT — round 5 pre-registered (hv-r5): short "overlooked mechanisms" checklist (quidbuckingham / Bubba)
E0 control vs E1 `--extra-instruction` with Bubba's generic checklist (counting enclosed regions, objects through
occlusion, empty space as an object, colours as instructions, repeated transformation, grid as a simulation; "these are
possibilities, not requirements; reject any rule that fails a training example"), inserted before "Your response:" in the
first-pass prompt and reruns. Same RTX keep256 setup as rounds 3–4 (panel_v60, seed 20261031, 64k cap, entry-style tail,
5 h). The checklist is generic (not drawn from eval puzzles). Adopt E1 only if correct (union) ≥ E0 + 4/60 and the
no-grid share of first passes and reruns is not higher; report blanks (attempt_1 / attempt_2 empty) for both.

## 10-26 21:25 CT — DRM full-172 run (3090) resumed after the dots3 work
Held 17:xx–21:09 per Jack ("DRM should wait until we are done with dots"); resumed 21:09 with the card to itself:
0.25 optimizer steps/s (450 → 600 in 10 min). Plan: 4 cohorts × 30 tasks × 3,500 TTT steps + AIRV-32 views → ≈ 3.2 h left on
cohort 0 + 3 × ~4 h ≈ 15–16 h; expected complete mid-afternoon 10-27 if nothing else needs the 3090. Purpose unchanged: the
full-172 DRM answers for the three-way cross-tab (21:10 dive P1) and the `drm_agree` replay; no entry change depends on it
(P4 of that dive adopted: no source-ordered DRM slot before Nov 2).

## 10-26 21:34 CT — round 4 result (hv-r4, RTX PRO 6000, 4.6 h, $5.44): `--resume-branches 2` NOT ADOPTED
Paired arms on panel_v60 (int8dense_fp8kv, one server, same seeds), r3_score GATE r4:

| arm | first pass (correct / incorrect / no grid / capped) | first-resume yield | second-branch resumes | attempt_2 reruns per-try | union |
|---|---|---|---|---|---|
| D0 control | 15 / 8 / 1 / 36 | 0.111 (n 36) | — | 0.154 (n 104) | **24** |
| D1 resume-branches 2 | 16 / 11 / 0 / 33 | 0.182 (n 33) | **0.000 (n 6)** | 0.159 (n 113) | **24** |

The second branch (a fresh resume of the same capped first pass after the first resume also capped) fired only 6 times in the
run's tail window and converted none; the control's fresh second tries on unanswered outputs ran 0.125 (n 8). Gate: branch-2
≥ 0.06 — fail; ≥ control fresh + 0.03 — fail; union ≥ — pass (24 = 24). Decision: closed; the flag stays in direct_arm (default 1)
but is not used by any entry. First-resume yield 0.11–0.18 again; the 36→33 capped difference is seed noise.

## 10-26 22:50 CT — round 5 result (hv-r5, RTX PRO 6000, 4.6 h, $5.56): `--extra-instruction` checklist NOT ADOPTED (it hurts)
Paired arms on panel_v60 (int8dense_fp8kv, one server, same seeds). E1 appends to the prompt: "Before committing, check whether
the task involves counting enclosed regions, following objects through occlusion, using empty space as an object, interpreting
colors as instructions, repeating a transformation, or treating the grid as a small simulation. These are possibilities, not
requirements. Reject any rule that fails a training example. Then produce your best test grid."

| arm | first pass (correct / incorrect / no grid / capped) | first-resume yield | attempt_2 reruns per-try | no-grid share | union |
|---|---|---|---|---|---|
| E0 control | 17 / 3 / 0 / 40 | 0.150 (n 40) | 0.167 (n 102) | 0.49 | **24** |
| E1 checklist | 14 / 11 / 0 / 35 | 0.086 (n 35) | 0.121 (n 107) | 0.53 | **20** |

Gate was union ≥ E0 + 4 and no-grid not higher: fails on both, and the direction is bad on every column — the checklist
makes the model commit earlier and wrongly (incorrect 3 → 11 while capped falls 40 → 35), and the resumes/reruns of an
E1 context convert less. Same lesson as round 3's notx and the 21:10 playbook thread: a prompt-side nudge to "consider X"
trades blanks for wrong answers; it does not add solves. Closed. With rounds 2b, 3, 4 and 5 all null or negative, the
pre-registered batch is finished: the only harness changes that have paid this week are `--confirm-skip` (agreement) and
resume-first ordering; the next batch should come from the hidden-set tail facts (0ce) rather than prompt variants.

## 10-27 03:05 CT — client fix from the 0dy dive: resumes from exact token ids, cache hit recorded (`f5008965`)
The 03:10 dive (0dy) found three independent reasons the entry's continue-capped resumes re-prefill ≈ 71k tokens instead
of hitting vLLM's prefix cache: (1) GDN checkpoints are kept only at prompt block boundaries unless a retention interval is
set (server side, Son's bundle); (2) the capped request's blocks are evicted long before the tail; (3) `resume_capped`
re-tokenised the decoded reasoning text, and BPE round trips differ at merge seams — one mismatched block drops every block
after it. The miss costs ≈ 31–48 % of a resume's lane time (prefill 3,349 tok/s on 4×L4 → 21 s per 71k), worth +3–9 solves
on 344 hidden outputs if the tail exists at all (0ce). Fix for (3), on by default: first-pass chat requests send
`return_token_ids: true` (plain, adaptive and hedge paths collect the ids), `keep_capped` stores them when they account for
the generation (±64 of completion_tokens), and `resume_capped` continues from `prompt_ids + generated_ids` (record
`resume_exact_ids`), logging `cached_tokens` from `usage.prompt_tokens_details` and `resume_prompt_tokens` per resume —
the 0dy measurement comes free with the next RTX timed run and any Kaggle canary. `--no-resume-exact-ids` restores the text
path. Tests: tests/test_direct_arm_resume_exact_ids.py (2) + the existing suites. (1) and (2) are server/scheduler matters:
(1) needs `--prefix-cache-retention-interval` (vLLM PR #45845) in Son's launch; (2) needs either in-place continuation
(`--long-lanes` never fires under starvation; the dive's P2 "hard long lanes" is the client form) or a last-checkpoint host
tier (2027). Entry notebooks inline direct_arm, so this reaches an entry only when the notebook is regenerated.

## 10-27 05:05 CT — the night's three dives as one story (0ce 00:55, 0dy 02:56, 0dx 04:55); entry-side, not prompt-side
1. **The tail is starved.** First pass ≈ 344 hidden outputs × ≈ 55k tokens ≈ 18.9M tokens ≈ 5–6 h of FN's ≈ 6.1 h window;
   the tail holds 1–4M tokens against 4–5M of first resumes (our best tokens, 0.16/try). +10 % lossless tok/s ≈ +12 solves/344.
2. **Resumes miss the prefix cache three ways** (GDN checkpoints only at prompt blocks without a retention interval; blocks
   evicted hours before the tail; re-tokenised text ≠ generated ids). The client half is fixed (`f5008965`, exact ids +
   cached_tokens logged); the miss is worth +3–9/344, not the whole tail.
3. **Kaggle saturates where the box did not.** Same g2-standard-48 machine, but a 344-output 6-h queue keeps 64 lanes at full
   depth: KV full from ~minute 40, box precedent w64m 1,104 → 732 tok/s with 23 recompute preemptions (27B Kaggle bench: c32
   575 preemptions, −29 %). At ≈ 750 tok/s the first pass needs ≈ 7 h > 6.1 h: ≈ 13 % of outputs never start and no resumes
   run — the whole ≈ 15-point gap between box arithmetic (5 h of FN ≈ +15) and the LB (NVARC ≈ +5).
Recommendations sent to Son/Jack 05:00: saturation guard (admission `fewest,headroom`, kv-high 0.85, floor ≈ 40 lanes; or
56 lanes / MTP off), s56h bundle (preemption-coupled hadacore failure), `ARC2_FNX_PREEMPT_LOG`; spend asks: 100-min visible
canary (4–7 quota-h) first, the $50 replica only if the canary shows saturation. No NVARC shortening before measurement.

## 10-27 12:35 CT — DRM full-172 (3090, w1280 g30 s3500 logical64 AIRV32) and the slot replay against FN
DRM alone: **19/172** correct (attempt_1 = top; 11.0 %). Slot replay against FN's best full-172 run (sph-resume, 70/172;
scripts/ensemble_slots.py; no NVARC eval answers available, so "merge" = FN with DRM filling FN's blank attempt_1):
fn 70 · merge 73 · drm_s2 72 · drm_agree 72 · oracle 75. On the 105 outputs where FN's attempt_1 is wrong or blank, DRM's
top answer is right on 5 (FN attempt_2 on 3). So DRM adds +2–3/172 on top of FN alone (≈ +1–2 points), before NVARC, which
already fills FN's blanks in the entry and would overlap part of it. Consistent with the 21:10 dive's P4 (no source-ordered
DRM slot for Nov 2) and its runtime cost (DRM needs ~15 h on a 3090 for 172; 3–4 L4x4-hours in an entry). Run dir
/media/jcole75/8T/arc2026-runs/drm_w1280_g30_s3500_logical64_airv32_fulleval172_20261026; the 3090 is free again.
