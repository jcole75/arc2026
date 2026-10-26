# ARC-3-style conversation repair on the 3090 (2026-10-25, pilot in progress)

**Question (user, after the history-handling comparison with the ARC-3 harness):** if the 27B's ARC-2 answer is followed
by a program turn and executed training feedback, does keeping the earlier reasoning in the prompt (ARC-3 harness
style) beat stripping it (fresh-turn style)? Added at 20:55 CT at the research loop's request: does an isolated repair
(Hourglass "Code-Only refiner") beat same-context repair?

## Setup
- First turns are reused, not regenerated: GH200 run `direct_xhigh_a1_chain_eval120_kaggle_n24fp8_seed2_gh200_20261013`
  (27B FP8, Kaggle serving config, cap 102,400, saved traces). Public ARC-AGI-2 evaluation set.
- Panel, fixed before any 3090 generation: the 23 outputs that run answered wrong with prompt + completion <= 64k tokens
  (fits the 3090), then 12 of its 36 right answers in that range (random.Random(20261025)). Biased toward smaller tasks.
- 3090: vLLM 0.30, Qwen3.8-27B W4A16-AutoRound + int8 lm_head, fp8 KV, MTP-2 (`serve_best.sh lossless`), 159k-token KV pool.
- Turn 2: "write `transform(grid)`; the harness will execute it" with thinking off (8,192 cap). The host runs it in a
  bwrap sandbox on the training inputs and the test input.
- Turn 3, only if a training pair fails: a "Harness check" user message listing each example's result and up to 12
  wrong cells, plus whether the test output matches the first answer; corrected grid + corrected program, xhigh, 36,864
  cap; executed again. One repair round.
- Arms (same seeds, caps, sampling T 1.0 / top-p 0.95 / top-k 20):
  - **P** preserved: all earlier reasoning rendered (`preserve_thinking=true`).
  - **S** stripped: earlier reasoning not rendered from turn 2 on (`preserve_thinking=false`); S writes its own program.
  - **I** isolated repair: P's exact repair request (prompt, turn-1 post-`</think>` answer and stated rule, P's turn-2
    program, identical diffs) with all reasoning removed, same seed and cap. Runs after P finishes; paired with P's
    repair turn output by output.
- Client `scripts/arc3style_repair.py` (`run`, `isolated`, `score`). Solutions are read only by `score`.
  Run dir `/home/jcole75/arc2026-runs-active/arc3style_repair_3090_20261025` (README with every restart and why).

## Setup failures before the valid run (all archived in the run dir)
| version | problem | fix |
|---|---|---|
| v1 | code turn at xhigh, 12k: both arms spent the budget deliberating, no code | medium effort, 16k |
| v2 | still no code: S re-derived the rule, P hand-checked every training pair | tell the model the harness executes the code; low effort |
| v3 | the 27B ignores the "keep thinking brief" line (62k chars, no code) | thinking off for the code turn, 8k |
| v4 | clients ran as systemd user services, where bwrap cannot create namespaces; every program "failed" with a sandbox error and that error was fed back | launch from a shell; startup sandbox self-test; never feed sandbox errors back |
| v5 | repair turn at 20k capped mid-answer | repair cap 36,864 |

## Pre-registration for arm I (20:55 CT)
Written after interim P/S numbers on the first 16 wrong answers were known (P: 13 train-passing programs, 2 converted;
S: 0 of 8), before any arm-I generation.
- Prediction (research dive 2026-10-25-2050): on the wrong first answers, I >= S > P in repair solves; on the right
  ones, P keeps the most.
- Decision: adopt the isolated form for answered outputs if I or S beats P by >= 3 of 23; if P wins, close the isolated
  form for this model. Pool a second seed before acting on a margin of 1-2.
- Primary paired metric for I: repair turns that end in a train-passing program that is right on the test, P vs I on
  the same outputs.

## Interim (20:30 CT, 16 wrong first answers for P, 8 for S; not final)
- P wrote code on turn 2 for 16 of 16; 13 programs passed all training pairs; 6 of those reproduce the wrong first
  answer exactly (the rule fits training and still misses the test); 2 wrong answers converted, both via the repair
  path. ~13k generated tokens per output.
- S wrote code on turn 2 for 4 of 8; 0 train-passing programs; 0 conversions; ~24k generated tokens per output.

### Arm P final (3090, 22:45 CT; 35 outputs)
| first answer | outputs | code on turn 2 | train-passing program | ... equals first answer | ... right on test | repair turns -> train-passing | any candidate right | generated / output |
|---|---|---|---|---|---|---|---|---|
| wrong | 23 | 23 | 16 | 7 | 3 | 13 -> 6 | 4 | 16.2k |
| right | 12 | 12 | 9 | 8 | 8 | 7 -> 4 | 9 | 17.7k |
- Swapping in a train-passing program that differs from the first answer: +3 conversions, -1 break (net +2 of 35).
- Confirmation signal: a train-passing program that reproduces the first answer marks it right 8 of 15 times (53 %);
  first answers without that confirmation are right 4 of 20 (20 %); panel base rate 12 of 35 (34 %).

### Arm S final (3090, 00:20 CT 10-26; 35 outputs)
| first answer | outputs | code on turn 2 | train-passing program | ... equals first answer | ... right on test | repair turns -> train-passing | any candidate right | generated / output |
|---|---|---|---|---|---|---|---|---|
| wrong | 23 | 15 | 0 | 0 | 0 | 15 -> 0 | 0 | 29.1k |
| right | 12 | 7 | 3 | 3 | 3 | 7 -> 3 | 3 | 24.2k |
- **P vs S, wrong first answers: 3 conversions vs 0, at 16.2k vs 29.1k generated tokens per output.** Without its
  reasoning the model re-derives the task, often never writes code on the no-think turn, and its repair turns produce
  no train-passing program on a wrong answer. Same direction as the ARC-3 harness ablations (dropping reasoning 0.58x).

## Flash-Next follow-up on an RTX box (queued 21:05 CT; user: "fine to try it if it looks promising")
- Box job `fnxrep-001` (1x RTX PRO 6000, 3.5 h cap, ~$4 max): the sph-resume serving stack (FN keep256_reapsum_tau,
  INT8 dense, FP8 KV, TP1) with `--max-model-len 131072`, `FNX_ACC_REPAIR=1` in fnx_acc.py: arm P, then arm I, then
  the host-side scorer (`acc/int8dense_fp8kv/repair/SCORE.txt`). Seeds the GCS cache with the keep-256 model.
- Panel (`scripts/arc3style_repair_panel_fnx.py`, data in /home/jcole75/arc2026-runs-active/fnx_repair_data_20261025):
  all 63 answered-but-wrong attempt_1 of sph-resume (70/172 run) plus 20 of its 67 answered-right (seeded).
  44 of the 83 histories come from continue-capped resumes whose own text was not saved: their history is the capped
  64k first-pass reasoning plus the final grid as the reply (no stated rule), so arm I sees only the grid there.
- Same turns as the 3090 pilot (no-think code turn 8k; one xhigh repair turn 36,864, clamped to the context via
  /tokenize); code runs in scripts/program_sandbox.py (seccomp allowlist) on the box, bwrap on the workstation.
- Reading: conversions on the 63 wrong answers (P vs I paired on P's repair turns), breaks and confirmations on the
  20 right ones, generated tokens per conversion against the tail's per-try yields (first resume 0.16, second 0.04).

### Flash-Next interim (fnxrep-001, 00:15 CT 10-26; arm P 81 of 83): the no-think code turn does not transfer
- Arm P on FN: code on turn 2 for 28 of 63 wrong first answers (27B on the 3090: 23 of 23); 1 train-passing program in
  63; 0 conversions. Repair turns at xhigh: 28 -> 1 train-passing.
- Cause: with `enable_thinking=false` FN emits degenerate code turns: 2-token replies ("def", "<tool_call>"),
  signature-only skeletons with no bodies (20 `SyntaxError: expected ':'` on line 1), median ~20 generated tokens. The
  27B wrote complete programs in a few hundred tokens under the same setting. So this run measures FN's no-think mode,
  not repair.
- Next FN attempt (after the box cap resets): keep thinking on for the code turn but bound it, e.g. vLLM
  `thinking_token_budget` ~4-6k with the reasoning parser, and check one task by hand before a panel.

### fnxrep-001 final (01:01 CT 10-26, $2.33)
- Arm P: as in the interim (63 wrong: code 28, 1 train-passing program, 0 conversions; 20 right: 0 train-passing).
- Arm I on P's 35 repair turns: every turn ran to the 36,864 cap with no program (1.29M tokens). Same-context P: 1
  train-passing (wrong). On FN at xhigh with no budget, the repair turn deliberates until the cap, isolated or not.

### fnxrep-002 (submitted 01:05 CT; research dive 00:50; one box, 3 h cap)
- Mode check first (`arc3style_repair.py modecheck`): 10 first-pass wrong answers, one isolated code request per mode,
  in order budget (medium + thinking_token_budget 6,144, Qwen's stop sentence + </think> forced via
  --reasoning-config), tool (xhigh + run_python tool via --tool-call-parser qwen3_coder, budget 12,288), prefill
  (no-think, "```python\ndef transform(grid):\n" prefill, min_tokens 64, <tool_call> banned). Adopt the first with
  >= 8/10 parsable programs at a median <= 10k generated tokens; if none, close FN repair.
- Then arm P and arm I re-run with the chosen mode on all 83 outputs; repair turns xhigh with a 24,576 budget
  (+6,144). Bar (research loop): >= 0.05 conversions per try and >= +4 net on the 63 wrong answers.
- Local format checks on the 3090 27B: budget 2/2 parsable (6.9k, 9.2k tokens); prefill opens correctly
  (logit_bias refused by speculative decoding there, so the client retries without it; the FN box has no spec decode).

### fnxrep-002 result (01:24 CT 10-26, $0.32): no code-turn mode works on keep-256 FN -> FN repair closed for Oct 30
| mode (10 isolated code requests each) | parsable programs | median generated tokens | train-passing |
|---|---|---|---|
| budget (medium, 6,144 thinking budget + stop sentence) | 0 | 6,183 | 0 |
| tool (xhigh, run_python, 12,288 budget; 8 tool calls) | 0 | 12,043 | 0 |
| prefill (no-think, function prefix, <tool_call> banned) | 2 | 1,292 | 0 |
- Not a parsing artifact (rows read by hand): budget replies give prose plus broken stubs ("def transform:",
  "```python\ndef = ```"); tool calls carry English instead of code ("returns the expected grid via lookup table");
  prefill loops "def transform(grid) = grid" or writes a placeholder `return grid`. The job stopped at the gate
  (`repair_closed`); P/I were not re-run. Per the research loop's rule (< 50 % parsable in every mode), FN repair is
  closed for the Oct 30 entry.
- Scope: this is the keep-256 (50 %) REAP-pruned FN asked for a program in a *separate turn after its answer*. The GH200
  program arms (q72, ARC-3's 37.5 % prune, program requested *inside the first turn* with full thinking) found 20
  programs, 16 right when train-passing: FN can write programs as part of its main reasoning, which keeps the
  selector use alive; it cannot transcribe one in a short follow-up turn.
- Side effect: the keep-256 INT8 model is now in the GCS cache (90.4 GB, pushed in 91 s).

## Results (final, 3090 27B, 10-26 01:50 CT)
### Arm I vs arm P on the same 20 repair turns (identical program, diffs, seed and cap; only the turn-1 reasoning differs)
| | train-passing after repair | right on test | any repair candidate right | ran to the 36,864 cap with no program | generated |
|---|---|---|---|---|---|
| P same context, reasoning kept | 10 | 6 | 8 | 7 | 531k |
| I isolated, no reasoning | 2 | 1 | 2 | 17 | 724k |
On the 13 wrong first answers among them: P converted 2 (a395ee82, bf45cf4b), I converted 0.

**Verdict against the pre-registration.** Predicted I >= S > P on the wrong first answers; observed P > I = S
(conversions 3 / 0 / 0 of 23). The decision rule (adopt the isolated form if I or S beats P by >= 3 of 23) is not met;
P wins, so the isolated repair form is closed for the 27B at this budget. Without its reasoning the model re-derives
the task inside the repair turn and runs out of budget (17 of 20 cap-outs), the same failure as arm S. The Hourglass
result (isolated stages beat one context) does not transfer here: its stages pass a compact rule and re-generate
everything, while the 27B's rule lives in its reasoning trace.

### Summary
- **Keep the reasoning.** Same-context repair (P): +3 conversions, -1 break on 35 (net +2), ~16-17k generated tokens
  per output; stripped (S) and isolated (I) repair: 0 conversions at roughly 2x the tokens.
- **Train-passing programs are a selector.** On P, a train-passing program that reproduces the first answer marks it
  right 8 of 15 times vs 4 of 20 without (base 12 of 35).
- **Flash-Next cannot do the follow-up code turn** (keep-256 pruned FN, separate turn after the answer): no-think,
  bounded thinking, tool and prefill modes all give < 50 % parsable programs; FN repair closed for the Oct 30 entry.
  FN programs requested inside the first turn with full thinking (GH200 q72) remain a live selector.
- **What would carry this to the entry:** only the 27B, same-context form: a no-think transcription turn after an
  answered output, executed on training, one same-context repair turn on failure, the program's output to slot 2 only
  when it differs and passes training. At ~16k tokens per output and ~1 in 8 wrong answers converted, it ranks about
  with the first continue-capped resume (main thread's comparison), but it is a 27B-path feature and the entry is
  Flash-Next.
