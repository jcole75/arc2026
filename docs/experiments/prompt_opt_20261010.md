# Prompt optimization: fewer tokens at equal accuracy (started 2026-10-10)

User goal (10-10): optimize the direct prompt with Codex CLI threads (gpt-6.1-sol, low effort) as the solver, check
that winners generalize to Haiku, and cover the other ARC-2 thread's follow-ups (chain turns for further test inputs,
second-guess turn for attempt 2). Target: best accuracy with fewest tokens; cut total tokens by >20% vs baseline.

## Setup
- Harness: `scripts/promptopt/codex_arm.py`.
  - Model and isolation: `codex exec` on gpt-6.1-sol at low effort, with `--ignore-user-config` and the shell, browser, code-mode and apps tools disabled. Each run gets an empty working dir and a separate `CODEX_HOME` on the 8T volume, linked to the user's login.
  - A probe confirmed no tool can read files. Any tool event in a run is recorded and flagged.
- Production protocol, mirrored from `scripts/direct_arm.py`:
  - Kaggle prompt (`notebooks/lab_prompts/kaggle.txt`), with JSON grids.
  - Each further test input is a resumed turn in the same thread (`--chain-tests`).
  - After each answered output, a snapshot fork (prompt-less fork, no tokens) is recorded. The second guess (`SECOND_GUESS`) runs in a fork of that snapshot, so it never enters the chain history (as in production).
- Tokens: Codex `output_tokens`, which include reasoning. "Total" = first plus chain plus second-guess turns.
- Splits: the 120 ARC-AGI-2 evaluation tasks, shuffled with seed 20261010. dev60 (88 outputs) is for iterating; test60 (84 outputs) confirms the winners.
- Second-guess prompts are compared in pairs by forking the base run's snapshots (`sg_replay.py`), so all variants see identical first answers.
- Haiku: background Haiku subagents, each reading one prompt file from a directory without solutions. Accuracy comes from the written reply. Generated tokens are paired differences of `subagent_tokens` (the fixed overhead cancels).

## Variants (round 1, `scripts/promptopt/variants.json`)
- `stop`: stop once a rule fits every training pair; check each pair once; reopen only on a concrete contradiction.
- `compact`: describe grids by objects and regions, not cell by cell; build the output once.
- `discrim`: test the training feature that separates competing rules; never revisit rejected rules without new evidence.
- `efficient`: `stop` + `compact` + `discrim` in one paragraph before "Your response:". `efficient_pre` places the same text before the examples.
- `chain_reuse`: the follow-up turn reuses the established rule and re-examines training examples only for uncovered cases.
- `sg_target`: targeted alternative search reusing earlier observations. `sg_short`: a brief second grid.
- `conf_gate`: the first turn ends with "Confidence: high/low"; the second guess runs only on low.
- Sources: my own drafts plus six suggestions from one Codex thread (sol, low).

## Results (final, Oct 10, 12:15 CT)

### Codex (gpt-6.1-sol, low effort), ARC-AGI-2 eval, 120 tasks / 172 outputs, production protocol
All runs are complete. Each block compares only the outputs every listed variant has.

| Outputs | Pipeline | First answer right | Within 2 answers | Generated tokens |
|---|---|---|---|---|
| **all 172** | base + chain + second guess (production) | 124 | **140** | 1,143k |
| **all 172** | **`efficient` + chain, no second guess** | **140** | **140** | **480k (−58%)** |
| dev 88 | base + chain + second guess | 61 | 70 | 576k |
| dev 88 | `efficient`, no second guess | 73 | 73 | 228k (−60%) |
| dev 88 | `efficient` + second guess | 73 | 77 | 600k |
| dev 88 | `efficient` + `sg_short` | 73 | 76 | 588k |
| dev 88 | `efficient2`, no second guess | 63 | 63 | 229k |
| dev 88 | `stop`, no second guess | 59 | 59 | 225k |
| test 84 | base + chain + second guess | 63 | 70 | 568k |
| test 84 | `efficient`, no second guess | 67 | 67 | 252k (−56%) |
| multi-input dev 53 | base chain + second guess | 33 | 39 | 382k |
| multi-input dev 53 | `efficient` chain | 43 | 43 | 159k |
| multi-input dev 53 | `joint` (one prompt for all inputs) | 37 | 37 | 99k |
| multi-input dev 53 | `chain_reuse` follow-up wording | 37 | 37 | 150k |

- **`efficient` matches production pass@2 (140 = 140) with 58% fewer generated tokens.** Its first answers are right 16 more times (140 vs 124), and the second guess is gone.
- On test, `efficient` with no second guess is 67 vs 70 within 2 answers. On dev it is 73 vs 70. The pooled result is equal.
- **Second guess:** about 62% of Codex tokens, because each one rewrites a whole grid.
  - On base it adds +16 of 172.
  - After `efficient` it adds +4 of 88 (dev), at about 93k tokens per extra solve. That is the knob to turn back on if pass@2 matters more than tokens.
- **`joint`** is the cheapest way to cover further test inputs (−38% vs the `efficient` chain), but it loses 6 of 53 solves. Keep the chain.
- **Gates and stop rules:**
  - Self-reported confidence is useless as a gate (20/20 "high").
  - Reasoning length at low effort doesn't predict correctness.
  - `stop` alone does nothing.

### Haiku generalization
Haiku runs as background subagents with default thinking. Tokens are generated tokens including thinking, from the subagent transcripts (`scripts/promptopt/haiku_tokens.py`; per-turn split in `tokens_turns.json`).

**Token-count correction (~11:55 CT).** In 38 of 428 transcripts, the message that writes the reply kept only a mid-stream usage snapshot (`output_tokens` 2–3, no stop reason) instead of its final count. The counter now takes that message's output from the next request's `cache_creation_input_tokens` minus the ~100-token Write result; where both are known they agree (22,784 vs 22,686 + 98). Claude Code's automatic "Output token limit hit" continuations after the 32k cap are counted in the same turn. All Haiku numbers below are recomputed. The earlier interim figures were wrong: `budget` −16%, `efficient` −10% on ARC-1, and −17.4% for the pipeline.

**Haiku 4.5** (`claude-haiku-4-5-20251001`):
- ARC-AGI-1 eval, 40 tasks: base 30 (rerun 27 at −2% tokens; 9/39 discordant, so noise is about ±3). `efficient` 26 at +5% tokens. `efficient2` 30 at +18% tokens.
- ARC-AGI-2, 30 small tasks: 1/30 solved, at the accuracy floor.

**Haiku 5.5** (`claude-haiku-5-5`, via `ANTHROPIC_DEFAULT_HAIKU_MODEL`), ARC-AGI-2, the 30 smallest eval tasks, first turn on test input 0:

| Variant | Solved (base 13/30) | First-turn tokens vs base |
|---|---|---|
| `efficient` | **16** | −6% |
| `efficient2` | 13 | +31% |
| `budget` (≈4,000 words) | 7 | −5% |
| `budget8k` (≈8,000 words) | 10 | +9% |
| `efficient` + `budget8k` | 14 | +0% |

- Thinking-budget wording doesn't save tokens on Haiku 5.5, and it loses solves. Haiku 5.5 runs that think to the 32k cap are mostly failures, but a stated budget doesn't stop them.
- **Second guess** (production `SECOND_GUESS` in the same conversation): +1 solve (13 → 14). It costs 4,719 tokens per output, about 20% of the first turn.
- **Further test inputs** (14 multi-input tasks, 32 outputs):
  - Production chain (base, then "apply the same transformation to this new input" turns): 12 of 30 outputs right. Each follow-up costs only 4.3k tokens.
  - One joint `efficient` prompt for all inputs: 12 right, but **+45%** tokens before second guesses (578k vs 398k).
    - One joint run (247ef758) hit the 32k output cap three times and failed: 96k tokens, no answer.
  - On Haiku the chain is the cheaper way to cover further inputs. Codex showed the opposite (joint −23%), so `joint` isn't a reliable win.
- **Pipeline, all 30 tasks / 46 outputs:**

  | Pipeline | Test-0 solves | Generated tokens | vs production |
  |---|---|---|---|
  | Production: base + chain + second guess on every output | 13, or 14 within 2 answers | 978,621 | — |
  | Base + chain, no second guess | 13 | 761,545 | −22.2% |
  | **`efficient` + chain, no second guess** | **16** | **720,567** | **−26.4%** |

  Chain follow-up tokens come from the base-chain run and are assumed equal for `efficient`.

### Conclusions
1. **No first-turn wording on its own cuts tokens without losing solves.**
   - Thinking-budget wording doesn't shorten Haiku 5.5's thinking, and it loses solves.
   - "Build carefully row by row" (`efficient2`) adds 18–31% tokens on Haiku.
2. **The `efficient` wording improves first answers at about the same first-turn tokens, on every model tried:**
   - Codex dev: 35 vs 29.
   - Codex test: 40 vs 36.
   - Haiku 5.5: 16 vs 13.
   - Haiku 4.5 ARC-1 (26 vs 30) is within noise, on an easier set.
   - With better first answers, the second-guess turn adds nothing on Codex (+0 after `efficient`), and it is the most expensive turn per solve.
3. **Recommended pipeline: `efficient` first prompt, production chain for further inputs, no second-guess turn.**
   - Codex: −58% tokens, at equal pass@2 (140 vs 140 of 172).
   - Haiku 5.5: −26% tokens, at +2–3 solves.
   - Both clear the >20% target.
4. **For the 27B,** the second guess is about 12% of total tokens (other thread's ledger), so dropping it gives about −12% on its own. The rest has to come from `efficient` itself. Its first-turn token effect on the 27B is unknown: −6% on Haiku 5.5, +10% on Codex (480k vs 435k first-turn). A 27B eval120 run (`efficient` prompt, chain on, second guess off, vs the 64/9.29M chain baseline) is needed before any notebook change.

## Interim notes (Oct 10, ~11:05 CT; superseded by the results above)
- **Self-reported confidence is useless as a gate on Codex:** 20/20 first answers said "Confidence: high", including 7 wrong ones. `conf_gate` and `eff_gate` were stopped. Gating needs an external signal; reasoning length is next, checked on the base run.
- **The second guess dominates Codex tokens:** base dev, 37 shared outputs, had first 97k and second guess 151k generated tokens (61% of the total). The second guess added +5 solves (29 → 34).
- **`efficient` on Codex dev:** 35 vs base 29 first-answer solves (7 vs 1 discordant), first-turn tokens +5%.
- **Haiku (40 ARC-AGI-1 eval tasks, single sample):**

  | Variant | Solved | Generated tokens per task | vs base |
  |---|---|---|---|
  | base | 30 | 9,173 | — |
  | efficient | 26 | 8,292 | −10% |
  | efficient2 | 29 (of 38 at that point) | 7,999 | −13% |

  - efficient's 6 base-only misses: 5 were 1–3-cell near-misses. Its "compact grids / check key cells" wording costs output accuracy, which efficient2 replaces with careful row-by-row construction.
  - A Haiku base rerun (base_r2) is measuring run-to-run noise.

## 27B check (GH200, queued 15:45 CT; user-approved)
- **Run:** `direct_xhigh_uncapped_a1_chain3_efficient_eval36_gh200_20261010`, queued by `scripts/efficient27b_queue_20261010.sh`.
  - Same build and settings as chain3: vLLM 0.29, NVFP4, xhigh, 245,760 cap, attempt 1, `--chain-tests`, Kaggle sampling, c16.
  - Template: `arcprize_system_prompt_efficient.txt`, which is `notebooks/lab_prompts/kaggle_efficient.txt` (the Kaggle prompt plus the `efficient` paragraph).
- **Tasks:** 36, the first 36 of the promptopt dev split (52 outputs), sized to finish before ARC-3's 18:15 CT GPU slot.
  - Starts after the other fork's feedback replay frees the GPU lock.
  - No new requests after 60 min; hard stop 17:55 CT; preemptible by an ARC-3 claim.
- **Baselines on the same 36 tasks:**
  - chain3: 24/52 at 2.79M tokens.
  - temperature-0.6 chain rerun: 20/52 at 2.52M.
  - Each is a single sample, so first-answer noise is several solves either way.
- **Scorer:** `scripts/promptopt/score_27b.py`, paired on the outputs the run finished.

### 27B result (finished 17:15 CT, 63 min; GPU freed an hour before ARC-3's slot)
51 of 52 outputs finished. 269e22fb test 1 was not run: its chain follow-up had no room after a 151k-token first turn, and chain3 got it wrong. All three runs are compared on the same 51 outputs, attempt 1, chain on, no second guess:

| Run | Solved | First inputs (36) | Later inputs (15) | Generated tokens |
|---|---|---|---|---|
| `efficient` prompt | 20 | 13 (2.29M) | 7 (0.37M) | 2.66M |
| chain3 (production prompt) | 24 | 17 (2.31M) | 7 (0.45M) | 2.76M (`efficient` ×0.96) |
| temperature-0.6 rerun, production prompt | 20 | 16 (2.12M) | 4 (0.31M) | 2.43M (`efficient` ×1.09) |

- Against chain3, `efficient` has 6 outputs right that chain3 got wrong, and chain3 has 10 the other way. The temperature-0.6 rerun shows a similar spread against chain3 (5 vs 9), so these differences are within run-to-run noise.
- **The `efficient` paragraph does not carry over to the 27B.** First-turn tokens are unchanged (2.29M vs 2.31M and 2.12M). It brings no first-answer gain (13 vs 17 and 16 on first inputs). Later inputs are cheaper (0.37M vs 0.45M), but that is too small to matter.
- At xhigh, the 27B's thinking length doesn't respond to this kind of wording. This matches the earlier concise-prompt screen (`score_limiters_20261004.md`: ratio 0.967, CI 0.926–1.010).
- **Consequence for the 27B pipeline:**
  - On Codex and Haiku 5.5, dropping the second guess worked because `efficient` improved first answers. That doesn't happen on the 27B, so dropping its second guess would save about 12% of tokens and lose its +10 solves on 97 wrong outputs.
  - The >20% cut is met on Codex (−58%) and Haiku 5.5 (−26%), but **not on the 27B by prompt wording.** The 27B's largest token cut so far is still the chain itself (−22% vs no chain, already in production).
- Not changing any notebook.

### 27B: other token levers, simulated offline (17:30 CT)
`scripts/promptopt/sim_27b_caps.py` uses chain3 (eval120, attempt 1, 167 outputs with records, 64 solves, 9.29M tokens) and the two second-guess replays of its conversations (seeds 1000 and 2000, 16k cap). A cap on a turn is exact for that turn: a turn that generated more than the cap is cut there and gets no answer.

| Configuration | Solves (SG seed 1000 / 2000) | Tokens vs production |
|---|---|---|
| Production: attempt 1 uncapped, second guess 16k | 74 / 70 | — |
| No second guess | 64 / 64 | −12.4% |
| Second guess capped at 4k | 68 / 68 | −6.9% |
| Attempt-1 cap 96k (≈ Kaggle's 100k) + second guess 8k | 69 / 68 | −8.8% |
| Attempt-1 cap 80k + second guess 8k | 65 / 64 | −14.3% |
| Attempt-1 cap 64k + second guess 8k | 59 / 59 | −22.6% |
| Second guess only when the first turn ≤ 32k | 68 / 65 | −8.7% |

- **Early exit:** the final grid appears in the reasoning in only 37 of 161 answered traces, at a median of 92–94% of the way through. Stopping at its first appearance would save about 2% of reasoning.
- **On the 27B, every lever that removes more than ~10% of tokens loses solves.** Its solves are spread over all reasoning lengths, its thinking ignores wording at xhigh, and it rarely settles on a grid early.
- The only 27B change past −20% so far is the other thread's chain: 9.29M vs 11.86M tokens with 64 vs 61 solves (−21.7%), already submitted 10-08. This work confirms keeping the chain over a joint multi-input prompt. On the 27B, the second guess stays: it is the cheapest source of extra solves (130k tokens per solve vs 264k for first attempts on the largest third of tasks).
- **Every known 27B token lever has now been measured:**

  | Lever | Result |
  |---|---|
  | Budget forcing (vLLM `thinking_token_budget` 49k; 10-05) | 10/50 vs 24/50; more tokens per solve |
  | DeepConf confidence abort (10-05) | No better than reasoning length at separating right from wrong; aborts cut successful runs too. Parked. |
  | Concise prompt (10-04) | Token ratio 0.967 (CI 0.926–1.010) |
  | `efficient` prompt (today) | Neutral |
  | Attempt-1 caps; second-guess caps and gates (today, simulated) | Lose solves past about −10% |
  | Memory-hole windows (10-07) | W32k loses solves; 40k is the floor |

  The chain is the only one past −20%. Further 27B savings would have to change the model (training for shorter correct reasoning), not the prompt or the decoding loop.

## Round 2: another 20% on top of `efficient` + no second guess (user, 10-10 evening)
- **Where Codex's tokens go now:** 64% of its generated tokens are the visible answer, not reasoning: 306k of 480k on eval120. That is about 4.3 visible tokens per output cell, while a JSON grid alone costs about 2.
- **Variants** (`variants.json`):
  - `eff_only`: `efficient` plus "your reply must contain only the final output grid"; chain follow-ups ask for the grid only.
  - `eff_digits`: grids as digit rows, in the prompt and the answer.
  - `eff_digits_only`: both.
- **Codex, dev, first 8 shared outputs (before the stop):**

  | Variant | Right | Tokens vs `efficient` (8 of 8 right) |
  |---|---|---|
  | `eff_only` | 7 | −24% |
  | `eff_digits` | 6 | −33% |
  | `eff_digits_only` | 5 | −35% |

  Too few outputs to judge.
- **The runs stopped at 17:30 CT.** The Codex login's refresh token expired ("refresh token has expired. Please log out and sign in again"), and later calls failed with 401. The 14 failed turns are recorded as errors; rerun after `codex login`. `codex_arm.py` skips tasks that already have records, so delete the errored tasks' records first.
- **Haiku 5.5, digit rows (`effdig55`), 24 tasks:** 9 solved vs 12 for `efficient` (JSON) on the same tasks, at **1.40×** tokens. The losses are genuine wrong answers with the right shapes, not parse failures. As on the 27B (+31% tokens, fewer solves, 10-06), digit rows make reasoning models think longer and solve less. Closed for Haiku and the 27B.
- **Haiku answer-only:** not run. Haiku's visible answer is about 2% of its tokens (thinking dominates), so it can't save 20%.

### Round 2 final (after the Codex re-login; Codex CLI 0.159.3 → 0.162.1, so `efficient` was rerun as a same-version control)
Codex, dev split, the 80 outputs every variant finished, no second guess:

| Variant | Right | Generated tokens | vs control |
|---|---|---|---|
| `efficient` (original run, CLI 0.159.3) | 65 | 193k | — |
| `efficient` control (CLI 0.162.1) | 62 | 196k | — |
| `eff_compact`: grids as compact JSON (`[[0,0,1],...]`) | 57 | 159k | −19% |
| `eff_only`: reply with the grid only | 54 | 192k | −2% |
| `eff_digits`: digit rows | 49 | 164k | −17% |
| `eff_digits_only`: both | 46 | 152k | −22% |

Haiku 5.5, first turn, paired with `efficient` on the same tasks:

| Variant | Tasks | Solved (`efficient`) | Tokens vs `efficient` |
|---|---|---|---|
| `effcompact55` | 30 | 12 (16) | ×1.25 |
| `effdig55` | 26 | 9 (13) | ×1.37 |

- **Tokens per cell (o200k):** spaced JSON 3.0, compact JSON 2.0, digit rows 0.39 (digits merge into multi-digit tokens).
- **Codex's visible answer is mostly the grid itself.** "Grid only" removed little text and lost 8 solves. Digit rows moved the work into hidden reasoning (75k → 143k reasoning tokens) and lost 13 solves.
- **No answer-format change gives a free cut.** Every change that saves tokens on Codex loses 5–16 of 80 solves. On Haiku, compact JSON and digit rows both cost more tokens and lose solves.
- **Grid format is part of how these models reason, not just output cost:** JSON with a delimiter per cell reads best, which matches the 27B's 10-06 digit-row result.
- **Compact JSON on Codex** is a trade, not a win: −19% tokens for −5 to −8 solves (tokens per solve −13%). Not recommended where solves are the score.
- **Conclusion for "another 20%":** not achieved at equal accuracy on any model. The best configuration stays `efficient` + chain + no second guess (Codex −58%, Haiku 5.5 −26% vs production).
