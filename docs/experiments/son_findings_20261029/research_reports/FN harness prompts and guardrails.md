# Recolour FN's second sample, then vote

FN's harness is finished as a prompt. What is left to gain is in how it fills the second and third candidate for each output. Today FN gets the ARC Prize baseline template as a single user turn at `xhigh` effort. It thinks to the 98,304-token context, with a soft cut at 65,536. Multi-input tasks run as one chained conversation, each answered output gets one same-conversation "second guess", and a finish-first tail resumes capped outputs and reruns answered ones. The 29-Oct rebuild adds T 0.6 and a code-verify paragraph. Overnight results point the next gains away from wording:

- A **colour-permuted whole-puzzle rerun was the best second sample**: 48 first-pass-right outputs in union with the control, against 45 for rot90 and 43 for code-verify.
- An **agreement vote over NVARC, the FN control and FN colour-permuted scored 57.50 against 52.50** for the current merge on eval60.
- **Code-verify tied its control** (49.17 vs 52.5) while capping 18 first passes instead of 4.
- **Compact rejection gave +6.4% tok/s and 37 vs 31 outputs** on L4 at T 0.6.

The ranked plan:

1. Ship T 0.6 with compact rejection and without code-verify.
2. Run the tail's fresh reruns in a colour-permuted frame and merge by agreement. Send those reruns where a vote can change the submitted pair, which is the opposite of today's tail targeting.
3. Add deterministic answer guardrails: a backscan parser, client-side validity checks, demotion of input copies and shape violations, and a controller fix for the engine-death path that cost one box 3 h of FN clock.
4. Send second guesses without prior reasoning, and skip them where NVARC agrees.

One caveat sets the size of item 2. On the 240-task hidden set FN has only about 2 h after its first pass, so the colour-permuted view will cover a fraction of outputs. Simulate that coverage before counting on the full +5.

## One baseline prompt and four follow-up strings drive every FN token

The 46.39 entry (`arc2026-nvarc38-fnx-r64-v030-20261026`, "R64") and its 29-Oct rebuild (`…-r64cv-…-20261029`, "R64CV" = R64 + T 0.6 + `--code-verify`) send FN **one user message and no system message** ([current harness §1][cur]). The template file is ARC Prize's benchmarking prompt, unchanged, including the missing full stop after "examples" ([R64 c28][r64]; [ARC Prize system_prompt.txt](https://github.com/arcprize/arc-agi-benchmarking/blob/main/src/arc_agi_benchmarking/prompts/system_prompt.txt)):

```
You are participating in a puzzle solving competition. You are an expert at solving puzzles.

Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or transformation in the training examples that maps the input to the output, then apply that pattern to the test input to give a final output.

Respond in the format of the training output examples

--Training Examples--
{training_examples}
--End of Training Examples--

--Test Input--
{test_input}
--End of Test Input--

Your response:
```

Each grid is one line of spaced JSON (`json.dumps`). Training pairs are rendered as `--Example {i}-- \n\n INPUT: \n\n{grid}\n\nOUTPUT: \n\n{grid}\n\n` and **numbered from 0**. That leaves a double blank line before `--End of Training Examples--` ([current harness §1][cur]). Four other strings reach the model in R64. The **chained-test follow-up** is the next user turn for a task's second and later test inputs ([R64 c27 L969-976][r64]):

```
Now apply the same transformation to this new test input.

--Test Input--
{grid}
--End of Test Input--

Your response:
```

**SECOND_GUESS** follows every answered output in the same conversation ([R64 c27 L154-157][r64]):

```
Suppose your answer above is wrong. Re-examine the training examples and find a different interpretation of the transformation that is also consistent with all of them (for example one you considered and rejected). Apply that alternative to the test input and give a second output grid that differs from your first answer. Be brief. End with only the grid.
```

The **forced-answer phrase** is the server's `reasoning_end_str` (`"\n\nI must stop thinking now and give my final answer.\n</think>"`). The client appends the same phrase plus `\n\n` when a tail resume caps again ([r64_config.py L39-40][cfg]; [R64 c27 L159-161][r64]). R64CV adds three more. CODE_REQUEST goes before `Your response:` in every first-turn prompt. CODE_CHAIN goes into chained follow-ups. CODE_FIX replaces SECOND_GUESS when the program fails ([R64CV c27 L164-176][r64cv]):

```
Also write the transformation as a Python program. Before your final grid, give one ```python code block that defines transform(grid): it takes an input grid (a list of lists of ints 0-9) and returns the output grid (a list of lists of ints). Use only the standard library and numpy. It will be run on every training input and must reproduce every training output exactly. Then end your response with the output grid for the test input.

Again give the transform function (corrected if needed) before the grid.

Your transform function was run on the training inputs:
{report}

It must reproduce every training output exactly. Find what is wrong with the rule or its code, then give the corrected ```python transform function and the corrected test output grid. Be brief. End with only the grid.
```

Several more strings exist in the client but are never passed: SELF_CHECK, TWO_ANSWERS, RULE_REQUEST/RULE_HINT, the joint-tests instruction, hints and `--extra-instruction` ([current harness §1][cur]).

The request flow puts almost all of the budget into one long first pass per output ([current harness §2][cur]):

| Stage | What FN receives | Budget and gating |
|---|---|---|
| First pass | Template, `reasoning_effort: xhigh`, streamed through `adaptive_post`; 64 lanes, smallest task first, after NVARC finishes | `max_tokens` = room to the 98,304 context; `thinking_token_budget` = room − **4,096** (6,144 in R64CV). Cut at **65,536** generated tokens only while fresh work waits or all **24 long lanes** are busy. A cut output books no grid and waits for the tail |
| Chained inputs | Follow-up text in the same conversation, earlier `reasoning_content` kept | Only if the previous step ended `stop` with a grid and ≥24,576 tokens of room remain; otherwise a fresh full prompt |
| Second guess | SECOND_GUESS (CODE_FIX in R64CV) | 16,384 `max_tokens`, plain non-streamed `post`, **no thinking budget**. Skipped when NVARC's top grid exists and differs from FN's first. History is "slimmed" (reasoning dropped) only when room is tight |
| Finish tail | First: blank slot-1 outputs. Capped ones resume from their own reasoning via `/v1/completions` up to 98,304 total, then FORCE_ANSWER + 2,048 tokens (4,096 in R64CV). Then fresh identity-frame reruns of answered outputs | ≤3 tries per output, fewest tries / shortest first pass / smallest task first. Excludes outputs whose NVARC top ≠ FN slot 1. Each answered try gets its own SECOND_GUESS |
| Sampling | R64 sends no sampling fields, so the generation config applies (T 1.0, top-p 0.95, top-k 20). R64CV sends `temperature: 0.6` on every request type | Server keeps each TP rank's top-64 logits (exact while top-k ≤ 64 and no logprobs, penalties or logit bias); MTP-1 drafting |

FN's slot 1 is the first non-blank grid in the order: first pass (or its resume), first tail rerun, follow-up, later tries. Slot 2 is the next distinct grid. The notebook's `merge_bank` then builds **[FN a1, NVARC a1, FN a2, NVARC a2]** and keeps the first two distinct valid grids. C26's validator insists on `direct_slot_policy == "direct_first"` ([current harness §3][cur]). That slot order is the fix for the 34.03 entry, where a follow-up displaced NVARC's top answer ([in-house §2.2][ih]).

## A regex books the answers, and seven known defects remain

The answer is the **last regex match of a JSON list of lists** in the post-`</think>` content that is non-empty, rectangular and integer-valued ([R64 c27 L279-293][r64]). Nothing else is checked in the client. There is no 0–9 colour check, no 30×30 limit, no comparison with the test input, and no shape check against the training pairs. Out-of-range grids are dropped later and silently by the merge's `valid_grid` ([current harness §3][cur]). Running the cell's own parser locally exposed two failure modes. **Two grids separated only by whitespace return None**, because the greedy character class spans both and `json.loads` fails, so both answers are lost. And **`[[12, 0], [0, 0]]` is accepted** and booked as an answer ([current harness §3][cur]).

The guardrails that are on are mostly about the server and the clock:

- **Server and clock:** a 10-minute token-stall watchdog with one permitted restart, a hard-deadline kill, and a load-time fatal-log watch ([R64 c40-c42][r64]).
- **Budget and routing:**
  - context-limit forced answers;
  - the 24-long-lane cap, which keeps 98k contexts inside the KV pool;
  - 400-error clamping;
  - the NVARC follow-up gate.
- **Merge and restart safety:** the validated merge falls back to NVARC's primary submission, and a checkpointed `--resume` survives restarts.
- **R64CV only:** a sandbox for model-written programs.

**Off** are hedge-stop, DeepConf logging, logit bias, a fixed thinking budget, repair-on-EOS, self-check, two-answers, joint tests, rule transfer, hints, augmentation/colour permutation, digit grids, tail branching and the voting tails. **Absent altogether** are per-request loop detection, repetition penalties, per-request stall timeouts and any answer-content validation beyond "rectangular integer grid" ([current harness §5][cur]).

Seven defects are concrete enough to fix:

| # | Defect | Consequence | Source |
|---|---|---|---|
| D1 | Adjacent grids defeat the parser | Both grids lost; output booked as unparsed | [current harness §3][cur] |
| D2 | Grids with values > 9 or sides > 30 are booked as answered | The tail's top priority (blank slot 1) never reruns them; the merge drops them silently | [current harness §3][cur] |
| D3 | Follow-ups get no forced answer | A SECOND_GUESS or CODE_FIX whose `xhigh` reasoning passes 16,384 tokens ends `length` with empty content, so slot 2 stays empty. How often this happens is unmeasured | [current harness §2][cur] |
| D4 | Follow-ups re-read the whole first attempt, reasoning included | In the 6-h eval120 box, 31 second guesses prefilled **1.60M tokens (median 52k)** inside the 2-h, 517 tok/s tail trough. Qwen's card says multi-turn history should hold only the final output | [tok/s profile][tps]; [Qwen3-Next card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking) |
| D5 | The controller ends FN when the client exits, even if the engine died | On the 27-Oct aug-8 box the FN engine died; the client "burned its retries in seconds and exited", and the controller stopped without its one restart. That lost 3 h of FN clock, final 24.86. "Same controller is in the r64 Kaggle entry" | [aug sweep memo][aug6] |
| D6 | `--resume` refuses non-identity frames, and `--color-perm` applies one frame to the whole run | Colour permutation cannot ship as a second view without per-request frames | [direct_arm_cv.py L461-464, L489-490][dacv] |
| D7 | Example numbering is 0-based in the prompt but 1-based in CODE_FIX and SELF_CHECK | Latent; it matters only if either turn ships | [current harness §1][cur] |

D4's 52k median also settles a gap the code left open: FN's chat template must render earlier `reasoning_content` back into the history. A first-pass prompt alone is a few thousand tokens, so a 52k re-read only makes sense if the reasoning is included.

## Four changes ranked by evidence per hour of work, plus four to measure first

Eval60 is 60 tasks and 87 outputs. One solved single-test output is worth 1.67 task points. Separate boxes differ by about **±5 outputs**, so an A/B difference counts only above that. Three kinds of measurement avoid box noise:

- re-merges of candidates that already exist;
- unions of runs;
- per-record counts within one run.

The ranking below leans on those. All boxes run on L4 eval60 with the **125-minute window**, unless stated. RTX numbers overstate L4: in that window L4 finished only 71 of 87 first passes ([overnight results][ov]).

| Rank | Change | Effort | Expected effect | Evidence |
|---|---|---|---|---|
| 1 | Ship T 0.6 + exact-budget compact rejection; drop code-verify | < 1 h + rehearsal | 37 vs 31 outputs and +6.4% tok/s over the T 0.6 control on L4; that control is +11 outputs over R64 at T 1.0 | In-house, same panel and hardware |
| 2 | Colour-permuted tail reruns + agreement-vote merge | 1–1.5 days + 2 boxes | +5 task points on eval60 at full coverage; **+1 to +3 Kaggle points at the hidden set's partial coverage (my estimate)** | In-house paired re-merge of one draw per arm |
| 3 | Answer and controller guardrails | ½ day + 2 h | 0–2 outputs; removes a 3-h clock-loss failure | Verified defects; outside precedent, no isolated measured gain anywhere |
| 4 | Second guess without prior reasoning; skip it on NVARC agreement | 1–2 h | Less tail prefill; conversions about the same (unmeasured) | Vendor guidance + in-house cost profile |
| 5–8 | Loop guard, follow-up forcing, Qwen's forced-answer phrase, thought-switch penalties | Measure first | ≤1–2 outputs each | Outside, mostly math |

### 1. Ship T 0.6 and compact rejection, and drop code-verify

**What to build.** Take R64CV's settings and set `direct_code_verify` to False. That removes CODE_REQUEST, CODE_CHAIN, CODE_FIX and `strip_code`. Restore `direct_adaptive_answer_tokens` to 4,096 and `direct_tail_force_tokens` to 2,048; R64CV raised both alongside code-verify, to make room for a code block ahead of the grid. Keep `--temperature 0.6`. Add `ARC2_FNX_COMPACT_REJECT=1` with the top-64 gather, keep `gpu_memory_utilization` at 0.96, and leave the roll out. No wording is added; CODE_REQUEST's paragraph is removed.

**Evidence.**
- **T 0.6:** on L4 eval60 the T 0.6 control solved **31 outputs (37.5)**. R64 at T 1.0 had scored **20 of 87 (25.0)** on the same panel and hardware at 2 h. On RTX the T 0.6 control reached 52.5 ([overnight results][ov]; [r64 package memo][r64pkg]). The direction matches the vendor's thinking-mode recipe of T 0.6 / top-p 0.95 / top-k 20 ([Qwen3-Next card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking)). The effect is model-specific: the 27B lost at T 0.6, 52 vs 64 ([in-house §2.4][ih]).
- **Compact rejection:** the same-night L4 pair gave **37 vs 31 outputs (43.33 vs 37.5) at 818 vs 769 tok/s, +6.4% (steady 752 vs 706)**. Six outputs sits at the edge of noise, but the tok/s gain is clean. The plugin is distribution-exact by construction: verification runs on the top-k candidates with the stock target probabilities, accept tests and resample distribution ([compact_reject.py][cr]). On a coverage-bound L4 run, speed becomes outputs.
- **Code-verify:** on RTX it scored **49.17 vs 52.5 for its control, 44 outputs each**. Verified programs were 44 of 51 right, but the control solved the same outputs directly. The cost was **18 capped first passes vs 4 and 66k vs 56k mean tokens** ([overnight results][ov]). On L4, where first passes do not all finish, those tokens are lost outputs.

**Caveats.** The crb arm tested "the kernel session's exact-budget" version of compact rejection ([harness memo][hr]). Diff it against the code that gets packaged before trusting the +6.4%. Compact rejection only takes its fast path on batches with no logprobs, penalties, logit bias or bad words ([compact_reject.py][cr]). So every decoding-level guardrail in items 5–8 now also costs this speed-up.

**Test.** This one is already measured. Rehearse the exact packaged build, then run one confirmatory L4 eval60 box. Accept it at about 32 outputs or more and above 800 tok/s.

### 2. Run the tail's fresh reruns on a colour-permuted puzzle and merge by agreement

**Why this lever.** The overnight RTX arms ran four FN views of eval60 at T 0.6 ([overnight results][ov]):

| Arm | Score | Outputs | First pass right | First pass right in union with ctrl |
|---|---|---|---|---|
| ctrl | 52.5 | 44 | 35 | – |
| colour-permuted | **53.33** | 45 | 36 | **48** |
| rot90 | 46.67 | 39 | 28 | 45 |
| code-verify | 49.17 | 44 | 34 | 43 |

**The view.** The colour-permuted view lost nothing alone, which suggests FN leans little on colour identity. Frontier models, by contrast, do carry ARC colour priors ([TTA notes §3][tta]). Its union with the control added **13** first-pass-right outputs. For comparison, two same-prompt reruns at T 1.0 had gone from 18 + 18 to a union of 26, i.e. +8 ([overnight results][ov]). The merge simulation supplied with this brief turns that diversity into points: **NVARC + FN control + FN colour-permuted with an agreement vote scored 57.50, against 52.50 for the current merge**. This is a re-merge of fixed candidate sets, so box noise between merge rules does not apply to it. What remains uncertain is that each arm is a single draw.

**The vote.** In-house, an FN first answer was right **88% of the time when a second run agreed vs 27% when it did not** ([in-house §2.11][ih]). Outside, the ARChitects' best ARC selector rewards the candidates that stay likely across views, and they permute colours while treating the background specially. Their product over 16 views scored **71.6% against 63.5%** for max-probability on the same candidates ([PoE paper](https://arxiv.org/html/2505.07859v2)). Their likelihood-free pixel-consensus pick beat best-2 by score **66.0 vs 60.5** ([TTA notes §1][tta]).

**What to build.** Three pieces.

(a) **Per-request frames.** Today `GridFrame` holds one seeded shuffle of colours 1–9 (0 fixed) for the whole run ([direct_arm_cv.py L77-108][dacv]). Make the finish tail's fresh rerun (attempt n ≥ 2, try 1) build its prompt from `GridFrame("none", seed_base + n).task(task)` and invert the parsed grid before booking. First passes, chains and resumes stay in the identity frame.

(b) **Resume support.** Journal each tail record's frame and raw grid, and relax the `--resume` identity check for those records (D6).

(c) **A vote in `merge_bank`,** under a new slot-policy name that C26's validator accepts. My proposed rule:

- **Sources.** FN identity covers the first answer and its follow-up or identity tries. FN colour-permuted covers the reruns and their follow-ups. NVARC covers its attempts 1 and 2.
- **Votes.** A distinct valid grid's votes are the number of these three solvers that produced it in any slot.
- **Order.** Sort by votes, breaking ties by today's order [FN a1, NVARC a1, FN cperm a1, FN a2, NVARC a2, FN cperm a2].

Before shipping, check that this rule reproduces 57.50 in the simulator; if the simulator used a different rule, ship that one. No prompt wording changes: the template is identical and only the grids are relabelled.

**Retarget the tail.** A third candidate can change a pass@2 submission only when there are at least three distinct valid candidates. On outputs where FN's first answer equals NVARC's top answer, slot 1 is already the agreed grid, and agreement has meant high precision. There a colour-permuted rerun can at most reshuffle slot 2. The rerun pays where FN and NVARC disagree: if it matches NVARC's second answer or FN's follow-up, that grid gets two votes and replaces a single-vote loser. Those are exactly the outputs today's tail excludes. So order the colour-permuted reruns this way:

1. blank FN slots (unchanged);
2. FN ≠ NVARC-top outputs, single-test outputs first, since a single-test output carries 2.06× the score of one in a multi-test task ([pass@2 notes Q4][p2]);
3. outputs NVARC left blank;
4. agreement outputs last.

The current gate exists because a follow-up on a disagreeing output would land in slot 3. That reasoning holds for SECOND_GUESS, but not for a vote.

**How big it will be on Kaggle.** At the hidden set's 240 tasks, FN's first pass takes about 5.3 h, which leaves **about 2 h** after it in an NVARC + FN entry ([private-set memo][p240]). Capped resumes take the tail first. The colour-permuted view will therefore reach only part of the outputs, while the 57.50 assumed a full pass. FN-only ×2 has the clock for a full second pass, but FN alone over two passes scored **42.50** on eval120, against **46.81** for NVARC aug 6 + FN on the 6-h clock ([overnight results][ov]; [aug sweep memo][aug6]). So keep NVARC and make the tail's reruns count.

**Test, in order.**

(i) **Offline, no box.** Re-run the merge simulator twice more:
- with FN control candidates cut to what the gated entry actually produces (no follow-up where NVARC's top differs);
- with colour-permuted candidates cut to the outputs a 2-h-equivalent tail would reach in the proposed order.

Also split the +5 into its cases: FN blanks filled, second answers promoted by agreement, slot-2 swaps. Build only if at least about +2.5 points survive.

(ii) **One L4 eval60 box.** Run the item 1 build plus colour-permuted tail reruns and the vote, against a same-night item 1 control. Read the number of colour-permuted reruns completed and the paired re-merge of both runs under both rules. Use the headline only as a sanity check.

(iii) **One timed 6-h eval120 box** with NVARC aug 6 + FN, the per-puzzle analogue of 12 h for 240 tasks, scored against 46.81 ([aug sweep memo][aug6]).

### 3. Make answers and restarts fail safe

**What to build.** Four guardrails, none of which changes the prompt.

(a) **Parser.** Replace the regex with ARC Prize's backscan: find the last `]`, walk back to its balanced partner, `json.loads`, require a list of lists ([ARC Prize parsing.py](https://github.com/arcprize/arc-agi-benchmarking/blob/main/src/arc_agi_benchmarking/utils/parsing.py)). Then validate. This fixes D1.

(b) **Client-side validity.** Book a grid only if it is rectangular, between 1×1 and 30×30, with integers 0–9. Otherwise record `invalid_grid` and leave the slot blank, so the tail's first priority reruns it. This fixes D2.

(c) **Demotion in the merge.** Move an FN candidate behind every valid candidate from another source when either:
- it equals its test input, or
- it breaks a shape rule that holds on every training pair: output shape equals input shape on all pairs, or one constant output shape on all pairs.

Demote, never delete. Precedent: Greenblatt rejects outputs identical to the test input and skips wrong-size programs when the size should not change ([Redwood](https://blog.redwoodresearch.org/p/getting-50-sota-on-arc-agi-with-gpt)). Poetiq gives a shape mismatch a score of 0 ([Poetiq solve_coding.py](https://github.com/poetiq-ai/poetiq-arc-agi-solver/blob/main/arc_agi/solve_coding.py)). A palette check should only be logged: ARC-AGI-2 tasks can introduce new colours, and no harness read uses one ([guardrails notes §1][gr]).

(d) **Controller.** If the client exits with request errors while the server is dead or `/health` fails, use the one restart instead of finishing. This fixes D5. Separately, keep utilization at 0.96: the fly box crashed twice with CUDA OOM at 0.97 ([overnight results][ov]).

**Expected effect.** For (a)–(c), **0–2 outputs on eval60**. No source measures an isolated gain for any validity check, and Greenblatt's 37→50% bundles filters with revision and voting ([guardrails notes §1][gr]). The demotion matters only because the merge can hold four candidates. For (d), nothing on a clean run, but it protects against the 24.86-style collapse. That failure was traced to a CUDA fault, the only one in 151 saved server logs ([tok/s profile][tps]), so it is rare but costly.

**Test.**
- **(a)–(c):** replay every saved eval60 and eval120 trace and count the records each rule changes. Any demoted grid that matches the eval solution fails the rule. Then let the item 1 confirmatory box carry the code.
- **(d):** a box rehearsal that kills one engine mid-run. It is not an accuracy test.

### 4. Ask for the second guess without the first attempt's reasoning, and skip it on agreement

**What to build.** Send try 2 with the assistant's final content only. The existing "slim" branch of `try2_messages` already does this; make it the default. Drop the parenthetical that points at reasoning the model can no longer see. The exact new wording:

```
Suppose your answer above is wrong. Re-examine the training examples and find a different interpretation of the transformation that is also consistent with all of them. Apply that alternative to the test input and give a second output grid that differs from your first answer. Be brief. End with only the grid.
```

Also extend the NVARC gate: skip the second guess when NVARC's top grid **equals** FN's first answer, and keep it for outputs NVARC left blank.

**Evidence.** Qwen says multi-turn history should hold only the final output, not the thinking ([Qwen3-Next card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking)). The cost side is measured. Second guesses were part of the tail trough (D4), and each prefill token per second costs about 0.2–0.34 generated tokens per second ([tok/s profile][tps]). The value side is small. FN's second guess converted **2 of 29** follow-ups ([in-house §2.2][ih]). On the 27B, follow-ups made **7 solves in 169**, with **102 of them spent on outputs already right** ([in-house §2.2][ih]). Under today's gate, the follow-ups that run are the agreement cases, where FN is likely already right, plus the outputs NVARC left blank. If the agreed answer is wrong, NVARC's second answer takes slot 2 instead.

**Risk.** Conversions might fall without the reasoning in view. An eval60 box cannot detect that, because 2 vs 1 conversions is noise.

**Test.** One L4 eval60 box against a same-night control. Measure prefill tokens, tail tok/s and the number of follow-ups sent. Accept if there is no collapse in outputs. The conversion question waits for the 6-h box, which can carry this change alongside item 2.

### 5–8. Measure before building

**Loop guard.** The literature's detector flags a trace when some 30-gram appears 20 or more times. Looping falls sharply with temperature: at T 0, R1-Distill-Qwen-32B looped on 0.37 of responses and QwQ-32B on 0.04 ([Pipis et al.](https://arxiv.org/html/2512.12895)). The RTX control at T 0.6 capped only **4 of 87** first passes ([overnight results][ov]), so loops are a small target. Run the 30-gram rule over saved capped traces first. Build a streaming detector in `adaptive_post` only if loops are a material share of caps. A detected loop should go to the tail (resume, or a colour-permuted rerun) rather than to a forced answer, because forced answers scored 5% against 47% for natural stops ([continue-capped memo][ccr]).

**Forced answers on follow-ups (D3).** First count follow-up records that ended `finish=length` with empty content in the overnight runs. Only if the count is large, route follow-ups through `adaptive_post` with `cap=16384` and a thinking budget.

**Qwen's forced-answer phrase.** Qwen's own phrase, `"\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"` ([Qwen quickstart](https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html)), is in-distribution and costs nothing to swap in. Forced answers rarely score, so test it by replaying the 49-trace capped panel and expect 1 output or less.

**Thought-switching penalty (TIP).** TIP is the one decoding lever with positive Qwen-family numbers: QwQ-32B-Preview on AIME24 went from 38.3 to 44.1 at α = 3, β = 600 ([Wang et al.](https://arxiv.org/html/2501.18585v2)). It needs a per-request logits processor and would forfeit compact rejection's fast path. Its in-house relatives, hedge-stop and the logit-bias arms, either lost or are unreported. Find the 25-Oct `hs-v60-bias_m2/m3` outputs before considering it ([in-house §2.8][ih]).

## Settled arms stay closed, and most outside levers fail the transfer test

The first-turn prompt should stay as it is. **Thirteen FN wording variants lost or tied** at 60 outputs: baseline 19, minimal 18, the rest 13–14 ([in-house §2.5][ih]). The strongest outside evidence points the same way. Land's basic codegen prompt solved 5 of 10 easy ARC-AGI-2 tasks against 1–2 for a prescriptive one ([Land ANALYZE_CODEGEN_PROMPT](https://github.com/beetree/ARC-AGI/blob/main/docs/ANALYZE_CODEGEN_PROMPT.md)). Generic "symmetry, alignment, repetition" hints scored 0–1 of 10 where a precise task-specific hint scored 9 ([Land ANALYZE_STRATEGY](https://github.com/beetree/ARC-AGI/blob/main/docs/ANALYZE_STRATEGY.md)).

Changing the template also changes the resume binding hash and gains nothing measurable, so even the cosmetic issues stay: the missing full stop and the double blank line. An "end with only the grid" line for the first turn is the one format sentence with a mechanical rationale, since the parser takes the last grid. The backscan parser in item 3 fixes the same failure without touching what the model reads.

The remaining levers stay out for the reasons below.

| Lever | Status | Evidence | Why not now |
|---|---|---|---|
| Grid format: digit rows / CSV | Digits lost; CSV untested in-house | 27B digits 14 vs 21/50 at +31% tokens; FN digits 2/5 vs 3/4 ([in-house §2.6][ih]). CSV beat spaced/list formats by about 1 task per 100 at gpt-5.1-none ([Land ANALYZE_GRID_FORMAT](https://github.com/beetree/ARC-AGI/blob/main/docs/ANALYZE_GRID_FORMAT.md)) | CSV's gain is about 1 output on eval60, below the ±5 noise |
| Self-check / verify follow-ups | Settled | 0 conversions; 58 of 60 re-emitted the same grid ([in-house §2.2][ih]) | Self-reflection does not find its own slips |
| Two answers up front; joint tests; rule transfer | Settled | Attempt 1 64→47; 15 vs 21/50; later inputs 9 vs 16/40 ([in-house §2.1-2.2][ih]) | Each splits reasoning that one output needs |
| Hard or soft budget forcing; hedge stop; DeepConf abort | Settled | 10 vs 24/50; FN 12 vs 17/30; hedge 59 vs 63/172; DeepConf ≈ plain cap ([in-house §2.8][ih]) | Forced answers score 0–8% |
| Tail branching | Settled | 0.5–1.4 solves per M tokens ([in-house §2.2][ih]) | The colour-permuted rerun is the better second sample |
| Code-verify | Settled 29-Oct | 49.17 vs 52.5, 18 vs 4 capped ([overnight results][ov]) | Its 86% verified-program precision would make a strong vote, but at ~10k extra tokens per output it is affordable only with a full spare pass |
| rot90 second view | Lost to colour permutation | 46.67 alone; union 45 vs 48 ([overnight results][ov]) | Single rotated views are weaker, as Akyürek found ([TTA notes §3][tta]) |
| Presence / frequency / repetition penalties | Not needed | Qwen allows presence 0–2 but warns of language mixing ([Qwen3-Next card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking)); frequency and repetition penalties hit grid digits ([sampling notes §6][smp]) | Caps are already rare at T 0.6, and penalties disable compact rejection's fast path |
| NoWait token bans | Risky | Qwen3-14B AIME25 61.33 vs 78.00 ([Wang et al.](https://arxiv.org/html/2506.08343v2)) | Losses concentrate on the hardest problems |
| NVARC re-ranking FN (product of experts) | Settled | 17.9 vs 23.1 for LLM-first ([in-house §2.11][ih]) | A scorer favours its own candidates; agreement voting keeps both solvers' slots |
| Roll at overflow | Not a harness lever yet | 12 vs 10 of 49 offline; r64r shipped with a roll bug; smoke 5 rolled 9, 6 right; splice-full2 returned only 400s ([KV levers memo][kv]; [overnight results][ov]) | Unmeasured at scale; keep out of the entry until a full run lands |

## Conclusion

The harness's levers have moved from what FN is told to which candidates exist and how they are counted. Every lever inside a single trace has now lost or tied: wording, self-reflection, stop control, forcing, and now code. What has worked comes from outside the trace: a second, decorrelated view, and agreement across three sources. That changes what the tail is for. It was built to fill slot 2 on outputs where FN and NVARC already agree. A vote wants the reverse, a third look exactly where they disagree and today's gate sends nothing.

Because the hidden set is twice the public eval, the tail is the scarcest resource in the entry. The other ranked items matter mostly because they buy colour-permuted coverage inside it:

- compact rejection's speed;
- dropping code-verify's 10k tokens per output;
- slimming the second guess and skipping it on agreement.

The next decision therefore does not need a new eval60 arm. It needs one more offline re-merge: the gated candidate pool, with colour-permuted candidates limited to what a 2-hour tail reaches. Its result sets how much of the 57.50 can be expected on Kaggle.

[cur]: <../research_notes/FN harness prompts and guardrails/current_harness.md>
[gr]: <../research_notes/FN harness prompts and guardrails/guardrails_features.md>
[pw]: <../research_notes/FN harness prompts and guardrails/prompt_wording.md>
[ih]: <../research_notes/ARC AGI 2 harness strategies/in_house_results.md>
[tta]: <../research_notes/ARC AGI 2 harness strategies/test_time_augmentation.md>
[smp]: <../research_notes/ARC AGI 2 harness strategies/sampling.md>
[p2]: <../research_notes/ARC AGI 2 harness strategies/pass2_budget.md>
[r64]: <D:/codex-work/arc2026/notebooks/arc2026-nvarc38-fnx-r64-v030-20261026.ipynb>
[r64cv]: <D:/codex-work/arc2026/notebooks/arc2026-nvarc38-fnx-r64cv-v030-20261029.ipynb>
[cfg]: <../jobs/fnx_s48_kaggle/r64_config.py>
[dacv]: <../jobs/fnx_tail_ab/direct_arm_cv.py>
[cr]: <../fnx/plugins/arc2_fnx_plugins/compact_reject.py>
[ov]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/fn-overnight-1029-results.md>
[hr]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/fn-harness-research-1028.md>
[aug6]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/nvarc-fn-6h-aug-sweep.md>
[tps]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/fn-tps-over-time.md>
[p240]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/arc2-private-set-240.md>
[ccr]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/fn-continue-capped-rescue.md>
[kv]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/fn-kv-levers-1028.md>
[r64pkg]: <C:/Users/celle/.claude/projects/D--codex-work-arc2-vllm/memory/fn-r64-package.md>
