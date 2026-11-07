# Flash-Next v6: what happens after the first pass (22-Oct-2026, ~10:30 PM ET)

**Status:** analysis from the v6 notebook code plus our run data. Any notebook change below is a proposal: nothing goes
to Kaggle without Son's go.

**Code references** point to the files exactly as v6 ships them: the notebook's `%%writefile` cells, extracted from
`notebooks/arc2026-nvarc38-fnx-s48-v030-20261022.ipynb`. In that copy, `direct_arm.py` is Jack's repo version plus
the NVARC follow-up gate, so its line numbers run about 20–30 higher than the repo copy's.

## 1. Timeline on a 120-task / 172-output hidden set at eval120 pace

The premise needs one correction first: **Flash-Next does not get ~11.5 h.** It starts only after NVARC releases
the GPUs.

| Phase | When | Source |
|---|---|---|
| NVARC, long settings (MAX_SECONDS_PER_KEY 1200, 4 permutations) | 0 to ~5.0 h | `settings.py:42`. The ~5 h is Jack's estimate for this NVARC setting (codex_task_C22/C25 notes); there is no hidden receipt. |
| FN setup and boot | ~5.0 to 5.1 h | v6 measured 33 s of setup plus a 4.4 min boot |
| FN deadline | 11.58 h | `c25_flashnext_runtime.py:290`: min(hard_stop, start + 42,300) − 600 |
| Last new launch | 11.17 h | deadline − 1,500 s (`c25:221`) |
| Hard stop for requests | deadline − 60 s | `c25:222` |
| First pass, 172 outputs | ~4.3 h, ending ~9.4 h | See below |
| Second guesses | inline, not a separate pass | See below |
| After the last job finishes | **idle: the notebook ends** | See below |

**FN launch window:** about 6.1 h.

**First-pass length.** The head-to-head (h2h) measured 121 outputs in 3.0 h at 759 tok/s with 48 lanes. Jobs run
smallest task first (`direct_arm.py:444`), so the remaining 51 are the largest. At about 62k tokens each they add
roughly 3.2M tokens, about 1.2 h plus the tail drain.

**Second guesses.** They run right after each answer, only for `finish == stop` with a parsed grid
(`direct_arm.py:806`). They are skipped when NVARC's top answer differs from FN's (`direct_arm.py:550-563`) and are
capped at 16,384 tokens (`c25:226`). Expect at most about 10 min in total.

**What runs after the pass.** Nothing. The 48-worker pool drains (`direct_arm.py:811`) and the client exits. The
controller then marks the run `competition_predictions_banked` and stops (`c25:494-497`). There are no retries of
capped or unparsed outputs. `stream_tokens_per_second` is 0, so no launch-time cap fitting happens either
(`direct_arm.py:720`).

**How much is idle.** About 2.0 h if NVARC takes ~5 h, and about 3.5 h if NVARC takes ~3.5 h.

**If the hidden set is about 2× eval120** (Jack's working assumption from the 240-task visible file, although that
file is copied training tasks): the pass needs ~8.7 h against ~6.1 h, about 70% of outputs are reached, and nothing
idles.

## 2. What a capped output submits today

A capped output has no FN grid: the client's row keeps its `[[0]]` placeholders. `merge_bank`
(`c25:159-164`) then leaves NVARC's row untouched, so the output is scored on NVARC top plus NVARC second. It is never
empty, and FN contributes nothing to it.

The same holds for stop-but-unparsed outputs (2 of 121 in the h2h). `--repair-on-eos` exists in `direct_arm.py` but
is not passed in the C25 argv.

**h2h first pass:**
- 121 outputs: 75 capped (62%), 46 stopped, 44 parsed, 30 correct.
- When FN stops on its own, it is right 68% of the time (30 of 44).
- Mean 54.3k tokens per output; the median is the cap (65,536).
- Median prompt 5.7k tokens.
- Traces for all 121 were saved: `out/h2h-stack48-final/.../client/traces`.

## 3. Continue-then-force on capped outputs

**Rescue data we already have:**

| Run | What | Result |
|---|---|---|
| FN `cc-int8-t30-1022` (targets30, INT8, resumed to 100k total) | 12 capped outputs resumed | 8 answered, **3 correct (25%)**; mean +20.8k tokens; the 3 correct needed only 2.6–6.1k |
| 27B `cc-27b-t30-1022` (arc2-vllm/out) | 6 capped outputs resumed | 5 answered, **1 correct (17%)**; mean +14.8k tokens |
| **Pooled** | 18 resumed | **4 correct = 22%** (95% CI ~6–48%). Small sample, and targets30 is not a gains panel. |
| FN tb60k, forcing at 61,440 thinking tokens (e120, 34 lanes, INT8) | Of 14 outputs past 60k | 6 stopped, 3 parsed, 2 correct: the same 2 correct as the control's long outputs |

The tb60k headline (24 solved vs 17) is mostly noise: 10 outputs flipped among the 41 that both runs finished,
including short ones far below the budget. The 27B's tb61k went the other way (18 vs 20, closed).

**Conclusion:** forcing at the cap alone rescues little. Continuing to think is what rescues.

**Cost at stack48 pace:**
- **Context room.** `max_model_len` is 98,304 (s48_config). A capped context is about 71k tokens (5.7k prompt plus
  65,536 thinking), which leaves N ≈ 22k more thinking plus about 2k for the forced answer (transition-phrase end
  string).
- **Re-read.** About 107 capped outputs × 71k ≈ 7.6M prefill tokens. Prefix caching is off, so everything is
  re-prefilled.
- **New tokens.** About 107 × ~18k ≈ 1.9M decode tokens.
- **KV.** Each resumed lane holds about 95k tokens against a pool of 1.38M tokens per engine (v6 log), so about 14
  lanes per engine, 28 in total, not 48. Decode at 28 lanes should run around 550 tok/s.
- **Time.** About 1.3–1.5 h. That fits the ~2 h idle tail if NVARC takes ~5 h and the hidden set is the size of
  eval120.

**Expected gain:**
- 22% × 107 ≈ **23 newly correct FN answers** (range 6–51).
- Only about 70–80% of those add score. The rescue goes into slot 1 with NVARC top in slot 2, so it helps only where
  NVARC was wrong on both attempts, and it can displace a correct NVARC second answer.
- Net: about **+17 outputs (range +5 to +38)** on 172. Treat this as speculative until the measurement below.

**Box needed to firm it up (one, about $5):** run `continue_capped.py` on the h2h's 75 capped outputs, from their
saved traces, with `--force-answer 2048`. The context is about 98k on stack48; alternatively use
`max_model_len` 131,072 and a 100k total, as the cc run did.
- About 5.3M prefill plus 1.35M decode tokens: ~1–1.2 h of serving plus ~15 min of boot.
- About $5 at the lever boxes' rates.
- Gives the rescue rate on 75 eval120 outputs and the real wall time.

**Notebook change (proposal, not built):** in `direct_arm.py`, after the first-pass jobs, queue one "resume capped"
job per `finish == length` record, using its saved trace.
- Thinking budget: N = min(22k, 98,304 − context − 2k), then the transition string and up to 2k answer tokens.
- Fill attempt_1 only if it still holds the `[[0]]` placeholder.
- Obey `--deadline-seconds` and `--hard-deadline-seconds`.
- Cap resume concurrency at about 24 to fit the KV pool.

The pool consumes jobs in order, so resumes start the moment fresh jobs run out and fill the tail's draining lanes.
If no time is left, they never launch and cost nothing. That makes the change safe under either hidden-size scenario.

## 4. Other tail idle that could become solves

- **Tail drain.** The last ~48 outputs run on fewer and fewer lanes. The resume queue fills those lanes, so no
  separate "more lanes" change is needed: KV limits the resume concurrency anyway.
- **Stop but unparsed** (~2% of outputs): pass `--repair-on-eos`. The flag already exists and allows one answer
  continuation of up to 4,096 tokens. It is cheap, worth about 1–2 outputs.
- After the resume pass, any remaining time has little left to win (a second sample of outputs that capped twice).

## Recommendation

1. Run the one measurement box (~$5, ~1.5 h): continue_capped plus force on the h2h's 75 capped outputs.
2. If the rescue rate is at least ~15%, build the resume-capped tail in `direct_arm.py`, together with
   `--repair-on-eos`. Rehearse it on Kaggle and submit only on Son's go.
3. The idle tail exists only if NVARC finishes in ~5 h and the hidden set is the size of eval120; neither is
   confirmed by a hidden receipt.

## Result: continue-then-force on the h2h's 75 capped outputs (`arc2fnx-cc-h2h75-1022`, 23-Oct, 12:00–2:19 AM ET)

**Setup:** stack48 config, 24 lanes. Each output continues from its saved reasoning up to the 98,304-token context;
if it caps again, the answer is forced with "…</think>\n\nFinal answer:\n" and 2,048 tokens. Scored against eval120
truth.

**Rescue: 17 of 75 correct (23%).** That matches the earlier pooled 22%.
- **Kept thinking and stopped on its own (32):** 30 answered, **15 correct (47%)**.
- **Capped again, answer forced (43):** 32 answered, only **2 correct (5%)**. The force guarantees an answer, but it
  is rarely right.
- **Extra tokens the correct ones needed:** from 0.8k to 28.5k (11 of the 17 within 12k).
- **Head-to-head total:** 30 → 47 solved of the 121 completed outputs, +57%.

**Cost:**
- **Re-read:** 5.35M tokens (prompt plus first-pass reasoning).
- **Newly generated:** 1.47M (mean 19.6k per output).
- **Wall time:** 113 min of client time plus a 12-min boot, at 24 lanes (peak 24 running, mean 20.4).
- **Throughput:** prefill 1,406 tok/s and decode 218 tok/s. Most of the time was spent re-reading.
- **Health:** 0 preemptions; KV peaked at 79% per engine.
- **Box cost:** $5.50.

**Slot merge (modeled; we have no NVARC eval120 answers):** a rescue lands in slot 1 with NVARC's top answer in slot
2. It adds score only where NVARC was wrong on both attempts. With Jack's calibration (NVARC is right on ~25% of the
outputs the LLM misses), about 13 of the 17 add score.

**Implication:** an in-place extension (the adaptive cap) skips the 5.35M-token re-read, so it should reach the same
rescues in about half the time.
