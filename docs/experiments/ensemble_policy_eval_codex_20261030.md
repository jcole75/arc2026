# Flash-Next token allocation — independent Codex analysis, 2026-10-30

**Recommendation:** retain A’s finish-slot selection, two full passes and conditional retries. At the likely 45k–60k budget, dispatch initial requests before follow-ups, and skip follow-ups that cannot fill either submission slot. Keep the 16k follow-up cap. This gives **+3.4 correct outputs per 172 at 60k, 90% interval −1 to +9**, in the paired replay. It is a modest scheduling hypothesis, not an established accuracy improvement. At approximately 85k, A’s existing ordering is marginally better. Do not commit the budget to three full passes or disagreement-driven voting.

Run `python3 scripts/ensemble_policy_eval_codex.py`. The [script](../../scripts/ensemble_policy_eval_codex.py) prints input hashes, coverage, endpoint checks, curves, paired intervals and sensitivities; it regenerates the [chart](ensemble_policy_eval_codex_20261030.png). Defaults: seed 20261030, 400 attempt/order permutations, 1,600 output bootstraps, 800 task-cluster bootstraps. No model execution or network is used.

**Data and exclusions.** Paths below are relative to `/media/jcole75/8T/arc2026-runs`; only the specified run directories were read.

- `h2h_tp1/{a,b,c}/acc/*/direct/v_*/records.jsonl`: all 172 outputs each. Reconstructing the two slots reproduces the stored submissions: A **113 / 27,920,470 tokens**, B **104 / 33,423,362**, C **107 / 34,125,584**. A averages 162,328 tokens/output. These are local public-eval results.
- A supplies the paired scheduling/follow-up counterfactuals. For policies without follow-ups, combine only the **1,197 fresh tail requests from A/B/C**, with at least four per output: identical model, prompt, temperature 0.6 and top_p 1.0. Keep A’s initial request fixed. B and C also receive separate policy replays using their own initial requests. B’s tail order stays fixed because follow-up availability depended on preceding agreement; its result is not a paired-seed causal comparison with A.
- `runs_20261030/box_x3h28-k256/.../v_A`: separate 47-output sensitivity; reproduces 26/47 and 7,998,113 tokens. `h28_k256_t06` and `h28_base_k256`: four complete 47-output seeds each, analyzed separately by temperature. Their different mask, no skip-4 and top_p 0.95 prohibit pooling with the entry.
- Farm coverage below counts outputs with at least one `stop`/`length` record, including incorrect answers. Missing outputs are not silently dropped to create an easier panel.

| Farm | Relevant coverage /172 | Reason excluded from primary replay |
|---|---:|---|
| v1 | 0 | Recorded IDs do not intersect evaluation truth |
| c1 | 030: 147 | top_p 0.95; incomplete |
| v2e | baseline: 39; 000: 37 | Different sampling; incomplete |
| c2 | T06: 154; P06: 161 | top_p 0.95; P06 additionally changes prompt/program execution |
| fixab | NEW06/OLD06: 172 each | top_p 0.95; different harness versions |
| s1c | T06: 126; T06P1: 128 | Incomplete/repeated/error records; T06P1 reached 160 distinct outputs |

Across all inventoried arms: **12,618 rows; 626 lack usage**, charged zero as requested. Primary A has 15, B 151 (including 141 skipped-follow-up markers), C 11, x3 eight, and the eight holdout seed files zero. No RL checkpoints were read.

**Method.** Reconstruct episodes using `second_guess`, `tail_attempt` and `resumed`. Contrary to the task’s schema description, **`chain_step` indexes successive test inputs, not second guesses**. A resume belongs to its original attempt. Preserve each follow-up’s parent; shuffle fresh independent episodes without replacement. Never duplicate a recorded request to manufacture agreement. Slot selection uses grids and observed history only; truth is consulted afterward.

Spend a shared budget of `outputs × tokens/output`, rather than granting each output an isolated allowance. Simulate 32 equal-rate lanes on 172 outputs, equivalent to 64 on 344. Charge every completed request and all active prefixes at the cutoff; unfinished/`length` requests earn nothing. Prioritize initial dispatch for the coverage policies; keep A’s no-answer-first, then fewest-reruns/shortest-first-answer tail priority. Initial output order is randomized; the script separately checks task-size ordering. This is a token-service surrogate, not an exact reconstruction of task-chain execution or GPU scheduling.

Retain observed adaptive initial costs. **65 stopped initial A requests exceed 65,536 tokens**: the nominal cap is soft. A’s initial answers score 79; strict truncation at 64k leaves 62. Hard-cap rows truncate prefixes, never invent forced answers or new continuations. They are stress tests with finite recorded support; flat endpoints are not forecasts of unlimited resampling.

Expected correct per **172**, with **90% output-bootstrap intervals**:

| Policy | 45k | 60k | 85k | 120k |
|---|---:|---:|---:|---:|
| A: inline 16k follow-ups, finish slots | 56.8 [47,68] | 76.3 [64,89] | 91.1 [80,104] | 104.9 [94,116] |
| A, skip unusable follow-ups | 56.8 [47,68] | 76.3 [64,89] | 91.1 [80,104] | 105.8 [94,117] |
| **Coverage first, useful 16k follow-ups** | **59.4 [48,72]** | **79.8 [67,93]** | **90.7 [80,104]** | **105.8 [94,117]** |
| Coverage first, useful 8k follow-ups | 59.4 [48,72] | 80.1 [67,93] | 90.7 [78,104] | 106.0 [95,118] |
| No follow-ups, two full passes + conditional; pooled tails | 59.4 [48,72] | 77.1 [66,90] | 86.6 [75,100] | 100.1 [89,111] |
| Three full passes + conditional, main-only vote; pooled tails | 59.4 [48,72] | 77.1 [66,90] | 86.6 [75,100] | 100.1 [89,111] |
| A + weighted voting | 56.8 [47,68] | 76.3 [64,89] | 91.1 [80,104] | 104.9 [94,116] |
| B: vote/disagreement/agreement-follow-up; separate run | 60.9 [49,74] | 74.7 [64,86] | 79.7 [68,94] | 91.0 [80,105] |
| C: vote/disagreement/no-follow-up; separate run | 60.4 [48,74] | 76.2 [65,88] | 83.6 [72,96] | 97.8 [85,109] |
| Coverage/useful 16k follow-ups; hard 64k | 55.0 [44,67] | 68.6 [58,80] | 81.7 [70,94] | 98.7 [86,111] |
| Same; hard 48k | 48.8 [39,58] | 52.8 [42,63] | 58.9 [48,70] | 70.0 [59,81] |
| Same; hard 32k | 34.4 [26,43] | 36.6 [28,46] | 42.0 [33,51] | 42.0 [33,51] |

Numerical winners: **45k B; 60k coverage/8k; 85k A/skip; 120k coverage/8k**. B’s early lead includes different initial draws and is inconclusive. The 8k advantage over 16k is tiny and reverses under task-size ordering: at 60k, A/coverage-16k/coverage-8k score **77/81/79**. Hence my recommendation preserves 16k. Its paired gains versus A at 45/60/85/120k are **+2.6 [−2,+9], +3.4 [−1,+9], −0.5 [−2,+2], +0.9 [0,+3]**. At 45k the gain becomes zero with task-size ordering. None establishes a substantial win.

**Exact policy flags** after the scheduling edits below; retain the entry’s I/O, concurrency and remaining-runtime deadline:

```text
--attempts 1 --temperature 0.6 --top-p 1.0 --chain-tests
--max-tokens 65536 --context-tokens 98304 --min-useful-tokens 49152
--adaptive-cap 65536 --adaptive-answer-tokens 4096 --long-lanes 24
--second-guess --second-guess-max-tokens 16384
--tail-pass --tail-priority finish --full-passes 2 --tail-max-tries 3
--tail-resume --tail-resume-total 98304 --tail-force-tokens 2048
--tail-min-tokens 8192 --tail-tokens-per-second 18
--stream-tokens-per-second 0
```

Leave `--vote-slots`, `--extra-on-disagree` and `--followup-on-agree` absent; top_k remains the model’s 20. Required client edits: queue `second_guess` histories behind initial dispatch, preserving sibling-test conversations; in `finish_record`, call `tail_followup` only when `finish_slots` lacks a distinct second grid. Neither behavior currently has a flag. At an 85k planning budget, retain inline initial follow-ups and apply only the slot-usefulness gate. This analysis does not modify the client.

**Where I disagree with the docs.** Their four-pass farm ensemble mixes top_p settings and incomplete coverage. Their earlier 172-hidden-output projection cannot be used for approximately 344 outputs. The unlimited-budget 113-versus-104 comparison does not itself establish budget dominance. The `--min-useful-tokens` help claim of no correct answers below 32k is contradicted by 30 initial A solves; nevertheless this flag is an admission/context threshold, not a minimum reasoning length, and changing it also changes chaining.

**Risks:** one initial draw per arm/output; adaptive selection of recorded tails; no multiple-policy-selection correction; fixed recorded chain contexts; RTX-to-L4 KV, prefill and soft-cap behavior; unknown hidden difficulty. Task-cluster intervals also include zero for the proposed 60k gain. The separate x3 holdout shows only about +1.1/172 at 60k for coverage/16k. These intervals omit hardware and dataset shift: the true maximizing policy is not identified with confidence.
