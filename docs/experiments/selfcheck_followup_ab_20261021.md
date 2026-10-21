# Self-check follow-up vs second-guess: A/B on the 27B (GH200, 2026-10-21)

**Result: the self-check turn does not repair anything — it agrees with itself.** Same budget, same first-answer
accuracy; the control's second-guess turn converts 4 of 104 outputs, the self-check turn converts 0 of 102 because
58 of its 60 parsed follow-ups return the first grid unchanged. Closed; the near-miss population (18–19% of eval120
outputs are same-shape answers with ≤5% wrong cells) needs *external* verification, not self-reflection.

## Setup
`scripts/memhole/gh200_queue/q58g9_selfcheck_ab_eval120.sh`: Qwen3.8-27B NVFP4 on vLLM 0.30 (entry serving: n16,
fp8 KV, host tier 32 GB, MTP-2, prefix caching), eval120 smallest-first, xhigh, one attempt at the 65,536 cap,
chain-tests, 100-min windows per arm, fresh server per arm. Follow-up after every answered output (finish=stop):
- **CTRL** `--second-guess`: "Suppose your answer above is wrong … find a different interpretation … give a second
  output grid that differs from your first answer."
- **SELF** `--second-guess --self-check` (`scripts/direct_arm.py` SELF_CHECK, 10-21): "verify your rule on training
  Example k (the largest) step by step, compare cell by cell; if it matches re-check the test output for execution
  slips and give the final grid; if not, correct the rule and re-derive." The grid fills attempt 2 only if it differs
  from the first answer.
Scoring: `score_selfcheck.py` (on the GH200) against the public solutions; attempt 1 = first answer, attempt 2 =
follow-up grid.

## Numbers (window end, 16:50 CT)
| arm | outputs reached | first finish stop/length | attempt 1 correct | attempt 2 correct | any correct | follow-ups (parsed / same as first) | conversions (a2 right, a1 wrong) | tokens first / follow-up |
|---|---|---|---|---|---|---|---|---|
| CTRL second-guess | 104 | 69 / 35 | 38 | 4 | **42** | 66 (52 / 0) | **4** | 4.82M / 0.55M |
| SELF self-check | 102 | 69 / 33 | 40 | 0 | **40** | 65 (60 / 58) | **0** | 4.70M / 0.46M |

First-answer rate is the same (37–39%); cap-outs the same (~33%). The second-guess turn earns its 0.55M tokens
(+4 outputs ≈ +4% of reached outputs; ~140k tokens per new solve). The self-check turn is a no-op: told to verify and
repair, the model re-derives the training example, declares it consistent and re-emits the same grid (58/60), including
on the ~20 same-shape near misses in this slice.

## Reading
- Self-reflection cannot find execution errors the model just made: it reproduces the same mistaken execution when it
  "verifies". This matches the literature on self-correction without external signal.
- What converts near misses is a *concrete mismatch* the model did not generate itself: executing a candidate
  program (or the model's stated rule) on the training inputs and feeding back which cells differ. The 10-13
  `program_xhigh_eval120` run already showed the shape: 31 of 57 answered outputs correct (54% precision on the
  half panel) but low coverage. The harness that stacks with coverage is **direct answer first, then a
  program-verified repair turn for outputs whose rule can be expressed as code** — the verification runs in the
  client (sandboxed Python on the train pairs), and the model gets the diff, not a request to introspect.
- Keep `--second-guess` in the entries (it is the gated follow-up; +4/104 here, 10 new solves of 97 wrong on the
  10-09 replay). `--self-check` stays in the client as a closed option.

## Next (proposal P-repair v2, team ideas)
Client-side verifier turn: after the first answer, ask for a Python `transform(grid)` consistent with the training
pairs; run it on every training input (timeout, no I/O); if all match, apply it to the test input and use that grid
as attempt 2 (or 1 when the direct answer was unparsed); if some differ, return the first mismatching example's
expected vs produced grid and allow one revision. Cost: one extra turn per answered output (~15–25k tokens);
expected: a share of the 18–19% near misses plus unparsed outputs; test on the GH200 against CTRL with the same
100-min windows before any entry change.
