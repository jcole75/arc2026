# Evaluation of Codex's stateful ("turn-based game") solver against the direct arm (2026-10-21 evening)

**Question (user):** Codex built a stateful ARC-2 system (persistent boards, action envelopes, macro probe/define/verify/
apply, public notes, fresh 16K-ceiling turns; handoff in `arc2_stateful_system_handoff_20261021.md`). Does it have
potential for the Kaggle score, and which experiments are worth running?

**Method:** snapshot-score the two live cohorts' current query boards (last journal event, `query/<i>` boards) against
`data/arc-agi-2_evaluation_solutions.json`, then compare with the direct arm on the **same 15 tasks / 23 query
outputs** (panel SHA `d9a8ca8c…`), using each GH200 eval120 run's `submission.json` and its `records.jsonl` token sums
restricted to those tasks. Nothing was fed back to any generator; the Luna cohort is still open (six tasks), so its
line is a snapshot, not a frozen score.

## Same 15 tasks, 23 query outputs
| system | reached | exact queries | whole tasks | output tokens (these 15 tasks) |
|---|---|---|---|---|
| Stateful, native Qwen3.8-27B GGUF, 16K-ceiling turns (R16; 10 of 15 tasks attempted, interrupted by the host RAM guard) | 10 tasks attempted | **1/23** | 1/15 | 897k (5 tasks hit the 131k task allowance with no fit) |
| Stateful, GPT-6 Luna max, uncapped (R21 snapshot; 6 full training fits, 2 not yet applied) | 15 tasks | **2/23** | 2/15 | 1,100k |
| Direct 27B, Kaggle n24 fp8 config (10-10) | 17/23 | **11/23** | 6/15 | 1,420k |
| Direct 27B, vLLM 0.30 default (10-08) | 22/23 | 7/23 | 4/15 | 1,908k |
| Direct 27B, chain3 model-sampling uncapped (10-10) | 21/23 | 10/23 | 7/15 | 1,629k |
| Direct 27B, memhole w16k (10-08) | 21/23 | 10/23 | 5/15 | 2,486k |
| Direct Flash-Next prune25 (10-17, seed2) | 17/23 | 8/23 | 5/15 | 1,406k |
| Direct 27B, recipe-nudge arm (10-21, 16 reached in a 100-min window) | 10/23 | 6/23 | 3/15 | 810k |

Direct 27B configurations land at 7–11 exact queries and 3–7 whole tasks on this panel for 1.2–2.5M output tokens.
The stateful interface with the same 27B under 16K turns produced 1 exact query (the easy 45a5af55) for 0.9M tokens,
and even GPT-6 Luna through the interface produced 2 exact queries for 1.1M tokens. Training-fit precision: native
1 of 2 full fits was query-correct, Luna 2 of 6 (the same ~50%/33% precision we measured for train-verified programs on
10-13; the hidden-pair check at 82% remains the only strong precision signal).

## Reading
- The interface removes the one thing the 27B's solves come from: long uninterrupted reasoning (median ~53k tokens per
  solve at the 65k cap). Fresh 16K turns with notes re-derive the task each turn and burn the task allowance without
  converging (five of ten native tasks spent the full 131k with no training fit).
- The positive numbers in the handoff (5/19, 7/21, 8/24 queries) are all GPT-6 Luna on other panels; on the matched
  panel Luna-through-the-interface is below our 27B direct. Luna cannot run on Kaggle in any case.
- Token economics are not better: ~90k output tokens per task native, ~73k per task Luna, versus 46k per *output* for
  the direct 27B at 65k with ~37% of reached outputs correct (eval120).
- Host state also blocks native work tonight: 2.5 GiB RAM available, swap 29.8 GB full, load 19–41, I/O stall ~60%;
  the handoff's own 16 GiB admission gate is far away, and unrelated jobs are not to be stopped.

**Decision:** no potential for the competition score; do not spend 3090/host or GH200 time on it. The one reusable
idea — executable verification with a hidden training pair as a precision gate — is already the next harness arm in
the plan (10-13 C16 V1: 82% vs 25%). The macro/verification code itself (bwrap sandbox, probe/define/verify gates) is
sound engineering and can be mined for the gate implementation; the game loop and 16K-turn policy are closed.

Snapshot scoring script: inline in the 10-21 session (reads `controller_state.json` + `episode/journal.json`); direct-arm
numbers via the GH200 `submission.json` files under `/lambda/nfs/east-3/arc2026-drm/runs/*eval120*/`.

## Addendum 2026-10-25: history handling compared with the ARC-3 harness (user question)
The ARC-3 entry (Franzen Milestone-2 / Duck `ToolAgent`) keeps **one append-only conversation per game with every earlier
reasoning block preserved** (`ARC3_PRESERVE_THINKING=1`; the Qwen3.8 templates render historical reasoning unless
`preserve_thinking` is false). It trims rarely and deeply (about 116k → 57k tokens, newest turns kept; 357 trims in
9,079 calls; ~94 % prefix-cache hits) and carries a small model-written "World model / Plan" block that is wiped at level
changes. Its own ablations: dropping earlier reasoning 0.58× levels at +66 % completion tokens; forced forgetting
0.83× levels at +35–85 % tokens per action; rolling summaries harmful; keeping condensed notes across levels null.

Codex's stateful ARC-2 solver is built the opposite way: every turn is a fresh actor, earlier reasoning is never copied
forward, and continuity rides on four ≤500-character notes plus boards and training feedback, under a 16K per-turn
ceiling. That is the ARC-3 "no preserved reasoning + forced forgetting + condensed notes" condition, all three of which
lost there, and it matches what we saw here: re-derivation every turn, five native tasks spending their full 131k
allowance without a training fit, 1/23 exact.

Our production direct arm does match the ARC-3 mechanism where it applies: one long uninterrupted reasoning stream per
output (65k cap) and, for the follow-up turn, the same conversation with the first attempt's reasoning rendered (the
default template keeps it). The exception is `try2_messages` with `--tail-priority finish`, which strips that reasoning
when the context has no room (the alternative there is no follow-up at all, so it is not the ARC-3 comparison).
