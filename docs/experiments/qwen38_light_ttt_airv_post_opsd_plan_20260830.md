# Qwen3.8-27B light TTT/AIRV gate after OPSD

Date: 2026-08-30

## Decision question

Can a very small, label-safe test-time LoRA update plus four rotated direct
candidate rollouts add ARC-2 coverage quickly enough to precede the slower
OpenCode xhigh stage?

The primary metrics are additive exact solves and official task-macro top-1
and top-2 points per end-to-end hour. Model-load time, adaptation, inference,
inverse transforms, voting, and scoring-accounting overhead all count toward
wall time. Generated-token throughput alone cannot promote the method.

This gate starts only after the active OPSD work is terminal and audited. It
does not replace or alter either live OPSD run.

## Frozen first gate

- Model: the exact BF16 Qwen3.8-27B snapshot already used by the OPSD curves.
- Panel: the first four tasks from the label-free independent8 panel,
  `4c416de3`, `581f7754`, `62593bfd`, and `7666fa5d`.
- Panel size: four tasks and six test queries.
- Selection: deterministic prefix of the pre-existing label-free panel; test
  solutions were not used to select tasks.
- Direct candidate prompt: compact ARC digit grids, final JSON grid only.
- AIRV views: `identity`, `rot90`, `rot180`, and `rot270`.
- Every view transforms all demonstrations and the test input together. Every
  parsed prediction is inverse-transformed before comparison or voting.
- Maximum context: 8,192 tokens.
- Maximum generated tokens: 2,048 per view.
- Inference concurrency: up to eight sequences, subject to the existing
  memory probe; never reduce the frozen context as an automatic fallback.
- Sampling: temperature 0 for the first gate. Geometric views, rather than
  sampling noise, provide the independent proposals.
- LoRA: rank 8, alpha 16, dropout 0, language linear layers only, BF16 base.
- Initial learning rate: `1e-5`.

## Label-safe TTT construction

TTT uses only each task's visible training pairs. For every training pair,
construct a leave-one-out example: the remaining demonstrations are support,
the held-out training input is the query, and its known training output is the
target. Apply the same four rotations to support, query, and target. Do not
load or reference any test output while constructing prompts, training
examples, adapters, or inference requests.

The four tasks share one small panel adapter in this first systems gate. This
keeps the training cost measurable and approximates the grouped adaptation a
Kaggle notebook could afford. Per-task adapters are explicitly out of scope
until grouped TTT shows additive coverage.

## Sequential arms

1. `base_airv4`: no adapter, four direct views per query.
2. `ttt1_airv4`: one optimizer update over the frozen leave-one-out pool,
   followed by the identical four direct views.
3. `ttt3_airv4`: cumulative three updates, but run it only if `ttt1_airv4`
   either increases parsed canonical candidates, increases 3-of-4 agreement,
   or gains an exact query/task over base in the offline audit.

The conditional third arm is preregistered to bound compute. There is no
automatic 5-, 15-, or 50-update expansion from this gate.

## Candidate and escalation policy

- Rank distinct canonical grids by number of supporting views.
- Top-1 is the highest-vote grid. A tie prefers identity, then the declared
  rotation order.
- Top-2 is the highest-ranked distinct runner-up, if present.
- A candidate is eligible for an early direct-stage accept only with at least
  three of four view votes.
- Fewer than three votes, an invalid grid, a copy-input placeholder, or
  disagreement between queries of one task means unresolved. It must preserve
  any existing candidate and escalate to the normal OpenCode stage.
- The direct stage may fill missing slots; it may not overwrite a valid
  OpenCode or NVARC candidate without a later matched promotion result.

## Required evidence

The generator process writes challenges-only records. A separate scorer loads
the solutions after generation and reports:

- official task-macro top-1 and top-2 points;
- strict top-1/top-2 where applicable;
- fully solved tasks and query hits;
- additive tasks relative to base and the matched OpenCode control;
- parse failures, capped outputs, copy-input candidates, and vote counts;
- model load, training, inference, and total wall seconds;
- prompt/completion tokens and end-to-end points/solves per hour;
- exact task IDs, prompt/config/model/adapter hashes, GPU memory, and errors.

The archive must include a static provenance audit proving that test outputs
were absent from the training and inference process, plus immutable
`SHA256SUMS` and dashboard JSON/HTML.

## Promotion and stop gates

Promote only if all are true:

1. at least one additive fully solved task or one additive official top-2
   point over `base_airv4` on the same panel;
2. no baseline fully solved task is lost;
3. every admitted direct candidate has at least 3/4 canonical agreement;
4. zero test-output access, protocol violations, or malformed task bundles;
5. total wall projects to no more than 45 minutes for 15 tasks; and
6. official points/hour or exact solves/hour is at least 10% above the matched
   direct base stage after including adaptation time.

Stop after `ttt1_airv4` if it produces no exact or agreement improvement, if
training plus inference projects beyond the 45-minute/15-task bound, or if any
label-safety or inverse-transform audit fails. A four-task pass is directional
only; it earns an eight-task confirmation, not direct Kaggle integration.

## Implementation status

The challenges-only generator, offline scorer, and frozen first gate are now
implemented in:

- `src/modules/qwen38_light_ttt_airv.py`
- `scripts/run_qwen38_light_ttt_airv.py`
- `scripts/score_qwen38_light_ttt_airv.py`
- `docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json`
- `docs/experiments/qwen38_light_ttt_airv4_bf16_gh200b_plan_20260830.json`

The generator has no solution-file argument, rejects any test row containing
an output key, checkpoints after each inference batch, constructs only
training-pair leave-one-out labels, and emits whole-task 3-of-4 consensus
bundles after inverse rotation. The solution-bearing scorer is a separate
process. Eleven focused tests pass, including label-projection rejection, D4
round trips, duplicate-view invalidation, whole-task voting, and task-macro
scoring.

The exact bundle manifest SHA-256 is
`b573d74f72b5c5044b3d1a6656b9de97c2eefb87f6bfbd66f5b7640b23dd76d6`.
It is staged on GH200B and the dependency service
`arc-gh200b-qwen38-light-ttt-airv4-after-opsd-cap256-20260830.service`
is waiting for the audited cap-256 OPSD predecessor. It does not overlap or
modify the active predecessor.

A tokenizer-only preflight in B's exact training environment found 40
leave-one-out training rows totaling 104,034 tokens (median 2,596; maximum
3,977) and 24 inference prompts totaling 64,062 tokens (median 2,667.5;
maximum 3,783). Every prompt plus the frozen 2,048-token generation budget is
below 8,192. The preflight also exposed Jinja 3.0.3 in the proven environment;
the runner now has a tested byte-equivalent manual ChatML no-thinking fallback
instead of changing the environment in place.

The implementation reuses the proven BF16+PEFT loading, LoRA target
discovery, and memory-probe patterns from:

- `scripts/train_qwen35_arc_text_lora.py`
- `scripts/train_qwen35_arc_opsd_lora.py`
- `scripts/eval_opencode_airv_arc2.py`
- `scripts/independent_rescore_opencode_records.py`

This first launch is still a four-task directional gate. It cannot authorize
Kaggle integration or the conditional TTT3 arm until its terminal independent
score, wall accounting, protocol audit, and immutable archive pass the frozen
promotion rules above.
