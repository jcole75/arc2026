# Stage-aligned GRPO-27 validation audit — 2026-09-07

This is a frozen, label-safe diagnostic of
`stagealigned-grpo27-r0/pilot/records.json` from
`/media/jcole75/8T/arc2026-runs/arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907`.
The archive contains prompt-visible training demonstrations and host-side
training/support verification only. I did not inspect or use evaluation query
labels, task-specific routing, or hidden answer grids.

The archive is an **incomplete checkpoint**, not a finished 15-task validation:
it records 23 outer-AIRV attempts, two training-verified candidates, 28 active
workers, and one high-priority queued task at its last checkpoint. The merged
`records` list therefore has two publishable candidates, but `2/15` must not be
treated as the final score.

## Measured failure funnel

| outcome at the host training verifier | attempts | share of 23 (nonexclusive where noted) |
| --- | ---: | ---: |
| exact training verification | 2 | 8.7% |
| semantic training mismatch | 19 | 82.6% |
| input-mutation contract failure | 3 | 13.0% |
| executable runtime exception | 2 | 8.7% |
| missing source / syntax parse failure | 0 | 0.0% |

The semantic mismatch bucket includes valid Python programs that ran but did
not reconstruct every visible training output. It is a nonexclusive count:
all three input-mutation cases are also semantic mismatches. The two runtime
failures were a `TypeError` (`'int' object is not iterable`) and an
`UnboundLocalError` (an uninitialized `dx`). The mutation and runtime defects
are actionable, but they do not account for the dominant induction/translation
failure. There was no missing `transform` source and no syntax parse failure
in the 23 archived attempts. A generic input-copy wrapper would therefore not
be expected to recover three additional demonstration solves.

The two verified attempts were task IDs `a395ee82` and `2ba387bc`. Both happened
to have a prepass response ending at the total output ceiling, which shows that
the ceiling is not an automatic rejection, but it does make the handoff less
reliable.

## Budget and interface accounting

The prepass used `thinking_token_budget=8192` with `max_tokens=12288`; the
no-thinking code seed used `max_tokens=8192`. The archive reports combined
completion usage, not a separate hidden-reasoning token count, so a
`finish_reason=length` event cannot be attributed to the hidden-reasoning
budget alone. What is directly measured is:

* 5/23 prepass calls ended with `finish_reason=length` at exactly 12,288
  completion tokens. Their visible prepass text was not closed at its final
  boundary, although the subsequent code call still produced source. Both
  exact training-verifier successes were in this capped group, so the result
  does not justify rejecting every capped response.
* 18/23 prepass calls ended normally. All 23 code-seed calls ended normally;
  none hit its code output cap.
* All 23 code-seed responses contained one fenced Python block. The extracted
  `solver_source_final` matched that block exactly and parsed as Python. Thus
  there is no measured parser or missing-source translation failure.

Across the 23 attempts, the prepass consumed 4,497.33 seconds and the code
seed 767.52 seconds. The recorded attempt time summed to 5,276.04 seconds;
the stage fractions were approximately 85.2% prepass and 14.5% code seed, with
the small remainder in orchestration. Token totals were:

| stage | prompt tokens | completion tokens | total |
| --- | ---: | ---: | ---: |
| pseudocode prepass | 56,743 | 214,160 | 270,903 |
| code seed | 83,043 | 36,486 | 119,529 |
| **all stages** | **139,786** | **250,646** | **390,432** |

The mean recorded attempt time was 229.4 seconds (median 229.7; range
174.5–294.5). The data therefore point to the prepass and its completion
boundary as the first efficiency/credit-assignment target. They do not show a
code-output truncation problem.

## What can and cannot be called a translation error

The archive has no independent semantic label for whether a wrong program
faithfully implemented a wrong pseudocode rule or mistranslated a correct one.
It is therefore not valid to call all 16 semantic mismatches “translation
errors.” The observable interface result is stronger: code extraction and
syntax succeeded 23/23, while semantic reconstruction failed 16/23. The
remaining uncertainty is induction versus semantic translation inside the
model, not file delivery.

The prior unadapted hard-support control has the same two-call interface and
also produced complete code in every recorded attempt. Its archive had 31
attempts, 2 verified candidates, 25 mismatches, and 4 runtime failures. The
reasoning rewrite comparison had 27 attempts, 2 verified candidates, and added
2,664.03 seconds and 168,853 completion tokens in its rewrite stage. It did not
increase the retained verified-candidate count. These are interface clues, not
causal score comparisons: attempt counts, concurrency, and serving conditions
differ.

The earlier compiled pseudocode development arm is consistent with retaining
the no-thinking translator: a code-seeded implementation with host training
verification reached 14/16 on its development panel, while a full
pseudocode-first two-call arm reached 8/16 and used more tokens. That history
does not prove the translator is perfect, but it gives no reason to spend a
second long reasoning pass on code generation by default.

## Two justified changes

First, train and score the deployed interface exactly, but reserve visible
pseudocode capacity explicitly. Compare a larger total completion allowance
against an explicit hidden-reasoning/final-pseudocode allocation and record
whether the final section is present; do not reject capped responses solely
from `finish_reason=length`, because both observed successes were capped.
Retained GRPO trajectories should not be prefix-truncated away from the final
rule. The reward should credit the pseudocode-stage response for host-executed
demonstration/support exactness, with balanced color/object metrics only as
auxiliary signal. This targets the measured prepass bottleneck without
pretending that shorter hidden reasoning is itself better.

Second, keep the no-thinking code translator and strengthen its small code
contract: rectangular `list[list[int]]` input, copy before mutation, always
return a rectangular integer grid, and emit only a complete `transform(grid)`
block. Run a cheap syntax/contract check immediately, then spend any repair
budget only on programs that execute but miss visible training pairs. The
archive shows that this removes real avoidable failures while preserving the
dominant prepass budget for rule induction. A full long reasoning rewrite is
not justified by the matched base27 rewrite archive.

The exact source receipts used here are:

* stage-aligned: `f53ac9a5ad246359e7d8ac5451c2d136f97bdc8521e961d9c251fa2ca523d75e`
* base27 control: `0d73b640a74e4365f91a852acf120106aaca74dc15fed4187eaa110ec4923e47`
* base27 rewrite: `a115da3d53fd31865945a96d1197c4d9a80808ca3bf21469bd7fee625c39f574`

No runtime, model server, remote job, or dashboard was changed for this audit.
