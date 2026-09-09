# Stage-aligned 27B GRPO control audit — 2026-09-07

## Corrected coverage interpretation

The earlier shorthand that the 2/15 versus 1/15 difference “mostly measures
coverage” was too strong.  The frozen outer AIRV metadata shows that **both
arms attempted all 15 distinct panel task IDs**.  The difference is instead
that the base arm produced two training-verified, publishable task records and
the GRPO arm produced one.  The arms also made different numbers of attempts
and were run with different serving configurations, so the result is still not
a clean policy-quality comparison.

| arm | outer attempts | distinct task IDs attempted | raw records | training-verified attempts | selected/publication records | top-2 points |
|---|---:|---:|---:|---:|---:|---:|
| unadapted base | 31 | 15/15 | 31 | 2 | 2 | 2/15 |
| eval-support GRPO | 24 | 15/15 | 24 | 1 | 1 | 1/15 |

The two arms share one verified task, `2ba387bc`, and both solve it.  The base
arm’s second verified task is `aa4ec2a5`; the GRPO arm attempted that task but
its attempt failed training verification.  Thus the observed score gap is
consistent with a difference in the rate of producing a verified candidate,
plus stochastic task/sample coverage, rather than a measured loss in intrinsic
transformation quality.  It is not justified to attribute the gap solely to
coverage: the unique-task attempt coverage is identical (15/15), while the
number of samples and verified-candidate outcomes differ.

The run-level results report `airv_attempts` and `completed_records` separately:
the base result is 31 attempts and 2 records ([RESULT.json](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_base27_v1_20260907/RESULT.json:4)),
and the GRPO result is 24 attempts and 1 record ([RESULT.json](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907/RESULT.json:4)).
The corresponding score and verified-attempt fields are at [base lines 20–24, 112](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_base27_v1_20260907/RESULT.json:20)
and [GRPO lines 20–24, 114](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907/RESULT.json:20).

## What “attempted”, “valid”, and “published” mean here

Each `outer_airv_attempts` entry in the archived `pilot/records.json` has a task
ID, view/sample key, `training_verified`, and `raw_records`.  Counting these
entries gives the 31 and 24 attempt totals above.  A raw record can contain all
three stages (`pseudocode_prepass`, `pseudocode_code_seed`, and a skipped
`solver`) and still be unusable because host-side training verification failed.
In the audited archives:

* base: 29 raw records failed training verification; 2 passed;
* GRPO: 23 raw records failed training verification; 1 passed;
* every failed raw record had no submission candidate and retained empty
  `attempt_1`/`attempt_2` slots;
* every passed raw record supplied a candidate and was retained in the merged
  `records` list.

This distinction is implemented in the frozen finalizer.  It scores the
merged `submission.json` first, reads `metadata.outer_airv_attempts`, counts
tokens from raw stage usage, and reports `completed_records` and
`training_verified_attempts` independently ([base finalizer lines 70–103](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_base27_v1_20260907/finalize_local.py:70),
[GRPO finalizer lines 72–105](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907/finalize_local.py:72)).
The full archived metadata is in:

* `/media/jcole75/8T/arc2026-runs/arc2_eval_support_fold_hard15_base27_v1_20260907/base27-r0/pilot/records.json`
* `/media/jcole75/8T/arc2026-runs/arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907/evalsupport-grpo27-r0/pilot/records.json`

The raw archive audit found all 15 panel IDs in each arm’s attempt list.  The
selected merged records were only `2ba387bc`, `aa4ec2a5` for base and only
`2ba387bc` for GRPO.  This is why `completed_records` must not be read as the
number of tasks tried.

## Remaining comparison confounds

The corrected coverage accounting does not repair the larger experimental
problem: the old base and old GRPO arms were not matched at serving time.
The base server used no LoRA, 65,536 maximum model length, 65,536 maximum
batched tokens, and a persistent vLLM cache ([base runner lines 5–7, 17–20](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_base27_v1_20260907/run_one.sh:5));
the GRPO server enabled LoRA, used a 262,144 maximum model length, 32,768
maximum batched tokens, and no persistent cache ([GRPO runner lines 6–8,
17–21](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907/run_one.sh:6)).
The request-level prompt and sampling protocol was matched on common captures,
but the trainer’s NF4 Transformers log-probability model is also not the same
quantization path as the NVFP4 vLLM rollout server.  Therefore 2/15 versus
1/15 cannot establish that the adapter helped or hurt policy quality.

## Smallest high-value next experiment

The next priority should be the already-prepared **matched unadapted control**:
same NVFP4 model, LoRA-enabled server, model length/batched-token limits,
cache policy, concurrency, AIRV routing, budget, prompt stages, and seed as the
adapter arm, with the base alias selected so the loaded adapter is not applied.
This isolates the adapter from the old serving confound without changing the
research question or spending another training run.

After that control freezes, compare paired task IDs and report at least:

1. attempted task IDs and raw attempts;
2. training-verification pass rate per attempt and per unique task;
3. publishable records and official-equivalent top-1/top-2 points;
4. stage token totals, completion lengths, and time to candidate;
5. the paired outcome on each task reached by both arms.

A single additional point on this 15-task panel is diagnostic and does not
authorize the full balanced-GRPO launch. Compare the serving-matched base, run
the stage-only ablation, and replicate a promising result before committing
to a broader sweep. These are held-out demonstration folds, not original ARC
evaluation queries. If the matched control is tied or better, hold the broad
sweep while auditing stage routing and the quantization/log-probability
mismatch. Historical 2/15 results are not the promotion control.

## Stage-only adapter ablation

The smallest implementation ablation after the matched control is to route the
adapter only to `pseudocode_prepass` and route the base alias to
`pseudocode_code_seed`.  The current archived runners pass one served model ID
to the fallback for both stages ([base line 30](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_base27_v1_20260907/run_one.sh:30),
[GRPO line 31](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907/run_one.sh:31)),
although the adapter was trained on the pseudocode-stage objective.  This
stage-only arm tests whether applying a pseudocode-trained adapter to the direct
code translator is causing interference.  It changes one routing factor,
keeps the matched serving envelope, and should be run before changing reward
weighting, adding repair, or launching the full balanced trainer.

No frozen scripts, running services, remote jobs, or model artifacts were
modified during this audit.
