# Qwen3.8 OPSD BF16 LoRA merge precision audit

## Scope

This is a read-only audit of the live two-seed OPSD learning curve.  It does
not modify either trainer or its frozen `5,15,50` protocol.  The question is
whether the temporary PEFT merge used for checkpoint evaluation is numerically
equivalent to the dynamic LoRA path planned for the later OpenCode gate.

## Runtime contract

- Base: `Qwen3.8-27B-1d4bf0f2-20260829`, loaded in BF16.
- PEFT: `0.20.0`.
- Adapter: GH200A seed `20260829`, cumulative step 15, LoRA rank 16 and alpha
  32.
- PEFT `Linear.merge()` performs an in-place add to the base tensor and
  `Linear.unmerge()` subtracts the delta from that tensor.  The BF16 base
  therefore rounds both operations.
- The trainer evaluates checkpoints inside `_adapter_merged_for_inference()`.
  The queued vLLM OpenCode gate instead uses `--enable-lora` and a dynamic LoRA
  module.

## Measured precision effect

Twenty small LoRA-targeted matrices were sampled across the full model depth.
The sample contained 4,915,200 BF16 base weights.  For each matrix the audit
computed the FP32 rank-16 delta from the saved adapter, reproduced PEFT's BF16
in-place merge and unmerge, and compared the tensors elementwise.

| Quantity | Step-15 sampled result |
| --- | ---: |
| LoRA delta rounded to zero by BF16 merge | 93.0703% |
| Base elements changed by the merge | 6.9297% |
| Base elements not restored bit-exactly after unmerge | 0.1232% |

The sampled LoRA-delta RMS ranged from approximately `3.04e-6` to `4.60e-6`.
Round-trip drift in individual examples was small in absolute magnitude, but
it affected thousands of weights per sampled matrix.

An independent repeat across representative step-5-to-step-15 layers on both
GH200 hosts found the same qualitative result: approximately 93% of sampled
deltas had no effective BF16 merge update, while approximately 0.05% to 0.12%
of sampled base elements were not restored bit-exactly.  The residual
round-trip drift RMS was approximately `5e-8` to `1.6e-7`, with maxima from
`1.5e-5` to `3.05e-5`.  Repeating the merge/unmerge cycle stabilized after the
first cycle in the sampled tensors rather than continuing to accumulate.

This is not proof of a score error.  A prior fresh-load step-1 check found the
same dev8 exact-task and exact-row counts under the original unmerged LoRA path
and a permanently merged BF16 model (`2/8` tasks and `3/11` rows).  It does
show that the two inference paths are not numerically interchangeable, and
that repeated merge/unmerge calls can perturb the base used by later updates.

## Decision impact

1. Preserve the live learning curve and its immutable audit; do not relabel it
   as a dynamic-LoRA quality result.
2. Treat any selected checkpoint as a merged-BF16 public-dev screening
   candidate only.
3. Require the already queued label-safe dynamic-LoRA OpenCode gate before a
   score or production claim.
4. Before selecting a checkpoint from the archived curve, fresh-load the exact
   base separately for steps 0, 5, 15, and 50 and rerun the frozen 11
   deterministic development queries.  Require row-level agreement with the
   archived in-process evaluations and unchanged checkpoint rankings.  For the
   selected checkpoint, also compare fresh merged and fresh unmerged outputs.
5. If that gate is negative, evaluate the other saved checkpoints dynamically
   rather than concluding that OPSD itself is negative.
6. Future learning curves should either evaluate the unmerged adapter or
   snapshot and restore the base weights bit-exactly around a merged
   evaluation.  A checksum/elementwise round-trip assertion should be part of
   the checkpoint evaluator.

## Terminal two-seed curve result

Both independently seeded cumulative curves completed all 50 updates on the
same task-disjoint public development panel.  Exact task and row counts were
identical across seeds:

| Checkpoint | Seed 20260829 | Seed 20260830 |
| ---: | ---: | ---: |
| Base / 0 | 1/8 tasks, 2/11 rows | 1/8 tasks, 2/11 rows |
| 5 | **2/8 tasks, 3/11 rows** | **2/8 tasks, 3/11 rows** |
| 15 | 1/8 tasks, 2/11 rows | 1/8 tasks, 2/11 rows |
| 50 | 1/8 tasks, 2/11 rows | 1/8 tasks, 2/11 rows |

The stable exact tasks at step 5 were `1cf80156` and `dae9d2b5`; later
training retained only `1cf80156`.  Thus the step-15 dip was not temporary by
step 50, and step 5 is the consensus screening checkpoint.  These are direct
answer-generation public-development results, not holdout30 OpenCode official
task-macro results.  Production promotion still requires the queued dynamic
LoRA OpenCode gate and the fresh-load parity audit above.
