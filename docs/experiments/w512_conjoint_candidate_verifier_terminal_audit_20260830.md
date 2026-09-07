# W512 conjoint whole-board candidate verifier terminal audit

Date: 2026-08-30

## Decision

Promote the seed-43 `input_accuracy_mean` verifier as a label-safe candidate
ranking layer over the frozen 27B candidate bank. It preserves the production
primary in attempt 1 and chooses attempt 2 from already-generated candidates.
It is not a generator and cannot improve tasks for which the bank contains no
correct candidate.

## What was trained

The verifier is a W512-C4 conjoint denoiser with the generator and support
backbone frozen. For every proposed output it performs both directions:

1. mask 25%, 50%, 75%, or 100% of the known test-input board and reconstruct
   those cells while conditioning on the proposed output;
2. mask the same fractions of the proposed output and reconstruct those cells
   while conditioning on the known test input.

The ranking signal selected by the preregistered development split is mean
masked-input reconstruction accuracy. This directly implements the intended
test: a more transformation-consistent proposed answer should make the known
input board easier to denoise back to its gold, observed value.

The bidirectional implementation is in
`drm/DenoisingRecursionModels/models/input_denoising_adapter.py` and
`drm/DenoisingRecursionModels/models/losses.py`. The label-free evaluator is
`drm/DenoisingRecursionModels/scripts/evaluate_candidate_input_verifier.py`.

## Frozen evaluation contract

- 30 holdout tasks, 50 queries.
- 177 unique candidates from 14 completed, protocol-compatible NVFP4 sources.
- Candidate-bank selection used no query solution labels and admitted no
  untouched placeholder fillers.
- The GH200 ranking bundles contained challenges, candidates, checkpoints, and
  no solution file.
- Ranking receipts were frozen before the controller-only scorer opened the
  local solutions.
- Policy choice used the dev15 half only. Confirm15 labels were not used for
  policy selection.
- Primary attempt 1 was immutable.

## Audited result

| Policy | Official points | Exact tasks | Query hits |
|---|---:|---:|---:|
| Preserved 27B primary | 15.1667 / 30 | 13 / 30 | 24 / 50 |
| Selected W512 hybrid | 20.1667 / 30 | 17 / 30 | 33 / 50 |
| Frozen candidate-bank oracle | 22.1667 / 30 | 21 / 30 | 37 / 50 |

The selected policy adds 5.0 official points, four exact tasks, and nine query
hits without changing attempt 1. Its disjoint halves are:

- dev15: 9.8333 points, nine exact tasks, 17 query hits;
- confirm15: 10.3333 points, eight exact tasks, 16 query hits.

The candidate bank still contains four more exact tasks and four more query
hits than the selected policy recovers. That remaining oracle gap is the next
ranking target; it is not evidence that another generator rollout is needed.

## Integrity evidence

The following immutable archives independently passed every entry in their
`SHA256SUMS` manifests during this audit:

- `w512_candidate_verifier_expanded_nvfp4_ensemble3_v1_gh200a_20260830`
- `w512_candidate_verifier_expanded_policy_gate_v1_20260830`
- `w512_conjoint_verifier_checkpoint_sweep_full30_v1_20260830`

All three seed evaluations have `EVALUATION_AUDIT_COMPLETE`; their checkpoint
audits report that all 70 adapter tensors changed, the frozen generator/support
tensors remained bit-identical, and test-query labels were not used. The
promoted policy archive contains `PROMOTED`, and all four preregistered gates
passed.

## Deployment limitation

The +5-point result is an offline ranking result over an expensive 177-candidate
bank. A Kaggle notebook must reproduce enough of that bank within twelve hours
and run the W512 verifier cheaply enough to retain the coverage gain. Therefore
the next deployment test should freeze a source-budget frontier and measure
official points, exact solves, and verifier time on L4 before integrating it.
