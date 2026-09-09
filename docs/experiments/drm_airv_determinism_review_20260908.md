# DRM AIRV and determinism review, 2026-09-08

## Verified submission result

Authenticated Kaggle submission history confirms submission **56085712**,
`jcole75/drm-g3-1750-pool0-airv128-audited` version 4, script version
**348068493**, is **COMPLETE** with public score **15.69** and no reported
error. The user's observed runtime is approximately **8h50m to 9h01m**;
the submission API does not expose runtime, so that interval remains
user-reported. The refreshed record is
`eval_out/drm_fix_20260907/competition_submission_v4_scored_20260908.json`.

## Direct prior AIRV comparison

The strongest prior comparison is the completed inference-only replay at
`/media/jcole75/8T/arc2026-runs/drm_w1280_g3_s1750_airv128_replay_20260904`.
It reused ten saved group-3, step-1750 EMA checkpoints from the August 22
local winner, the same 30 tasks/50 queries and cohort membership, evaluation
batch 32, seed 20260817, and one frozen evaluator runtime. No training was
performed. The AIRV128 arm retained the AIRV8 arm's original nine views
verbatim and appended 120 unique views. These names count augmentations;
the identity view makes the actual totals nine and 129.

Both arms were generated before solutions were opened. On September 8,
their saved submission JSON files were independently rescored against the
same frozen solutions and the stored result was reproduced exactly.

| Setting | Official points / 30 | Task-normalized score | Attempt-1 query hits | Top-2 query hits | Fully solved tasks | Replay time, excluding training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AIRV8 | 5.5 | 18.33% | 8/50 | 10/50 | 4/30 | 6m16s |
| AIRV128 | 6.0 | 20.00% | 8/50 | 10/50 | 4/30 | 54m25s |

The top-2 changes are a loss on query 0 of the two-query task `4a21e3da`
(-0.5 task points) and a gain on the singleton `4c416de3` (+1 task point).
Thus AIRV128's +0.5/30 comes from the task weighting of two swapped hits;
the total query hits and fully solved task counts tie. AIRV128 took 8.68
times the inference-replay time. This ratio is not an end-to-end training
speedup estimate.

The AIRV8 submission exactly matches the original local winner's submission.
It is not the separate leaderboard 5.69 run, whose training recipe differed.
The local replay used eager inference; it is not a paired test of the newly
compiled Kaggle v4 recipe and cannot predict the hidden score difference.

Evidence:

- `scripts/prepare_drm_g3_airv128_replay.py`
- `scripts/run_drm_g3_airv128_replay.py`
- Replay `plan.json`, `result.json`, `COMPLETE`, and both saved submissions
- `eval_out/drm_fix_20260907/airv_and_determinism_audit_20260908.json`

## Determinism

`DRM_TTT_DETERMINISTIC=true` controls the finetuning subprocess. The repaired
recipe enables strict PyTorch deterministic algorithms, disables cuDNN
benchmarking, sets deterministic cuDNN behavior and the cuBLAS workspace
contract, and selects Flash SDPA. It preserves random training augmentation
and diffusion sampling; it does not turn these into identical views. The
TTT flag does not add deterministic enforcement to the separate AIRV
evaluation subprocess.

The completed September 7 visible eval12 comparison was:

| Recipe | Task-normalized score | Query hits |
| --- | ---: | ---: |
| Original eager control | 23.6111% | 4/20 |
| Deterministic eager repair | 23.6111% | 4/20 |
| Deterministic compiled repair | 20.8333% | 3/20 |

The first pair also differs in cohort grouping and retention, so it is not
an isolated determinism ablation. The last pair changes compilation while
retaining deterministic TTT. Its one-query difference cannot be attributed
to enabling determinism. The compiled repair was 35.84% faster and is the
version now independently confirmed to score 15.69 on Kaggle.

The earlier frozen-data repeat diagnosis also showed that the historical
nondeterministic 8/50 observation could replay at 3/50 despite matching
weights, tensors, settings, and seeds. The deterministic control produced
6/50. This does not support a systematic accuracy advantage from disabling
determinism. See
`drm/DenoisingRecursionModels/docs/w1280_holdout30_repeat_diagnosis_20260820.md`.

PyTorch's [2.8 reproducibility documentation](https://docs.pytorch.org/docs/2.8/notes/randomness.html)
describes repeatable algorithms and seeded random sequences, with possible
runtime cost. Its [SDPA documentation](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)
also notes that different attention kernels can give different floating-point
results. Changed training trajectories can improve or worsen individual
outcomes; the evidence here does not establish a systematic score penalty.

## Decision

Retain AIRV128 and deterministic Flash for the successful standalone baseline.
AIRV8 is a credible inference-time saving, especially for time-constrained
ensembles, but prior matched evidence does not establish a higher score.
Any future test of the current compiled recipe should change AIRV count
alone while retaining the same adapted weights, grouping, seeds and batches.
This review launched no GPU experiment and changed no published notebook.
