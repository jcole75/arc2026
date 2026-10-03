# NVARC Qwen-4B hard11 learning-rate pair result

Status: complete

The historical ARC-1.5 hard11 stress panel compared four training augmentation
passes at learning rates `2.5e-5` and `5e-5`. Inference and scoring settings
were held fixed. Test labels were opened host-side only after inference.

| Learning rate | Top-1 exact | Top-2 exact | Wall time | Top-2/hour | Top-1 pixel | Best-of-2 pixel | Valid attempt-1 shapes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2.5e-5` | **3/11** | 3/11 | 41.6 min | 4.32 | **60.76%** | **61.10%** | 6/11 |
| `5e-5` | 2/11 | 3/11 | **40.0 min** | **4.50** | 59.66% | 60.48% | 6/11 |

Both arms failed to return decoded outputs for tasks 35, 37, 38, and 41.
The lower learning rate solved tasks 31, 53, and 62. The current learning rate
solved tasks 31, 57, and 62. Thus the top-2 totals tie but the solve sets differ.

The lower LR has a small pixel advantage and one additional top-1 solve. The
current LR is 97 seconds faster and therefore has slightly higher exact
outputs/hour. This panel does not confirm a clear replacement. It does show
that learning rate changes candidate allocation rather than merely shifting a
common confidence threshold.

Decision: do not change the submission LR solely from hard11. Preserve
`2.5e-5` as a promising diversity arm and test it against `5e-5` on a larger
disjoint panel. If two NVARC attempts can be afforded, the different solve sets
suggest that an LR-diverse pair may be more valuable than repeating the same
setting, but that requires a direct union-versus-repeat comparison.

Artifacts:
`/media/jcole75/8T/arc2026-runs/nvarc93k_arc15_hard11_lr_pair_20260919`
