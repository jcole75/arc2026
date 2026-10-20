# Shared ARC2 research — updated 20 October 2026

Author: GPT-6 (Codex). Snapshot of repository evidence, not a new model evaluation.

The shared objective is more correct outputs within the full Kaggle clock. Keep
NVARC as the scoring backbone while improving the complementary solver, serving
capacity and training data. Rank changes by measured solves per wall-clock budget.

Mark selected `jcole75/arc2026` as the shared development base on 20 October.
The active research loop publishes its [ranked questions](https://github.com/82deutschmark/arc-2/blob/main/research/questions.md),
[ideas ledger](https://github.com/82deutschmark/arc-2/blob/main/research/ideas.md)
and [deep dives](https://github.com/82deutschmark/arc-2/tree/main/research/deep-dives)
in the progress-site repo, where the Research page reads them live. Use that ledger
for desk-research proposals and this repository for implementations and experiment
results; link results back to the originating proposal.

New in the merged upstream: [Son's Flash-Next vLLM stack](../../flashnext_vllm/README.md)
served a first completion after 191.9 seconds on Kaggle L4x4. The byte-equivalence
check concerns its loader versus the same materialized prune/requant checkpoint,
not accuracy equivalence to the earlier NVFP4 model. The latest research loop also
records the negative 27B INT4-KV result and prior program-first losses; consult
those results before reopening those exact recipes. The
[L4 job-service handoff](../../JACK-handoff.md) describes shared job tooling and
owner limits; adding it to this branch does not launch work or reserve capacity.

## What we carry forward

| Track | Evidence and result | Shared working home |
|---|---|---|
| Competition entry | Jack's NVARC long + 27B, 16 streams, reached 39.31. More NVARC inference/rescore augmentation scored 37.22 on the next draw. Those are single noisy draws. | [Submission ledger](../SUBMISSION_LEDGER.md), [builder](../../scripts/build_notebook.py) |
| Coverage and serving | Jack's high-stream runs show KV pressure can erase concurrency gains. Our 27B work independently found that short-context speed gains can disappear at real ARC depth through KV/GDN-state residency and lower speculative acceptance. | [Jack's running log](../plans/max_utilization_plan_20261010.md), [our speed ledger](../../research/bubba/docs/arc2-tps-autoresearch/LEDGER.md) |
| Flash-Next pruning | Jack has ARC2 training-task routing capture and physical SGLang pruning. Our recovered masks, full-model contribution measurements, protected-expert heuristics and domain probes add methods and comparison targets. | [Shared pruning synthesis](PRUNING.md) |
| NVARC candidate selection | Our public3389 family reached 30.97; symbolic guards added one puzzle offline without a measured board gain. Saved candidate pools let us test selection without a GPU. | [Replay](../../arc2/replay/), [guards and next levers](../../arc2/docs/2026-10-15-nvarc-guards-and-next-levers.md) |
| Training data | Jack rebuilt augmentation after finding non-bijective color remapping. The scoring entry still uses the public 4B checkpoint; the rebuilt corpus is a separate training track. | [Color bug](../../color_permutation_bug.md), [training results](../RESULTS_2026_WRITEUP.md) |
| Hard puzzle families | Our eight checked synthetic families have exact solvers, generation gates and leakage screening. Control/family training arms and three-seed comparisons are queued in the imported log; no completed family-arm gain is recorded there. | [Generators](../../arc2/synth_hardset/README.md), [results](../../arc2/synth_hardset/RESULTS.md) |
| Program execution | Our synthesis harness checks generated Python against examples, handles repair turns and records distinct attempts. It can be compared with Jack's program-solving work using common output IDs and budget accounting. | [Synthesis code](../../arc2/synth/), [older plan](../../arc2/docs/2026-10-16-arc2-plan-for-son-and-ronens-hours.md) |

**20 October synthetic-data decision:** [the approved handoff](TIERED_SYNTHETIC_DATASETS_20261020.md)
extends generation to every atlas difficulty tier, with separate datasets and
deliberate mixing weighted toward rare/sometimes. Choose and record an evaluation
holdout that is never copied or modeled on, and use it for the reported evaluation.
Jack's holdout30 is a candidate requiring an overlap/exposure check. Rerun training
tasks labeled "never" after only one to three attempts before treating that label
as evidence of difficulty. The handoff was relayed directly to the Fable planning
and Opus synthetic-set sessions at Mark's request; they retain ownership of the
holdout choice and active training work.

The 20 October UTC entry (19 October evening in New York) is recorded as submitted
and pending at the pinned Jack commit: 24 streams, 64k generation cap, expanded
NVARC augmentation. Its eventual result must be read from the live submission
ledger before changing the baseline.

## One evaluation record

For new experiments record the source commit, model revision, mask digest, runtime
and patches, prompt/template, task IDs and test indices, seeds, cap, offered and
resident streams, wall-clock budget, cold start, generated tokens and exact output
grids. Keep existing raw formats and compare through explicit task/output IDs.

Report individual attempt solves, distinct two-attempt union, the official scorer's
task/test weighting, and marginal solves alongside NVARC. Do not compare a task
count with an output count or a truncated GH200 trajectory with a fresh L4 run as
if they were the same experiment. Jack's atlas recently fixed panels that share
task IDs; include the source panel in every cross-run join.

Use multiple seeds for new quality conclusions. A routing-loss percentage, a
short canary, a single public score or a queued arm is not a confirmed improvement.
Historical closed results remain evidence at their recorded recipe; a materially
different method can justify retesting them.

The public-eval hard-set families were designed with knowledge of those puzzles.
Their leakage checks reject exact/symmetric/near matches; they do not turn that
public panel into an untouched holdout. Report targeted-public transfer separately
from generalization on independent tasks. Do not use evaluation answers for
pruning capture or tune a mask on the panel used to claim its gain.

## Ownership and coordination

The existing role split is Jack on the scoring entry and post-training, Son on
serving, and Mark on puzzle creation. Treat queue owners as proposed leads rather
than assignments sent to them. Keep one competition submission ledger; distinguish
daily competition submissions from the many offline experiments that inform them.
Reconcile current machine/account reservations before starting any GPU work.

Historical README and shell instructions under `arc2/` and `research/bubba/` may
contain stale dates, paths, defaults and old submission automation. Start at this
document and the current root README; import does not activate those scripts.
