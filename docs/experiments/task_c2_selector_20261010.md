# Task C2: learned slot selector, 2026-10-10 (US Central)

**Complete. NO-GO for replacing the notebook's direct-first rule with this
selector.** On archived eval120 chain + second-guess pools, with measured
NVARC-93k candidates where available, nested task CV gives **72.5/172** expected
pass@2 solves versus **74/172** for direct-first. Difference: **−1.5 solves /
−0.872 percentage points**, paired task-bootstrap 95% CI **[−6.000, +2.966]
solves / [−3.488, +1.724] percentage points**. All three outer split seeds give
the same primary pass@2 count. Keep direct-first; the exported selector is a
research artifact. This is a retrospective result, not a hidden Kaggle score.

## Scope and gate

CPU-only selection of already saved answers. Gold supplies supervised labels
and held-out scoring only, after all inference features have been computed.
Task IDs are grouping/reporting keys, never inference features.

The pre-results gate was committed with the implementation in `02278b9f`:
positive paired task-bootstrap 95% lower bound on pass@2, consistent direction
across three outer split seeds, and representative measured NVARC candidates.
The gain fails the first gate. The NVARC evidence also covers only **30 tasks /
50 outputs**, using **NVARC-93k t16**, whereas production uses original4B. We
cannot estimate original4B's full-eval120 or hidden Kaggle gain from these
artifacts. No notebook change or push was made in C2.

Permuting exactly two distinct candidates preserves pass@2. Improvements
require choosing a better pair from a larger pool. The scorer exposes
`policy="order"` (preserve the baseline pair) and `policy="rank"` (select a
pair from the entire available pool).

## Frozen data and provenance

Artifacts: `/media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/`.
Read-only GH200 capture started **2026-10-10 21:19:46 CDT**. The snapshot saves
records, submissions, compact completion trace summaries, source-file hashes
and ordered trace-inventory hashes: **15 runs / 1,985 trace summaries**.
Neither full chat messages nor gold were transferred in the SSH snapshot.

| Run basename under `/lambda/nfs/east-3/arc2026-drm/runs/` | Records | Tasks with records | Traces |
|---|---:|---:|---:|
| `direct_xhigh_a1_eval120_memhole_w16k_k8k_gh200_20261008` | 172 | 120 | 167 |
| `direct_xhigh_a1_eval120_memhole_w32k_k0_gh200_20261009` | 172 | 120 | 167 |
| `direct_xhigh_a1_eval120_memhole_w40k_k0_gh200_20261009` | 164 | 116 | 159 |
| `direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008` | 172 | 120 | 167 |
| `direct_xhigh_a1_eval120_vllm030_triton_full_gh200_20261008` | 89 | 64 | 89 |
| `direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008` | 172 | 120 | 167 |
| `direct_xhigh_uncapped_a1_chain3_temp06_eval120_gh200_20261010` | 172 | 120 | 167 |
| `direct_xhigh_uncapped_a1_chain3_twoanswers_eval120_gh200_20261009` | 170 | 119 | 167 |
| `direct_xhigh_uncapped_a2_concise_eval120_modelsampling_gh200_20261007` | 172 | 120 | 167 |
| `direct_xhigh_uncapped_a2_eval90_modelsampling_gh200_20261007` | 244 | 90 | 234 |
| `direct_xhigh_uncapped_a2_eval90_traces_gh200_20261006` | 244 | 90 | 234 |
| `direct_xhigh_uncapped_a2_gh200_20261004` | 100 | 30 | 0 |
| `direct_xhigh_uncapped_a2_modelsampling_gh200_20261006` | 100 | 30 | 100 |
| `second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008` | 167 | 116 | 0 |
| `second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009` | 167 | 116 | 0 |

The NVARC submission and KGMon receipt are
`nvarc_ttt_r11/nvarc93k_t16_holdout30/{submission.json,nvarc_kgmon_admission.json}`.
KGMon is attached only to the exact `baseline_grid` in its top1 receipt,
including an agreeing direct grid after deduplication. It is not copied to
an unscored top2 grid or a disagreeing direct grid. PoE GPU scoring was not
rerun: the existing study documents self-generation bias in mixed pools.

Excluded: `direct_xhigh_a1_eval120_nvfp4_rftr32_mtp_gh200_20261007` and
`direct_xhigh_a1_eval120_nvfp4_rftr32lr1e4_mtp_gh200_20261007`, whose generators
were trained on evaluation traces. Selector CV cannot undo generator leakage.
`direct_xhigh_a1_eval120_vllm030_triton_fp8kv_gh200_20261011` had no records at
capture. Privileged cell-feedback runs are not included.

| Frozen input/output | SHA256 |
|---|---|
| `snapshot.json` | `e7910fc3c77540f4c76c205b92bbaf8fa64b32c9e1c0a6fe97d87382db366a5b` |
| `dataset.json` | `3a929c767a68b2ca4d2e36e33c0811a4440d8a2ec4369ace8158752951c80c12` |
| `data/arc-agi-2_evaluation_challenges.json` | `e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8` |
| `data/arc-agi-2_evaluation_solutions.json` | `84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1` |
| `cv/model.json` | `ad1bcd33ec89d5b76d0ada9edd9e2a0c0ae42f166e7ce15e0674446446ab1abc` |
| `cv/metrics.json` | `965c6de606e756c684f3e8fe59aaa73e4839495ef66f5ed3f76303182c212cb6` |

The snapshot contains every per-source record/submission hash and trace
inventory hash. `cv/metrics.json` retains fold membership, all inner scores
and unrounded metrics. `cv/oof_*.json` retains all out-of-fold predictions.
Model weights, snapshots and run outputs remain outside Git.

## Candidate pools and features

Mixed dataset: **2,236 pools, 120 tasks, 3,829 distinct candidates, 852
available correct candidates, 43 features**. Raw source occurrences before
deduplication: **2,305 direct, 428 follow-up, 1,274 NVARC**. The direct-only
control has the same **2,236 pools / 120 tasks**, with **2,653 candidates**.

Each pool is one task/output in one run. Second-guess replay seeds are
separate scenarios with the same frozen first answer; they are never combined
as extra attempts. The disjoint holdout30/eval90 model-sampling panels form
one independent-draw eval120 reference. Names saying `a2` do not manufacture
a second candidate: the concise run actually has only attempt-1 records.
Missing outputs stay in the panel denominator, including incomplete W40k and
Triton-full runs. Independent direct answers retain their saved order;
conversational and inline alternative answers use the follow-up source.
Baseline: first two distinct valid grids in **direct → follow-up → NVARC**
order. Both methods discard malformed/out-of-range grids and empty
placeholders without gold. Valid ARC grids have dimensions **1–30** and
integer colours **0–9**.

Features: completion length/presence, cap hit/presence/fraction, finish reason,
reasoning length, completion content length, check/revision/alternative/
uncertainty/conclusion marker rates, generator source and source-length
interactions, candidate/source agreement, NVARC rank, candidate dimensions,
training-output shape consistency and observed input/output scale, input and
training grid sizes, pool size, baseline first-rank, DeepConf
mean/tail/bottom10/lowest-group summaries and presence, signed-log KGMon and
presence. No run name, timing, correctness or test-output value is used.

Deduplicated feature rows: **2,301** have traces, **196** have DeepConf,
**637** have bound KGMon and **94** have direct/NVARC agreement.
First/follow-up agreement is **0**: replay prompts demand different answers.
The feature is implemented, but these data cannot measure its value.
Follow-up reasoning was not saved; lexical markers are missing, while record
reasoning length is available. Missing channels have presence indicators.
Old replay records lack `max_tokens`; use `finish=length` for cap hit without
inventing a cap fraction. Trace features use only the current completion,
not earlier turns in the conversation.

## Task-level validation

Regularized logistic correctness predictor, **NumPy 1.26.4** for training,
standard-library-only inference. Every task's outputs, generators and replay
seeds share an outer fold. **5 outer folds**, each **24 held-out / 96 training
tasks**; **3 inner task folds** choose L2 from **0.001, 0.01, 0.1** by
task-macro top2 utility, then weighted log loss. Standardization uses training
rows only; standardized values are clipped at **±8**. No outer label chooses
regularization or features. Tasks receive equal fitting weight, divided among
their scenarios and candidates. The full model is primary; ablations are
diagnostic, not a way to select a winner on the outer labels.

Outer seeds **20261010, 20261011, 20261012**. Per-fold L2 choices:
**[0.001, 0.001, 0.01, 0.1, 0.01]**,
**[0.001, 0.1, 0.01, 0.1, 0.1]**,
**[0.1, 0.001, 0.001, 0.001, 0.01]**, respectively. Final full-data research
export chooses **0.001** by inner task CV. Its fitted predictions are never
reported as CV.

Precision = correct selected candidates / occupied slots. Recall = correct
selected candidates / all available correct distinct candidates. Each output
has at most one correct distinct candidate. Pass@k = solved outputs / all
panel outputs, including missing answers. Task-macro pass@2 averages outputs
within tasks, then tasks equally. Probability-threshold classification is
reported separately. This avoids confusing slot precision, output solve rate
and the older train-pair commit-gate precision.

Intervals use **10,000 paired task bootstraps**, keeping all outputs and both
replay seeds together. They condition on fitted OOF predictions; alternate
outer splits separately check sensitivity to the training split.

## Primary results: eval120 chain + second guess

**344 output-pools = 172 outputs × 2 replay seeds**, **769 candidates**, **156
available correct**, **324 occupied first slots / 606 occupied top2 slots**.
**89** pools have more than two candidates. Expected solves divide total hits
by the two replay seeds; they do not combine seeds into extra attempts.

| Metric | Direct-first | Full selector, OOF |
|---|---:|---:|
| Correct first slots | 130 | 128 |
| First-slot precision | 130/324 = 40.12% | 128/324 = 39.51% |
| First-slot recall | 130/156 = 83.33% | 128/156 = 82.05% |
| Pass@1 | 130/344 = 37.79% | 128/344 = 37.21% |
| Correct top2 slots / solved output-pools | 148 | 145 |
| Top2 precision | 148/606 = 24.42% | 145/606 = 23.93% |
| Top2 recall | 148/156 = 94.87% | 145/156 = 92.95% |
| Pass@2 | 148/344 = 43.02% | 145/344 = 42.15% |
| Task-macro pass@2 | 44.79% | 44.03% |
| Expected solves per eval120 panel | 74/172 | 72.5/172 |

**4 recovered misses / 7 lost solves**. First grid changed in **19** pools,
with **0** newly correct first grids and **2** lost correct first grids.
Candidate AUC **0.8308**, Brier **0.1124**. At probability ≥0.5: **TP 58, FP
27, FN 98, TN 586**, precision **68.24%**, recall **37.18%**. This threshold
does not discard answers from the two submission slots.

| Replay | Direct-first pass@2 | Selector pass@2 | Oracle |
|---|---:|---:|---:|
| `alt16k`, seed 1000 | 76/172 | 74/172 | 80/172 |
| `alt16k_seed2000` | 72/172 | 71/172 | 76/172 |
| Mean | 74/172 | 72.5/172 | 78/172 |

All primary top2 changes occur on the measured NVARC subset: **100 pools = 50
outputs × 2 seeds**, **43 → 40** solves, precision **21.5% → 20.0%**, recall
**43/51 = 84.31% → 40/51 = 78.43%**. The other **244 pools = 122 outputs × 2
seeds** remain **105 → 105**. The ranker substitutes incorrect NVARC answers
for rare correct second guesses. Lost answers: `247ef758/1`, `9385bd28/0`,
`dd6b8c4b/0` in both seeds, and `62593bfd/1` in seed 1000. Recovered NVARC
answers: `78332cb0/1`, `b6f77b65/1` in both seeds. These are post-evaluation
diagnostics, not added inference rules.

## Sensitivity and controls

| Model / outer seed | Primary top1 | Primary top2 | Δ solves per 172 | Independent reference top2 |
|---|---:|---:|---:|---:|
| Direct-first | 130/344 | 148/344 | baseline | 79/172 |
| Full / 20261010 | 128/344 | 145/344 | −1.5 | 80/172 |
| Full / 20261011 | 130/344 | 145/344 | −1.5 | 79/172 |
| Full / 20261012 | 130/344 | 145/344 | −1.5 | 79/172 |
| Length + source + cap / 20261010 | 130/344 | 145/344 | −1.5 | 78/172 |
| No lexical markers / 20261010 | 128/344 | 145/344 | −1.5 | 80/172 |
| No DeepConf or KGMon / 20261010 | 130/344 | 145/344 | −1.5 | 79/172 |

Primary AUC: length **0.7854**, no markers **0.8238**, no confidence **0.8323**;
full **0.8308 / 0.8319 / 0.8411** across seeds. Neither channel fixes pair
selection on the production-like second-guess panel.

Removing NVARC and retraining: **144/344 = 41.86%** pass@2 for both methods,
**72/172** expected solves, **Δ=0**, CI **[0,0]**. First-slot precision
**128/322 = 39.75% → 129/322 = 40.06%**, recall **128/144 = 88.89% → 129/144 =
89.58%**. Top2 precision **144/588 = 24.49%**, recall **100%**; AUC **0.8264**.
Ordering a fixed first/follow-up pair gives no pass@2 value.

Independent two-draw eval120 reference: **358 candidates / 82 available
correct / 165 first slots / 287 top2 slots**. First-slot precision/recall:
baseline **62/165 = 37.58%, 62/82 = 75.61%**, selector **66/165 = 40.00%,
66/82 = 80.49%**. Top2 precision/recall: baseline **79/287 = 27.53%, 79/82 =
96.34%**, selector **80/287 = 27.87%, 80/82 = 97.56%**. Primary split's
**+1/172 = +0.581 percentage points**, CI **[0,+1.775] percentage points**,
disappears in the other splits. It does not outweigh the second-guess result.

Across all **2,236** historical pools: top1 **724 → 730**, top2 **819 → 817**,
**9 wins / 11 losses**. First-slot precision **35.61% → 35.91%**, recall
**84.98% → 85.68%**; top2 precision **26.24% → 26.18%**, recall **96.13% →
95.89%**; pass@2 **36.63% → 36.54%**, task-macro **37.98% → 37.94%**. AUC
**0.8291**, Brier **0.1261**. Probability ≥0.5: **TP 370, FP 199, FN 482, TN
2778**, precision **65.03%**, recall **43.43%**. These are repeated historical
scenarios, not extra independent tasks.

All scenario counts, primary outer split, with measured NVARC where available:

| Scenario (abbreviations from inventory) | Outputs | Baseline top1 | OOF top1 | Baseline top2 | OOF top2 | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| W16k/K8k | 172 | 57 | 57 | 61 | 60 | 63 |
| W32k/K0 | 172 | 48 | 47 | 54 | 54 | 55 |
| W40k/K0, partial | 172 | 57 | 56 | 60 | 60 | 62 |
| v0.30 default full | 172 | 61 | 62 | 65 | 65 | 67 |
| v0.30 Triton full, partial | 172 | 42 | 42 | 45 | 45 | 45 |
| chain3 model sampling | 172 | 65 | 65 | 69 | 69 | 71 |
| chain3 temperature 0.6 | 172 | 52 | 51 | 55 | 55 | 57 |
| chain3 two answers | 172 | 47 | 47 | 50 | 52 | 57 |
| concise, saved attempt1 only | 172 | 54 | 52 | 56 | 56 | 58 |
| eval90 traces | 122 | 33 | 38 | 52 | 52 | 52 |
| holdout30 uncapped 10-04 | 50 | 16 | 19 | 25 | 24 | 27 |
| independent eval120 reference | 172 | 62 | 66 | 79 | 80 | 82 |
| second guess seed 1000 | 172 | 65 | 64 | 76 | 74 | 80 |
| second guess seed 2000 | 172 | 65 | 64 | 72 | 71 | 76 |

## Delivery and verification

`scripts/selector/`: read-only collection, dataset building, NumPy training,
standalone scoring, artifact audit, usage docs and semantic tests.
`score.select(model, candidates, train_pairs, test_input)` returns submission
slots and a receipt. Bad/missing models fall back to direct-first. Duplicate
grids retain agreement features but occupy one slot. Inference needs no
sklearn, NumPy, torch, solutions, API or GPU.

**11 semantic tests passed**: label exclusion, prior-message exclusion,
agreement deduplication, order-only conservation, missing/bad-model fallback,
grid validity, missing-channel presence, export parity, task-shared folds,
replay separation and KGMon binding. Independent audit checked **6 CV runs ×
2,236 pools**, unique held-out membership of all **120 tasks**, all counts and
selection indices, and top2 invariance with at most two candidates.
Export-vs-NumPy maximum probability error: **3.886e−16** across **3,829**
candidates. `python3 -S` scored all **3,829** without NumPy/sklearn imports.
The separate direct-only audit passed for **1 CV run / 2,236 pools / 2,653
candidates**, maximum probability error **3.331e−16**. An independent pairwise
AUC calculation using `scripts/deepconf_analyze.py` reproduced the primary
AUC **0.830771322206885**. Whitespace validation passed.

Model JSON **4,405 bytes**. Precomputed-feature scoring: **0.0822 seconds /
21.47 microseconds per candidate** locally, excluding trace reading/markers.
Training/CV: **5.497 seconds** mixed, **0.885 seconds** direct-only, one BLAS
CPU thread. Predictive value, rather than runtime, blocks deployment.

## Exact experiment and verification commands

Run from `/home/jcole75/arc2026`, branch `dev`. Storage was verified mounted
(`/dev/sdb2`, `fuseblk`). Collection reads the existing GH200; all computation
is on CPUs.

```bash
findmnt -T /media/jcole75/8T -o TARGET,SOURCE,FSTYPE
python3 scripts/selector/collect.py --ssh ubuntu@192.222.56.189 --root /lambda/nfs/east-3/arc2026-drm/runs --out /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/snapshot.json
python3 scripts/selector/build_dataset.py --snapshot /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/snapshot.json --challenges data/arc-agi-2_evaluation_challenges.json --solutions data/arc-agi-2_evaluation_solutions.json --out /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/dataset.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/selector/train.py --dataset /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/dataset.json --out /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/cv --folds 5 --inner-folds 3 --seeds 20261010 20261011 20261012 --variants full length no_markers no_confidence
python3 scripts/selector/build_dataset.py --snapshot /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/snapshot.json --challenges data/arc-agi-2_evaluation_challenges.json --solutions data/arc-agi-2_evaluation_solutions.json --out /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/dataset_direct_only.json --no-nvarc
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/selector/train.py --dataset /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/dataset_direct_only.json --out /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/cv_direct_only --folds 5 --inner-folds 3 --seeds 20261010 --variants full
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest discover -s scripts/selector -p 'test_selector.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/selector/audit.py --dataset /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/dataset.json --cv /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/cv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/selector/audit.py --dataset /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/dataset_direct_only.json --cv /media/jcole75/8T/arc2026-runs/task_c2_selector_20261010/cv_direct_only
git diff --check -- scripts/selector docs/experiments/task_c2_selector_20261010.md
python3 -S - <<'PY'
import json, sys
sys.path.insert(0, 'scripts/selector')
from score import load_model, predict_features
p = '/media/jcole75/8T/arc2026-runs/task_c2_selector_20261010'
m = load_model(p + '/cv/model.json')
d = json.load(open(p + '/dataset.json'))
features = [r for pool in d['pools'] for r in pool['features']]
q = predict_features(m, features)
assert len(q) == 3829 and all(0 <= v <= 1 for v in q)
assert 'numpy' not in sys.modules and 'sklearn' not in sys.modules
print('STDLIB_ONLY_INFERENCE_OK', len(q))
PY
python3 - <<'PY'
import json, sys
sys.path.insert(0, 'scripts')
from deepconf_analyze import auc
p = '/media/jcole75/8T/arc2026-runs/task_c2_selector_20261010'
d = json.load(open(p + '/dataset.json'))
r = json.load(open(p + '/cv/oof_full_20261010.json'))
m = json.load(open(p + '/cv/metrics.json'))
positive, negative = [], []
for pool, row in zip(d['pools'], r):
    if pool['family'] == 'second_guess':
        for y, q in zip(pool['labels'], row['scores']):
            (positive if y else negative).append(q)
value = auc(positive, negative)
assert abs(value - m['runs'][0]['metrics']['eval120_second_guess']['candidate_auc']) < 1e-12
print('INDEPENDENT_PAIRWISE_AUC_OK', value)
PY
```

Every table derives from the named saved metrics and OOF files, not regenerated
answers. Unrounded values and per-fold inner scores remain in the artifact.

No new cloud instance, paid API, GPU job, Kaggle push or submission was used.
No protected `arc3-*` path or reservation was touched; no GPU lock or schedule
mutation was needed. No credentials were copied. Unrelated working-tree
changes were left alone. Reopening selection needs a representative frozen
original4B mixed pool and stronger task-disjoint evidence; generating that
pool is outside this completed CPU-only task. This no-go applies to the
evaluated regularized logistic selector, not to every possible learned judge.
