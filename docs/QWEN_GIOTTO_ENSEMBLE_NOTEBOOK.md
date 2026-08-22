# NVARC Qwen4B + Giotto LongT5 Kaggle ensemble

The generated notebook is
`notebooks/arc2026-qwen4b-giotto-ensemble-kaggle.ipynb`. It runs the two
families sequentially through the shared internal pipeline on an L4x4 runtime.
Both models receive the same expanded test-item keys, including every test item
from challenges with multiple queries.

## Selection policy

NVARC Qwen4B is the primary model. The deployable, label-free
`qwen_giotto_agreement` policy places the best Qwen candidate in `attempt_1`.
For `attempt_2`, it promotes the best distinct Giotto candidate only when that
exact grid is independently present in Qwen's candidate pool. Otherwise it
keeps Qwen's second-ranked distinct grid. Giotto is the fallback when Qwen does
not return a second valid grid. Promotion is restricted to Qwen's top eight
candidates and requires Giotto occurrence count of at least five; the latter
uses the existing conservative failure flag where counts of four or less were
observed to reject only Giotto failures in the saved diagnostics.

This agreement-gated policy is preferable to pooling raw votes. NVARC and
Giotto generate different numbers and kinds of candidates, so unnormalized
vote counts would mostly measure candidate-pool size. It is also safer than
always assigning one slot per source: saved hard100 results show Qwen at
`78/100` top2 (`79/100` with Qwen-only consensus), Giotto at `64/100`, and the
naive Qwen-attempt1/Giotto-attempt2 pairing at `78/100` with one gain and one
loss versus Qwen top2. Cross-source exact agreement lets Giotto rerank Qwen's
pool without blindly discarding Qwen's stronger second choice.

Visible solutions are used only after the submission is ranked, for reporting.
When `KAGGLE_IS_COMPETITION_RERUN=true`, solution-path discovery is disabled.

## Runtime profile

- NVARC: global task scope, four-GPU external worker pool, train augs 4, eval
  augs 2, LoRA rank 64 / alpha 128, LR `1e-4`.
- Giotto: four task-sharded workers, full fine-tuning, two epochs, support cap
  1, 12 views, beam 5, D4 likelihood scoring over 12 candidates.
- Runtime: proportional guarded budgets with weights `0.55,0.45`. NVARC runs
  first; Giotto receives its share of the time actually remaining.
- Coverage: NVARC confidence filtering is disabled in this notebook so model 2
  still processes every item. This is essential for a true cross-model
  ensemble rather than conditional compute routing.

In editor/public mode the notebook samples four challenges by default. The
competition rerun forces `TEST_MODE=false`, loads the full hidden challenge
file, and never uses the editor task limit.

## Build and package

Regenerate the checked-in notebook:

```bash
.venv/bin/python scripts/create_qwen_giotto_ensemble_notebook.py
```

The private push helper is configured with the code dataset, both offline NVARC
wheelhouses, the Giotto model dataset, the Qwen Kaggle model, and `NvidiaL4`:

```bash
.venv/bin/python scripts/push_qwen_giotto_ensemble_kernel.py
```

The helper uploads a kernel version but does not submit it to the competition.
