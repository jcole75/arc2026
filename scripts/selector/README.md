# Task C2: learned ARC slot selection

`score.py` is standalone Python standard library code. It can be copied into a
Kaggle cell without NumPy, sklearn, torch, network access, or solutions. Training
uses NumPy only. Model JSON, snapshots and metrics belong outside Git.

The dated decision and exact commands are in
[`docs/experiments/task_c2_selector_20261010.md`](../../docs/experiments/task_c2_selector_20261010.md).
The exported model is a research artifact; consult the report before deploying.

```python
from scripts.selector.score import load_model, select

model = load_model("/kaggle/input/your-selector/model.json")
candidates = [
    {"grid": first_grid, "source": "direct", "record": first_record,
     "trace": {"reasoning": first_reasoning, "content": first_content}},
    {"grid": second_grid, "source": "followup", "record": second_record},
    {"grid": nvarc_grid, "source": "nvarc", "rank": 1, "kgmon": nvarc_score},
]
slots, receipt = select(model, candidates, task["train"], task["test"][j]["input"])
submission[task_id][j] = slots
```

Include **all** available candidates at once. Independently sampled direct
answers both use `source="direct"`; a conversational second guess uses
`source="followup"`. Source order is stable. Supply KGMon only for the exact
candidate it scored. Do not attach top1's KGMon to top2 or a disagreeing direct
answer. Missing confidence, trace and KGMon have explicit presence features.
Keep the completion reasoning and content until scoring if using marker
features; earlier messages are ignored. `trace_summary` can replace `trace` to
avoid retaining long strings, using `score.trace_summary` on that completion.

`policy="rank"` selects the highest-scoring two distinct grids from the pool.
`policy="order"` scores and swaps only the existing direct-first pair, which
cannot change pass@2. Invalid or absent models fall back to direct-first and
return a reason in the receipt. The scorer treats a well-formed `[[0]]` as a real
candidate; callers must omit their empty-slot placeholders.

Offline workflow:

1. `collect.py`: read-only SSH snapshot of explicitly selected saved runs and
   compact trace summaries. No generation, GPU job, credential transfer or
   remote write. Excludes generators fine-tuned on evaluation traces.
2. `build_dataset.py`: one pool per output/run; one scenario per replay seed.
   Features are computed before labels are attached. NVARC's saved receipt is
   joined only to its bound grid. `--no-nvarc` produces a direct-only control.
3. `train.py`: 5 outer task folds, 3 inner task folds, task-balanced fitting,
   train-fold-only standardization, and inner regularization selection. Saves
   out-of-fold predictions, metrics, fold receipts and a full-data model JSON.
   Additional fold seeds test sensitivity; ablations use the first split.
4. `python3 -m unittest discover -s scripts/selector -p 'test_selector.py' -v`
   verifies leakage boundaries, deduplication and scorer parity.
5. `audit.py --dataset DATASET --cv CV_DIR` independently checks saved fold
   membership, ranking counts, pair conservation and stdlib/NumPy parity.

Precision is correct selected candidate slots divided by occupied slots;
recall is correct selected candidates divided by all available correct distinct
candidates. Also report output pass@1/pass@2, task-macro pass@2, threshold-0.5
classification, AUC and paired task-bootstrap intervals. The bootstrap resamples
tasks with all their outputs and replay seeds together. It conditions on the
fitted CV procedure; alternate fold seeds are a separate sensitivity check.
