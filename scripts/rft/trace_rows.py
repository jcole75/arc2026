"""CPU-only row validation and task-disjoint splits for trace LoRA training."""
import json
import math
from pathlib import Path


def read_rows(path, max_len, reject_truncation=False):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids, mask = row["input_ids"], row["loss_mask"]
        if (len(ids) != len(mask) or len(ids) < 2
                or any(type(x) is not int or x < 0 for x in ids)
                or any(type(x) is not int or x not in (0, 1) for x in mask)):
            raise ValueError("Invalid input_ids/loss_mask row")
        if len(ids) > max_len and reject_truncation:
            raise ValueError("Row exceeds --max-len; refusing to remove target premises or answer")
        row["input_ids"], row["loss_mask"] = ids[:max_len], mask[:max_len]
        if not sum(row["loss_mask"][1:]):
            raise ValueError("Row has no supervised next-token positions")
        rows.append(row)
    if not rows:
        raise ValueError("Empty row file")
    return rows


def task_key(row):
    key = row.get("parent_task") or row.get("task")
    if not isinstance(key, str) or not key:
        raise ValueError("Task-disjoint validation requires task/parent_task metadata on every row")
    return key


def check_disjoint(train, validation):
    overlap = {task_key(r) for r in train} & {task_key(r) for r in validation}
    if overlap:
        raise ValueError("Training/validation task overlap: " + ", ".join(sorted(overlap)))


def no_eval_gain(baseline, best, minimum):
    return not (math.isfinite(baseline) and math.isfinite(best)) or baseline - best < minimum
