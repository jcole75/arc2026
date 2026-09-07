#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_confirm8_local3090_20260901
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json

[[ -d "$root" ]]
[[ ! -e "$root/SHA256SUMS" ]]
[[ ! -e "$root/CANONICAL_DEFAULT_DEPLOYABLE" ]]

/usr/bin/python3 - "$root" "$challenge" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
challenges = json.loads(Path(sys.argv[2]).read_text())
summary = json.loads((root / "summary.json").read_text())
submission = json.loads((root / "submission.json").read_text())
tasks = summary["task_ids"]
expected = sorted(
    f"{task_id}_{query_index}"
    for task_id in tasks
    for query_index in range(len(challenges[task_id]["test"]))
)
decoded = sorted(summary["decoded_result_keys"])
selected = sorted(summary["result_keys"])
assert summary["runtime_errors"] == []
assert summary["expected_result_keys"] == expected
assert decoded == selected
assert set(decoded) < set(expected)
assert summary["train_aug_count"] == 32
missing = sorted(set(expected) - set(decoded))
for key in missing:
    task_id, query_index = key.rsplit("_", 1)
    assert submission[task_id][int(query_index)] == {
        "attempt_1": [[0]],
        "attempt_2": [[0]],
    }
losses = [
    float(value)
    for value in re.findall(r"training_loss=([^, )]+)", (root / "run.log").read_text())
]
assert len(losses) == len(tasks), losses
assert all(math.isfinite(value) for value in losses)
receipt = {
    "status": "canonical_default_deployable",
    "run_valid": False,
    "reason": "generation completed without runtime errors; exact notebook [[0]] placeholders cover undecoded keys",
    "task_ids": tasks,
    "expected_query_count": len(expected),
    "decoded_query_count": len(decoded),
    "missing_query_keys": missing,
    "train_aug_count": summary["train_aug_count"],
    "training_losses": losses,
    "submission_sha256": hashlib.sha256((root / "submission.json").read_bytes()).hexdigest(),
    "summary_sha256": hashlib.sha256((root / "summary.json").read_bytes()).hexdigest(),
}
(root / "CANONICAL_DEFAULT_DEPLOYABLE").write_text(
    json.dumps(receipt, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(receipt, sort_keys=True))
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
manifest=$(mktemp /tmp/nvarc93k-confirm8-default-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$root"
echo "sealed $root"
