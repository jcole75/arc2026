#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
python=$runtime/venv/bin/python
ptxas=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
runner=$repo/scripts/run_nvarc_notebook_local.py
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
predecessor=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_local3090_20260901
continuation=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_continuation_local3090_20260901
combined=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_combined_local3090_20260901
predecessor_unit=arc-local3090-nvarc93k-full30-exact-20260901.service

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

while systemctl --user is-active --quiet "$predecessor_unit"; do sleep 30; done
if [[ -e "$predecessor/COMPLETE" ]]; then
  (cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
  say 'predecessor completed all 30 tasks; no continuation needed'
  exit 0
fi

[[ -s "$predecessor/summary.json" && -s "$predecessor/submission.json" ]]
[[ ! -e "$continuation" && ! -e "$combined" ]]
[[ "$(sha256sum "$notebook" | cut -d' ' -f1)" == b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19 ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 01f20aff6515af7e6188a169cac7519a7a54d4e4c6a76055ee9ce14d702c2e33 ]]
[[ "$(sha256sum "$challenge" | cut -d' ' -f1)" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ "$(sha256sum "$model/model-00001-of-00002.safetensors" | cut -d' ' -f1)" == cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab ]]
[[ "$(sha256sum "$model/model-00002-of-00002.safetensors" | cut -d' ' -f1)" == fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]

missing=$(
  "$python" - "$predecessor/summary.json" "$challenge" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1]))
challenges = json.load(open(sys.argv[2]))
decoded = set(summary.get("decoded_result_keys") or [])
missing = []
for task_id, task in challenges.items():
    expected = {f"{task_id}_{index}" for index in range(len(task["test"]))}
    if not expected <= decoded:
        missing.append(task_id)
if not missing:
    raise SystemExit("predecessor lacks COMPLETE but has no missing tasks")
print(",".join(missing))
PY
)
say "continuing exact NVARC93k for missing tasks: $missing"
mkdir -p "$continuation"
nvidia-smi -q -x >"$continuation/GPU_BEFORE.xml"
date -Is >"$continuation/STARTED"
printf '%s\n' "$missing" >"$continuation/TASK_IDS.csv"

set +e
CUDA_VISIBLE_DEVICES=0 \
UNSLOTH_DISABLE_STATISTICS=1 \
TRITON_PTXAS_PATH="$ptxas" \
PYTHONDONTWRITEBYTECODE=1 \
timeout --signal=TERM --kill-after=60 9000 \
  "$python" -u "$runner" \
    --notebook "$notebook" \
    --extract-dir "$continuation/extracted" \
    --data-path "$challenge" \
    --solutions-path "$solutions" \
    --task-ids "$missing" \
    --model-path "$model" \
    --output-dir "$continuation" \
    --end-seconds 8400 \
    >"$continuation/run.log" 2>&1
runner_rc=$?
set -e
printf '%s\n' "$runner_rc" >"$continuation/RUNNER_EXIT_CODE"
[[ "$runner_rc" == 0 ]]

"$python" - "$continuation" "$missing" <<'PY'
import json, math, re, sys
from pathlib import Path
root = Path(sys.argv[1])
tasks = sys.argv[2].split(",")
summary = json.loads((root / "summary.json").read_text())
assert summary["run_valid"] is True
assert summary["runtime_errors"] == []
assert summary["task_ids"] == tasks
assert sorted(summary["decoded_result_keys"]) == sorted(summary["expected_result_keys"])
losses = [float(value) for value in re.findall(r"training_loss=([^, )]+)", (root / "run.log").read_text())]
assert len(losses) == len(tasks) and all(math.isfinite(value) for value in losses)
(root / "SOURCE_AUDIT.json").write_text(json.dumps({"tasks": tasks, "training_losses": losses}, indent=2) + "\n")
PY
nvidia-smi -q -x >"$continuation/GPU_AFTER.xml"
date -Is >"$continuation/COMPLETE"

mkdir -p "$combined/inference_outputs" "$combined/sources/predecessor" "$combined/sources/continuation"
rsync -a --checksum "$predecessor/inference_outputs/" "$combined/inference_outputs/"
rsync -a --checksum "$continuation/inference_outputs/" "$combined/inference_outputs/"
cp -- "$predecessor/summary.json" "$predecessor/submission.json" "$predecessor/run.log" "$combined/sources/predecessor/"
cp -- "$continuation/summary.json" "$continuation/submission.json" "$continuation/run.log" "$combined/sources/continuation/"
cp -- "$challenge" "$combined/challenges.json"

"$python" - "$combined" "$challenge" "$solutions" <<'PY'
import json, math, re, sys
from pathlib import Path
root, challenge_path, solutions_path = map(Path, sys.argv[1:])
challenges = json.loads(challenge_path.read_text())
solutions = json.loads(solutions_path.read_text())
pre_summary = json.loads((root / "sources/predecessor/summary.json").read_text())
con_summary = json.loads((root / "sources/continuation/summary.json").read_text())
pre = json.loads((root / "sources/predecessor/submission.json").read_text())
con = json.loads((root / "sources/continuation/submission.json").read_text())
pre_decoded = set(pre_summary["decoded_result_keys"])
submission = {}
for task_id, task in challenges.items():
    task_keys = {f"{task_id}_{index}" for index in range(len(task["test"]))}
    submission[task_id] = pre[task_id] if task_keys <= pre_decoded else con[task_id]
expected = sorted(
    f"{task_id}_{index}"
    for task_id, task in challenges.items()
    for index in range(len(task["test"]))
)
decoded = sorted(set(pre_summary["decoded_result_keys"]) | set(con_summary["decoded_result_keys"]))
if decoded != expected:
    raise SystemExit("combined decoded coverage is incomplete")
rows = []
for task_id, truth in solutions.items():
    predicted = submission[task_id]
    hits = [
        row["attempt_1"] == target or row["attempt_2"] == target
        for row, target in zip(predicted, truth, strict=True)
    ]
    rows.append({"task_id": task_id, "points": sum(hits) / len(hits), "hits": sum(hits), "queries": len(hits)})
summary = {
    "run_valid": True,
    "runtime_errors": [],
    "task_ids": list(challenges),
    "expected_result_keys": expected,
    "decoded_result_keys": expected,
    "result_keys": expected,
    "train_aug_count": 32,
    "score": sum(row["points"] for row in rows) / len(rows),
    "official_top2_points": sum(row["points"] for row in rows),
    "query_hits_top2": sum(row["hits"] for row in rows),
    "query_count": sum(row["queries"] for row in rows),
    "tasks": rows,
    "source_runs": [str(root / "sources/predecessor"), str(root / "sources/continuation")],
}
(root / "submission.json").write_text(json.dumps(submission, indent=2, sort_keys=True) + "\n")
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
losses = {}
for path in (root / "sources/predecessor/run.log", root / "sources/continuation/run.log"):
    text = path.read_text()
    for task_id, value in re.findall(
        r"training group \[([^]]+)\].*?training_loss=([^, )]+)", text, flags=re.DOTALL
    ):
        losses[task_id] = float(value)
if set(losses) != set(challenges) or not all(math.isfinite(value) for value in losses.values()):
    raise SystemExit("combined training-loss audit failed")
(root / "SOURCE_AUDIT.json").write_text(
    json.dumps({"status": "complete_combined_exact_sources", "training_losses": losses}, indent=2) + "\n"
)
PY

date -Is >"$combined/COMPLETE"
manifest=$(mktemp /tmp/nvarc93k-full30-combined-sha256sums.XXXXXX)
(
  cd "$combined"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$combined/SHA256SUMS"
(cd "$combined" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$combined" "$continuation"
say "exact NVARC93k full30 continuation and combined archive complete: $combined"
