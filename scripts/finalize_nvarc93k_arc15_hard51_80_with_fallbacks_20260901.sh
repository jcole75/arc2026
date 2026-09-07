#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard51_80_local3090_20260901
plan=$repo/docs/experiments/nvarc93k_arc15_hard51_80_exact_plan_20260901.json
challenges=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
scorer=$repo/scripts/score_architects_llada_holdout.py

[[ "$(cat "$root/RUNNER_EXIT_CODE")" == 1 ]]
[[ ! -e "$root/SHA256SUMS" && ! -e "$root/COMPLETE" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == f7b7c77349c9f61664892549e7efa7b60367b6383085f8d755c87a4ee64ea749 ]]
[[ "$(sha256sum "$challenges" | cut -d' ' -f1)" == eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 ]]

python3 "$scorer" \
  --submission "$root/submission.json" \
  --solutions "$solutions" \
  --plan "$plan" \
  --output "$root/independent_score.json"

python3 - "$root" "$plan" "$challenges" <<'PY'
import json
import math
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
plan = json.loads(Path(sys.argv[2]).read_text())
challenges = json.loads(Path(sys.argv[3]).read_text())
summary = json.loads((root / "summary.json").read_text())
submission = json.loads((root / "submission.json").read_text())
score = json.loads((root / "independent_score.json").read_text())
expected_tasks = plan["panel"]["task_ids"]
expected_keys = [f"{task_id}_0" for task_id in expected_tasks]
decoded = set(summary["decoded_result_keys"])
missing = sorted(set(expected_keys) - decoded)

if summary["task_ids"] != expected_tasks or summary["runtime_errors"]:
    raise SystemExit("NVARC hard30 task/runtime contract failed")
if sorted(summary["expected_result_keys"]) != sorted(expected_keys):
    raise SystemExit("NVARC hard30 expected-key drift")
if missing != ["task_57_0", "task_80_0"]:
    raise SystemExit(f"unexpected missing decoded keys: {missing}")
if set(submission) != set(expected_tasks):
    raise SystemExit("NVARC hard30 submission coverage failed")
for key in missing:
    task_id, query_index = key.rsplit("_", 1)
    if list((root / "inference_outputs").glob(f"{key}*")):
        raise SystemExit(f"missing key unexpectedly has decoded files: {key}")
    fallback = [[0]]
    row = submission[task_id][int(query_index)]
    if row != {"attempt_1": fallback, "attempt_2": fallback}:
        raise SystemExit(f"nonstandard fallback for {key}")
    if set(challenges[task_id]["test"][int(query_index)]) != {"input"}:
        raise SystemExit(f"test-label leakage in {key}")

losses = [float(value) for value in re.findall(
    r"training_loss=([^, )]+)", (root / "run.log").read_text()
)]
if len(losses) != 30 or not all(math.isfinite(value) for value in losses):
    raise SystemExit("NVARC hard30 training-loss audit failed")
if score["official_top2_points"] != 25.0 or score["fully_solved_tasks_top2"] != 25:
    raise SystemExit("independent score disagrees with expected terminal evidence")

(root / "SOURCE_AUDIT.json").write_text(json.dumps({
    "status": "complete_with_standard_fallbacks",
    "quality_evidence": True,
    "task_count": 30,
    "query_count": 30,
    "decoded_candidate_task_count": 28,
    "missing_decoded_keys": missing,
    "standard_fallback": [[0]],
    "training_losses": losses,
    "generation_used_test_outputs": False,
    "training_used_test_outputs": False,
    "runner_exit_code": 1,
    "runner_exit_interpretation": "completeness guard rejected two no-candidate tasks; full submission coverage and fallback behavior were independently audited",
}, indent=2, sort_keys=True) + "\n")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/QUALITY_EVIDENCE_COMPLETE"
date -Is >"$root/COMPLETE"
install -d "$root/provenance"
install -m 0444 "$0" "$scorer" "$root/provenance/"
manifest=$(mktemp /tmp/nvarc93k-arc15-hard30-fallback-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$root"
jq '{official_top1_points,official_top2_points,fully_solved_tasks_top2,exact_top2_task_ids,query_hits_top2}' "$root/independent_score.json"
