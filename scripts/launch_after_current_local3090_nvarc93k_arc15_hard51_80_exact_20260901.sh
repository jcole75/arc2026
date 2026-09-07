#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
python=$runtime/venv/bin/python
ptxas=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
plan=$repo/docs/experiments/nvarc93k_arc15_hard51_80_exact_plan_20260901.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
runner=$repo/scripts/run_nvarc_notebook_local.py
scorer=$repo/scripts/score_architects_llada_holdout.py
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
challenge=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard51_80_local3090_20260901
task_ids=task_51,task_52,task_53,task_54,task_55,task_56,task_57,task_58,task_59,task_60,task_61,task_62,task_63,task_64,task_65,task_66,task_67,task_68,task_69,task_70,task_71,task_72,task_73,task_74,task_75,task_76,task_77,task_78,task_79,task_80
predecessor_units=(
  arc-local3090-nvarc93k-arc15-hard81-100-exact-retry1-20260901.service
  arc-local3090-nvarc93k-full30-exact-20260901.service
  arc-local3090-nvarc93k-full30-continue-combine-20260901.service
)

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

for unit in "${predecessor_units[@]}"; do
  while systemctl --user is-active --quiet "$unit"; do sleep 30; done
done
say 'current NVARC evaluation chain is terminal; checking exact ARC-1.5 successor contract'

[[ ! -e "$root" ]]
[[ -x "$python" && -x "$ptxas" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == f7b7c77349c9f61664892549e7efa7b60367b6383085f8d755c87a4ee64ea749 ]]
[[ "$(sha256sum "$notebook" | cut -d' ' -f1)" == b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19 ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 01f20aff6515af7e6188a169cac7519a7a54d4e4c6a76055ee9ce14d702c2e33 ]]
[[ "$(sha256sum "$scorer" | cut -d' ' -f1)" == be6e4a538bf81778319bfbf78da469f650d03281fbec5863e09e7e012cec8fdc ]]
[[ "$(sha256sum "$challenge" | cut -d' ' -f1)" == eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 ]]
[[ "$(sha256sum "$model/model-00001-of-00002.safetensors" | cut -d' ' -f1)" == cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab ]]
[[ "$(sha256sum "$model/model-00002-of-00002.safetensors" | cut -d' ' -f1)" == fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]

"$python" - "$plan" "$challenge" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
expected = [f"task_{value}" for value in range(51, 81)]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("hard30 plan drift")
if sum(len(challenges[key]["test"]) for key in expected) != 30:
    raise SystemExit("hard30 query-count drift")
if any(set(row) != {"input"} for key in expected for row in challenges[key]["test"]):
    raise SystemExit("challenge contains test outputs")
PY

mkdir -p "$root"
cp "$plan" "$root/plan.json"
sha256sum "$plan" >"$root/PLAN_SHA256"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -Is >"$root/STARTED"

set +e
CUDA_VISIBLE_DEVICES=0 \
UNSLOTH_DISABLE_STATISTICS=1 \
TRITON_PTXAS_PATH="$ptxas" \
PYTHONDONTWRITEBYTECODE=1 \
timeout --signal=TERM --kill-after=60 9000 \
  "$python" -u "$runner" \
    --notebook "$notebook" \
    --extract-dir "$root/extracted" \
    --data-path "$challenge" \
    --solutions-path "$solutions" \
    --task-ids "$task_ids" \
    --model-path "$model" \
    --output-dir "$root" \
    --end-seconds 8400 \
    >"$root/run.log" 2>&1
runner_rc=$?
set -e
printf '%s\n' "$runner_rc" >"$root/RUNNER_EXIT_CODE"
[[ "$runner_rc" == 0 ]]

"$python" - "$root" "$plan" <<'PY'
import json
import math
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
plan = json.loads(Path(sys.argv[2]).read_text())
summary = json.loads((root / "summary.json").read_text())
submission = json.loads((root / "submission.json").read_text())
expected = plan["panel"]["task_ids"]
if summary["task_ids"] != expected or summary["runtime_errors"] or summary["run_valid"] is not True:
    raise SystemExit("NVARC hard30 runtime contract failed")
if sorted(summary["decoded_result_keys"]) != sorted(summary["expected_result_keys"]):
    raise SystemExit("NVARC hard30 decoded coverage failed")
if set(submission) != set(expected):
    raise SystemExit("NVARC hard30 submission coverage failed")
losses = [float(value) for value in re.findall(r"training_loss=([^, )]+)", (root / "run.log").read_text())]
if len(losses) != 30 or not all(math.isfinite(value) for value in losses):
    raise SystemExit("NVARC hard30 training-loss audit failed")
(root / "SOURCE_AUDIT.json").write_text(
    json.dumps(
        {
            "status": "complete",
            "task_count": 30,
            "query_count": 30,
            "training_losses": losses,
            "generation_used_test_outputs": False,
            "training_used_test_outputs": False,
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
)
PY

python3 "$scorer" \
  --submission "$root/submission.json" \
  --solutions "$solutions" \
  --plan "$plan" \
  --output "$root/independent_score.json"
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
manifest=$(mktemp /tmp/nvarc93k-arc15-hard30-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$root"
jq '{official_top1_points,official_top2_points,fully_solved_tasks_top2,exact_top2_task_ids,query_hits_top2}' "$root/independent_score.json"
say "exact NVARC93k ARC-1.5 Hard30 terminal and sealed at $root"
