#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
python=$runtime/venv/bin/python
ptxas=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
plan=$repo/docs/experiments/nvarc93k_arc15_hard81_100_exact_plan_20260901.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
runner=$repo/scripts/run_nvarc_notebook_local.py
scorer=$repo/scripts/score_architects_llada_holdout.py
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
challenge=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
llada_score=/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard81_100_confirm20_ttt16_r4_a8_b2_step16_gh200b_20260901/run/independent_score.json
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard81_100_local3090_20260901
task_ids=task_81,task_82,task_83,task_84,task_85,task_86,task_87,task_88,task_89,task_90,task_91,task_92,task_93,task_94,task_95,task_96,task_97,task_98,task_99,task_100

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ ! -e "$root" ]]
[[ -x "$python" && -x "$ptxas" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == 77c3b8e4f9a22b7c5ef28f980d36a423369187915c77a192bc8fadd17d55f982 ]]
[[ "$(sha256sum "$notebook" | cut -d' ' -f1)" == b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19 ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 01f20aff6515af7e6188a169cac7519a7a54d4e4c6a76055ee9ce14d702c2e33 ]]
[[ "$(sha256sum "$scorer" | cut -d' ' -f1)" == be6e4a538bf81778319bfbf78da469f650d03281fbec5863e09e7e012cec8fdc ]]
[[ "$(sha256sum "$challenge" | cut -d' ' -f1)" == eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 ]]
[[ "$(sha256sum "$model/model-00001-of-00002.safetensors" | cut -d' ' -f1)" == cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab ]]
[[ "$(sha256sum "$model/model-00002-of-00002.safetensors" | cut -d' ' -f1)" == fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244 ]]
[[ "$(jq -r '.official_top2_points' "$llada_score")" == 11.0 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]

"$python" - "$plan" "$challenge" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
expected = [f"task_{value}" for value in range(81, 101)]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("hard81-100 plan drift")
if sum(len(challenges[key]["test"]) for key in expected) != 20:
    raise SystemExit("hard81-100 query-count drift")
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
[[ "$runner_rc" == 0 || "$runner_rc" == 1 ]]

python3 "$scorer" \
  --submission "$root/submission.json" \
  --solutions "$solutions" \
  --plan "$plan" \
  --output "$root/independent_score.json"

"$python" - "$root" "$plan" "$challenge" "$llada_score" <<'PY'
import json
import math
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
plan = json.loads(Path(sys.argv[2]).read_text())
challenges = json.loads(Path(sys.argv[3]).read_text())
llada = json.loads(Path(sys.argv[4]).read_text())
summary = json.loads((root / "summary.json").read_text())
submission = json.loads((root / "submission.json").read_text())
nvarc = json.loads((root / "independent_score.json").read_text())
expected_tasks = plan["panel"]["task_ids"]
expected_keys = [f"{task_id}_0" for task_id in expected_tasks]
decoded = set(summary["decoded_result_keys"])
missing = sorted(set(expected_keys) - decoded)

if summary["task_ids"] != expected_tasks or summary["runtime_errors"]:
    raise SystemExit("NVARC hard81-100 task/runtime contract failed")
if sorted(summary["expected_result_keys"]) != sorted(expected_keys):
    raise SystemExit("NVARC hard81-100 expected-key drift")
if set(submission) != set(expected_tasks):
    raise SystemExit("NVARC hard81-100 submission coverage failed")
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
if len(losses) != 20 or not all(math.isfinite(value) for value in losses):
    raise SystemExit("NVARC hard81-100 training-loss audit failed")

nvarc_exact = set(nvarc["exact_top2_task_ids"])
llada_exact = set(llada["exact_top2_task_ids"])
comparison = {
    "status": "complete",
    "panel_task_count": 20,
    "nvarc_top2_points": nvarc["official_top2_points"],
    "llada_top2_points": llada["official_top2_points"],
    "union_top2_points": float(len(nvarc_exact | llada_exact)),
    "nvarc_only_task_ids": sorted(nvarc_exact - llada_exact),
    "llada_only_task_ids": sorted(llada_exact - nvarc_exact),
    "both_task_ids": sorted(nvarc_exact & llada_exact),
    "llada_additive_after_nvarc": float(len(llada_exact - nvarc_exact)),
    "nvarc_additive_after_llada": float(len(nvarc_exact - llada_exact)),
    "deployment_caveat": "LLaDA complementarity is useful only if its runtime fits the Kaggle budget.",
}
(root / "COMPLEMENTARITY.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
(root / "SOURCE_AUDIT.json").write_text(json.dumps({
    "status": "complete_with_standard_fallbacks" if missing else "complete",
    "quality_evidence": True,
    "task_count": 20,
    "query_count": 20,
    "decoded_candidate_task_count": 20 - len(missing),
    "missing_decoded_keys": missing,
    "standard_fallback": [[0]],
    "training_losses": losses,
    "generation_used_test_outputs": False,
    "training_used_test_outputs": False,
    "runner_exit_code": int((root / "RUNNER_EXIT_CODE").read_text()),
}, indent=2, sort_keys=True) + "\n")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
install -d "$root/provenance"
install -m 0444 "$0" "$scorer" "$root/provenance/"
manifest=$(mktemp /tmp/nvarc93k-arc15-hard81-100-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$root"
jq '{official_top1_points,official_top2_points,fully_solved_tasks_top2,exact_top2_task_ids,query_hits_top2}' "$root/independent_score.json"
jq . "$root/COMPLEMENTARITY.json"
say "exact NVARC93k ARC-1.5 hard81-100 terminal and sealed at $root"
