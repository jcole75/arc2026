#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
run_id=architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_20260901
root=$repo/eval_out/$run_id
plan=$repo/docs/experiments/architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_plan_20260901.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
model=/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/work/staging/architects_llada_nvarc_v2_step16_adapter_20260831
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
receipt=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/receipt.json
runner=$repo/scripts/run_architects_llada_ttt_curve.py
python=$repo/.venv/bin/python

mark_failure() {
  rc=$?
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap mark_failure EXIT

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ ! -e "$root" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == f3524dfd86428dbc760cf204ad6722ee5130b57feee3ff5e2e572a3231d36af9 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 796911abe2a7b18b66b4c642e8b27ac1c5ffe4eaf6918f3f736fc50a53b8afa5 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$receipt" | awk '{print $1}')" == f0caa4bc7e7c95f39f7ca5ef24163db3d0233a89f63e3271b10a8efa2b2c6052 ]]
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
(cd "$adapter" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$adapter/SHA256SUMS" | awk '{print $1}')" == 532eed6991669395e2758c29b9937cad0cdb3a50c037282b712450fb1ad8c934 ]]
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; then
  echo "refusing to launch: local CUDA compute process is active" >&2
  exit 17
fi

PYTHONPATH="$overlay:$repo" "$python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
expected = [
    "247ef758", "3dc255db", "409aa875", "4c416de3",
    "62593bfd", "abc82100", "c7f57c3e", "d35bdbdc",
]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("hard8 panel drift")
if plan["ttt"]["steps"] != 64:
    raise SystemExit("dense-horizon total step drift")
if plan["ttt"]["evaluation_checkpoints"] != [0, 16, 24, 32, 48, 64]:
    raise SystemExit("dense-horizon checkpoint drift")
if sum(len(challenges[task_id]["test"]) for task_id in expected) != 13:
    raise SystemExit("hard8 query count drift")
if any(set(row) != {"input"} for task_id in expected for row in challenges[task_id]["test"]):
    raise SystemExit("test label present in generator challenges")
if metadata.version("transformers") != "4.57.0" or metadata.version("peft") != "0.20.0":
    raise SystemExit("isolated runtime version drift")
PY

mkdir -p "$root"
cp --reflink=auto "$plan" "$root/plan.json"
cp --reflink=auto "$adapter/SHA256SUMS" "$root/INITIAL_ADAPTER_SHA256SUMS"
date -Is >"$root/STARTED"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
(
  cd "$root"
  timeout --signal=TERM --kill-after=60 5400 \
    env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 "$python" -u "$runner" \
      --plan "$plan" --challenges "$challenges" --model "$model" \
      --initial-adapter "$adapter" --output-dir "$root"
) >"$root/training.log" 2>&1
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
"$python" - "$root/run.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
if run["status"] != "complete" or len(run["task_ids"]) != 8 or run["query_count"] != 13:
    raise SystemExit("dense-horizon terminal coverage failed")
if run["ttt_steps"] != 64 or run["checkpoints"] != [0, 16, 24, 32, 48, 64]:
    raise SystemExit("dense-horizon terminal checkpoint drift")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("dense-horizon label-safety receipt failed")
PY
touch "$root/COMPLETE"
