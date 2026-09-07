#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_nvarc_v2_step16_ttt_hard8_curve_local3090_20260831
plan=$repo/docs/experiments/architects_llada_nvarc_v2_step16_ttt_hard8_curve_local3090_plan_20260831.json
reference_plan=$repo/docs/experiments/architects_llada_ttt_curve_confirm15_r4_b8_gh200b_plan_20260831.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
model=/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/work/staging/architects_llada_nvarc_v2_step16_adapter_20260831
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
runner=$repo/scripts/run_architects_llada_ttt_curve.py
python=$repo/.venv/bin/python

fail_marker() {
  rc=$?
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap fail_marker EXIT

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ ! -e "$root" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == bcfb255b2ccc3bdd824d55c1b8561c54eb42fef1399fc72bc3c4ab2dcbc021eb ]]
[[ "$(sha256sum "$reference_plan" | awk '{print $1}')" == 8997d5ff72bdc7d6611b71fb4a9267b3296b7bc3fd1ad9b2d9188ea7e4bcd19e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == a574dbde8b1a202da66a502e7bf1e3cf40e6d36d823be7c9fb696429ae29a515 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ "$(sha256sum "$model/modeling_recursive.py" | awk '{print $1}')" == 8ff69091d768e9cc4f2e6b2fcd2e7670b9847d65158e6ac67044127a6b99741e ]]
[[ "$(sha256sum "$model/tokenizer.json" | awk '{print $1}')" == c92a44d341cdfe70ba0a9dc6331b52d0f5e489bd35d89766885aa7927e52fceb ]]
(cd "$adapter" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$adapter/SHA256SUMS" | awk '{print $1}')" == 532eed6991669395e2758c29b9937cad0cdb3a50c037282b712450fb1ad8c934 ]]
[[ "$(sha256sum "$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/receipt.json" | awk '{print $1}')" == f0caa4bc7e7c95f39f7ca5ef24163db3d0233a89f63e3271b10a8efa2b2c6052 ]]
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; then
  echo 'refusing to launch: local CUDA compute process is already active' >&2
  exit 17
fi

PYTHONPATH="$overlay:$repo" "$python" - "$plan" "$reference_plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
reference = json.loads(Path(sys.argv[2]).read_text())
challenges = json.loads(Path(sys.argv[3]).read_text())
expected = [
    "247ef758", "3dc255db", "409aa875", "4c416de3",
    "62593bfd", "abc82100", "c7f57c3e", "d35bdbdc",
]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("selected hard8 panel drift")
if set(expected) & set(reference["panel"]["task_ids"]):
    raise SystemExit("hard8 panel overlaps prior LLaDA confirm15")
if sum(len(challenges[task_id]["test"]) for task_id in expected) != 13:
    raise SystemExit("selected hard8 query count drift")
if any(set(row) != {"input"} for task_id in expected for row in challenges[task_id]["test"]):
    raise SystemExit("test label present in generator challenge file")
if plan["ttt"]["steps"] != 128 or plan["ttt"]["evaluation_checkpoints"] != [0, 5, 16, 64, 128]:
    raise SystemExit("TTT curve contract drift")
if plan["ttt"].get("training_pairs_per_step") != 2:
    raise SystemExit("pairwise leave-one-out contract drift")
if plan["ttt"].get("activation_checkpointing") != "whole_layer":
    raise SystemExit("activation checkpointing contract drift")
if metadata.version("transformers") != "4.57.0" or metadata.version("peft") != "0.20.0":
    raise SystemExit("isolated runtime version drift")
PY

mkdir -p "$root"
cp --reflink=auto "$plan" "$root/plan.json"
cp --reflink=auto "$adapter/SHA256SUMS" "$root/INITIAL_ADAPTER_SHA256SUMS"
date -Is >"$root/STARTED"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
PYTHONPATH="$overlay:$repo" "$python" - <<'PY' >"$root/RUNTIME.json"
import importlib.metadata as metadata
import json
import platform
import torch

payload = {name: metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate", "safetensors")}
payload.update({"python": platform.python_version(), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)})
print(json.dumps(payload, sort_keys=True))
PY

(
  cd "$root"
  timeout --signal=TERM --kill-after=60 14400 \
    env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 "$python" -u "$runner" \
      --plan "$plan" --challenges "$challenges" --model "$model" \
      --initial-adapter "$adapter" --output-dir "$root"
) >"$root/training.log" 2>&1

"$python" - "$root/run.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
expected = [
    "247ef758", "3dc255db", "409aa875", "4c416de3",
    "62593bfd", "abc82100", "c7f57c3e", "d35bdbdc",
]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 13:
    raise SystemExit("local TTT hard8 terminal contract failed")
if run["ttt_steps"] != 128 or run["checkpoints"] != [0, 5, 16, 64, 128]:
    raise SystemExit("local TTT checkpoint receipt drift")
if run["query_labels_used_for_training"] is not False or run.get("initial_adapter") is None:
    raise SystemExit("local TTT label-safety or adapter receipt missing")
PY
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
