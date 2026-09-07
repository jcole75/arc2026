#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_step16_paired_w512miss_dev6_local3090_20260831
archive=/media/jcole75/8T/arc2026-runs/architects_llada_step16_paired_w512miss_dev6_local3090_20260831
plan=$repo/docs/experiments/architects_llada_step16_paired_w512miss_dev6_local3090_plan_20260831.json
reference=$repo/docs/experiments/w512_frontier3_missed_dev6_reference_20260831.json
reference_receipt=$repo/docs/experiments/w512_frontier3_missed_dev6_reference_receipt_20260831.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
model=/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/work/staging/architects_llada_nvarc_v2_step16_adapter_20260831
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
runner=$repo/scripts/run_architects_llada_paired_adapter_holdout.py
scorer=$repo/scripts/score_architects_llada_holdout.py
union_analyzer=$repo/scripts/analyze_llada_against_production.py
launcher=$repo/scripts/launch_local3090_architects_llada_step16_paired_w512miss_dev6_20260831.sh
python=$repo/.venv/bin/python
stage=

fail_marker() {
  rc=$?
  if [[ $rc -ne 0 && -d $root ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  if [[ -n ${stage:-} && -d $stage ]]; then
    rm -rf -- "$stage"
  fi
  exit "$rc"
}
trap fail_marker EXIT

cd "$repo"
[[ $(id -un) == jcole75 ]]
[[ ! -e $root ]]
[[ ! -e $archive ]]
[[ $(sha256sum "$plan" | awk '{print $1}') == 6c816eead8a2523119ce6a273e3bb846558b9a5d81feefed5076afd79aee32ec ]]
[[ $(sha256sum "$runner" | awk '{print $1}') == 77ee8347346839b833613a0daf0d62170dcc9559fd242351d1e3f899573ccdc6 ]]
[[ $(sha256sum "$scorer" | awk '{print $1}') == 682676bd31ab207eb79f4674d501b17695715b3f56772b625e0c05ffc1b91ad0 ]]
[[ $(sha256sum "$union_analyzer" | awk '{print $1}') == 6a1fe943f5a28cdabc6be374d85c06b62573206b84da991ab4657e449c1c7b17 ]]
[[ $(sha256sum "$reference" | awk '{print $1}') == 61fc8311828f35f1636323b37bc1b1a166c147ce1672127924db165c4d1d0deb ]]
[[ $(sha256sum "$reference_receipt" | awk '{print $1}') == fb382f00af4a92f1ba8e7cddaff53b194f08bd0726a6297464ed34a25a8341d8 ]]
[[ $(sha256sum "$challenges" | awk '{print $1}') == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ $(sha256sum "$solutions" | awk '{print $1}') == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ $(stat -c %s "$model/model.safetensors") == 13960604928 ]]
[[ $(sha256sum "$model/model.safetensors" | awk '{print $1}') == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ $(sha256sum "$model/config.json" | awk '{print $1}') == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ $(sha256sum "$model/modeling_recursive.py" | awk '{print $1}') == 8ff69091d768e9cc4f2e6b2fcd2e7670b9847d65158e6ac67044127a6b99741e ]]
[[ $(sha256sum "$model/tokenizer.json" | awk '{print $1}') == c92a44d341cdfe70ba0a9dc6331b52d0f5e489bd35d89766885aa7927e52fceb ]]
(cd "$adapter" && sha256sum -c --quiet SHA256SUMS)
[[ $(sha256sum "$adapter/SHA256SUMS" | awk '{print $1}') == 532eed6991669395e2758c29b9937cad0cdb3a50c037282b712450fb1ad8c934 ]]
[[ $(sha256sum "$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/receipt.json" | awk '{print $1}') == f0caa4bc7e7c95f39f7ca5ef24163db3d0233a89f63e3271b10a8efa2b2c6052 ]]

if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d') ]]; then
  echo 'refusing to launch: local CUDA compute process is already active' >&2
  exit 17
fi

PYTHONPATH="$overlay:$repo" "$python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
expected = ["3dc255db", "4c416de3", "abc82100", "c7f57c3e", "d35bdbdc", "f560132c"]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("selected panel drift")
if sum(len(challenges[task_id]["test"]) for task_id in expected) != 10:
    raise SystemExit("selected query count drift")
if any(set(row) != {"input"} for task_id in expected for row in challenges[task_id]["test"]):
    raise SystemExit("test label present in generator challenge file")
if plan["inference"] != {
    "recursions": 4,
    "infer_augs": 8,
    "batch_size": 4,
    "num_guesses": 2,
    "shape_source": "symbolic_from_train_pairs_else_input",
    "seed": 20260831,
}:
    raise SystemExit("inference contract drift")
if metadata.version("transformers") != "4.57.0" or metadata.version("peft") != "0.20.0":
    raise SystemExit("isolated runtime version drift")
PY

mkdir -p "$root"
cp --reflink=auto "$plan" "$reference" "$reference_receipt" "$root/"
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

timeout --signal=TERM --kill-after=60 2700 \
  env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 "$python" -u "$runner" \
    --plan "$plan" --challenges "$challenges" --model "$model" \
    --adapter "$adapter" --output-dir "$root/generation" \
  >"$root/generation.log" 2>&1

"$python" - "$root/generation/run.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
expected = ["3dc255db", "4c416de3", "abc82100", "c7f57c3e", "d35bdbdc", "f560132c"]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 10:
    raise SystemExit("paired LLaDA terminal contract failed")
if run["test_outputs_used_for_generation"] is not False or run["test_outputs_used_for_training"] is not False:
    raise SystemExit("paired LLaDA label-safety contract failed")
if sorted(run["arms"]) != ["adapter_step16", "base"]:
    raise SystemExit("paired LLaDA arms drift")
PY

# Generation is frozen before these independent processes open the solution file.
for arm in base adapter_step16; do
  "$python" "$scorer" \
    --submission "$root/generation/$arm/submission.json" \
    --solutions "$solutions" --plan "$plan" \
    --output "$root/independent_score_${arm}.json"
done

reference_root=$root/frozen_w512_reference_root
mkdir -p "$reference_root"
"$python" - "$reference" "$reference_root" <<'PY'
import json
import sys
from pathlib import Path

submission = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2])
for task_id, rows in submission.items():
    task_dir = root / task_id
    task_dir.mkdir(parents=True, exist_ok=False)
    (task_dir / "submission.json").write_text(json.dumps({task_id: rows}, sort_keys=True) + "\n")
PY
for arm in base adapter_step16; do
  "$python" "$union_analyzer" \
    --llada-submission "$root/generation/$arm/submission.json" \
    --production-root "$reference_root" --solutions "$solutions" --plan "$plan" \
    --output "$root/w512_union_${arm}.json"
done

"$python" - "$root" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
base_score = json.loads((root / "independent_score_base.json").read_text())
adapter_score = json.loads((root / "independent_score_adapter_step16.json").read_text())
base_union = json.loads((root / "w512_union_base.json").read_text())
adapter_union = json.loads((root / "w512_union_adapter_step16.json").read_text())
errors = []
for name, score in (("base", base_score), ("adapter_step16", adapter_score)):
    if score.get("status") != "passed" or score.get("query_labels_used_for_training") is not False:
        errors.append(f"{name} score contract failed")
adapter_gain = float(adapter_union["official_union_delta"])
base_gain = float(base_union["official_union_delta"])
promote = (
    not errors
    and float(adapter_score["official_top2_points"]) >= float(base_score["official_top2_points"])
    and adapter_gain > base_gain
    and len(adapter_union["unique_llada_hit_keys"]) >= 1
)
summary = {
    "schema_version": "architects-llada-step16-paired-w512miss-dev6-audit-v1",
    "status": "PASS" if not errors else "FAIL",
    "errors": errors,
    "panel_is_difficulty_selected": True,
    "unbiased_holdout_estimate": False,
    "base": {
        "official_top1_points": base_score["official_top1_points"],
        "official_top2_points": base_score["official_top2_points"],
        "exact_top2_task_ids": base_score["exact_top2_task_ids"],
        "query_hits_top2": base_score["query_hits_top2"],
        "w512_union_delta": base_gain,
        "unique_w512_hit_keys": base_union["unique_llada_hit_keys"],
    },
    "adapter_step16": {
        "official_top1_points": adapter_score["official_top1_points"],
        "official_top2_points": adapter_score["official_top2_points"],
        "exact_top2_task_ids": adapter_score["exact_top2_task_ids"],
        "query_hits_top2": adapter_score["query_hits_top2"],
        "w512_union_delta": adapter_gain,
        "unique_w512_hit_keys": adapter_union["unique_llada_hit_keys"],
    },
    "promote": promote,
    "decision": "DISJOINT_CONFIRMATION_JUSTIFIED" if promote else "NO_PROMOTION",
    "test_outputs_used_for_generation": False,
    "test_outputs_used_for_training": False,
}
(root / "INDEPENDENT_AUDIT.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
if errors:
    raise SystemExit(1)
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"

stage=$(mktemp -d /media/jcole75/8T/arc2026-runs/.architects-llada-step16-dev6.XXXXXX)
cp -a "$root/." "$stage/"
cp --reflink=auto "$runner" "$scorer" "$union_analyzer" "$launcher" "$stage/"
# shellcheck disable=SC2094 # SHA256SUMS is excluded before redirected output exists.
(
  cd "$stage"
  find . -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE.json -print0 \
    | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
sums_sha=$(sha256sum "$stage/SHA256SUMS" | awk '{print $1}')
audit_sha=$(sha256sum "$stage/INDEPENDENT_AUDIT.json" | awk '{print $1}')
jq -n \
  --arg completed_at "$(date -u +%FT%TZ)" \
  --arg sums_sha "$sums_sha" \
  --arg audit_sha "$audit_sha" \
  '{schema_version:"architects-llada-step16-paired-w512miss-dev6-audit-complete-v1",status:"PASS",completed_at:$completed_at,sha256sums_sha256:$sums_sha,independent_audit_sha256:$audit_sha}' \
  >"$stage/AUDIT_COMPLETE.json"
mv "$stage" "$archive"
stage=
chmod -R a-w "$archive"
printf 'archive=%s\nsha256sums_sha256=%s\n' "$archive" "$sums_sha"
