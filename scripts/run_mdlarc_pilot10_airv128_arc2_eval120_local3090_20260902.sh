#!/usr/bin/env bash
set -euo pipefail

repo=/media/jcole75/8T/arc2026-external/mdlARC
controller=/home/jcole75/arc2026
plan=$controller/docs/experiments/mdlarc_pilot10_airv128_arc2_eval120_local3090_plan_20260902.json
checkpoint=$repo/runs/local3090_pilot10_a8/tiny.pt
challenge=$controller/data/arc-agi-2_evaluation_challenges.json
solutions=$controller/data/arc-agi-2_evaluation_solutions.json
run_name=local3090_pilot10_airv128_arc2_eval120_retry1
run_root=$repo/runs/$run_name
python_bin=$controller/.venv/bin/python
expected_plan_sha=ef7ba41345e1cba74ba28f5dc126cb503d1e568f1caca35a0f0301b2b2cbf9fb
expected_checkpoint_sha=05883c75e37f550c0417bf79c9f7b236d19614ab8c85054cadb958aafcf85fa7
expected_challenge_sha=e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
expected_solutions_sha=84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1
expected_eval_script_sha=3d9fb7adb855e2205c6495f8b24d3666920de237c22668c6768111c4f9ccbf23
expected_evaluate_sha=8280053d2f5b5045635984633cac7e016b416db3f92d55f7fd0ca4067aced8cd

[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$checkpoint" | awk '{print $1}')" == "$expected_checkpoint_sha" ]]
[[ "$(sha256sum "$challenge" | awk '{print $1}')" == "$expected_challenge_sha" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ "$(sha256sum "$repo/eval_checkpoint_views.py" | awk '{print $1}')" == "$expected_eval_script_sha" ]]
[[ "$(sha256sum "$repo/src/evaluate.py" | awk '{print $1}')" == "$expected_evaluate_sha" ]]
[[ ! -e "$run_root" ]]

mapfile -t gpu_owners < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')
if (( ${#gpu_owners[@]} != 0 )); then
  printf 'refusing occupied local GPU; owners=%s\n' "${gpu_owners[*]}" >&2
  exit 73
fi

mkdir -p "$run_root"
cp -- "$plan" "$run_root/plan.json"
date -u +%Y-%m-%dT%H:%M:%SZ >"$run_root/started_at_utc.txt"
cd "$repo"
export MDLARC_DISABLE_MODEL_COMPILE=1

set +e
/usr/bin/time -v "$python_bin" -u eval_checkpoint_views.py \
  --views 128 \
  --batch-size 100 \
  --checkpoint "$checkpoint" \
  --data "$challenge" \
  --solutions "$solutions" \
  --run-name "$run_name" \
  > >(tee "$run_root/driver.log") \
  2> >(tee "$run_root/driver.stderr.log" >&2)
status=$?
set -e
printf '%s\n' "$status" >"$run_root/exit_status.txt"
date -u +%Y-%m-%dT%H:%M:%SZ >"$run_root/finished_at_utc.txt"
if (( status != 0 )); then
  exit "$status"
fi

"$python_bin" - "$run_root" "$challenge" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
challenges = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
submission = json.loads((root / "submission.json").read_text(encoding="utf-8"))
result = json.loads((root / "result.json").read_text(encoding="utf-8"))
if set(submission) != set(challenges) or len(submission) != 120:
    raise SystemExit("submission task coverage mismatch")
if (
    result.get("status") != "complete"
    or result.get("protocol") != "AIRV128"
    or result.get("views") != 128
    or result.get("batch_size") != 100
    or result.get("score", {}).get("max_score") != 120
):
    raise SystemExit("result receipt contract failed")
(root / "PROTOCOL_COMPLETE").write_text(
    "status=complete\nlabels_to_model=false\nadaptation=false\n",
    encoding="utf-8",
)
PY

(
  cd "$run_root"
  manifest_tmp=$(mktemp)
  trap 'rm -f "$manifest_tmp"' EXIT
  find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%P\0' \
    | sort -z \
    | xargs -0 sha256sum >"$manifest_tmp"
  mv "$manifest_tmp" SHA256SUMS
  trap - EXIT
  sha256sum -c SHA256SUMS
)
