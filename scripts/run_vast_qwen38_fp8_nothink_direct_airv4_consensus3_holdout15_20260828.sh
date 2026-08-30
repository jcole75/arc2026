#!/usr/bin/env bash
set -euo pipefail

repo=/workspace/arc2026
run_root=/workspace/eval_out/qwen38_fp8_tp2_nocustomar_nothink_direct_airv4_consensus3_holdout15_vast49013012_20260828
result=$run_root/result.json
audit=$run_root/independent_airv_audit.json
log=$run_root/run.log
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14
views=identity,rot90,rot180,rot270
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

mkdir -p "$run_root"
[[ ! -e "$result" && ! -e "${result%.json}.checkpoint.json" ]]
exec > >(tee -a "$log") 2>&1

model=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
[[ "$model" == qwen38-27b-fp8 ]]

cd "$repo"
python3 -u scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py \
  --base-url http://127.0.0.1:8000 \
  --model-name qwen38-27b-fp8 \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --split-label arc2_holdout30_first15 \
  --task-ids "$tasks" \
  --output "$result" \
  --outer-views "$views" \
  --consensus-min-votes 3 \
  --defer-solutions-until-scoring \
  --parallel-workers 8 \
  --max-tokens 4096 \
  --timeout-s 600 \
  --wait-s 60 \
  --temperature 0 \
  --reasoning-effort none \
  --reasoning-budget -1 \
  --reasoning-control none \
  --chat-template-thinking off \
  --no-tools

python3 scripts/audit_airv_result.py \
  --result "$result" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --expected-task-ids "$tasks" \
  --expected-views "$views" \
  --expected-consensus-min-votes 3 \
  --fail-on-forbidden-access \
  --output "$audit"

python3 - "$audit" <<'PY'
import json, sys
audit = json.load(open(sys.argv[1]))
if audit.get("ok") is not True:
    raise SystemExit("independent AIRV audit failed")
print(json.dumps({"scores": audit["scores"], "runtime": audit["runtime"]}, sort_keys=True))
PY

sums_tmp=$(mktemp /tmp/arc-vast-direct-airv-sums.XXXXXX)
find "$run_root" -type f ! -name SHA256SUMS -print0 | sort -z | \
  xargs -0 sha256sum >"$sums_tmp"
mv "$sums_tmp" "$run_root/SHA256SUMS"
(
  cd "$run_root"
  sha256sum -c SHA256SUMS >/dev/null
)
