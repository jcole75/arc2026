#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
remote=ubuntu@192.222.56.189
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-verified-teacher-mix-step15-20260831
guardian=$remote_bundle/scripts/guard_gh200b_qwen38_verified_teacher_mix_step15_eval_server_20260831.sh
guardian_local=$repo/scripts/guard_gh200b_qwen38_verified_teacher_mix_step15_eval_server_20260831.sh
guardian_unit=arc-gh200b-qwen38-teacher-mix-step15-arc-holdout8-direct-server-20260831.service
remote_server_root=/home/ubuntu/arc2026/eval_out/qwen38_teacher_mix_step15_arc_holdout8_direct_server_20260831
evaluation_container=qwen38-teacher-mix-step15-arc-holdout8-direct-c8-20260831
run_root=/tmp/arc-qwen38-teacher-mix-step15-arc-holdout8-direct-20260831
archive=/media/jcole75/8T/arc2026-runs/qwen38_teacher_mix_step15_arc_holdout8_direct_20260831
runner=$repo/scripts/run_arc2_direct_code_screen_v1.py
verifier_source=$repo/scripts/verify_arc2_direct_candidate_v1.py
frozen_code=/media/jcole75/8T/1aaa-2026-arc-data/work/inference_screens/qwen38-micro-sft-step15-8k-retry2-selected8-k4-v1-retry2/code
runtime_root=/tmp/arc-transformer-code-executor-runtime-copy-v1-test3
runtime_manifest=/media/jcole75/8T/1aaa-2026-arc-data/work/inference_screens/qwen38-micro-sft-step15-8k-retry2-selected8-k4-v1-retry2/screen_bundle/executor_runtime_manifest.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
task_ids=4c416de3,581f7754,62593bfd,7666fa5d,78332cb0,7b0280bc,7b3084d4,9385bd28
base_model=qwen38-transformer-code-base
adapter_model=teacher_mix_step15
base_url=http://127.0.0.1:18082
runtime_manifest_sha=06bc55a7e21ff85e46740381e92216feaa4c44e0208dc095180ebbbfd5c95075
verifier_dependency_sha=3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad
sandbox_dependency_sha=f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
guardian_started=false
tunnel_pid=

say() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$run_root/controller.log"; }
# Arguments are deliberately assembled locally and sent as one scoped command.
# shellcheck disable=SC2029
remote_cmd() { ssh "${ssh_options[@]}" "$remote" "$@"; }

production_ready() {
  remote_cmd 'curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null && curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models' |
    python3 -c 'import json,sys; data=json.load(sys.stdin)["data"]; assert data[0]["id"]=="qwen38-nvfp4" and data[0]["max_model_len"]==262144'
}

stop_tunnel() {
  if [[ -n ${tunnel_pid:-} ]] && kill -0 "$tunnel_pid" 2>/dev/null; then
    kill "$tunnel_pid" 2>/dev/null || true
    wait "$tunnel_pid" 2>/dev/null || true
  fi
  tunnel_pid=
}

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  stop_tunnel
  if [[ "$guardian_started" == true ]]; then
    remote_cmd "touch '$remote_server_root/HANDOFF_DONE'" >/dev/null 2>&1 || true
    for _ in $(seq 1 300); do
      production_ready >/dev/null 2>&1 && break
      sleep 2
    done
  fi
  if [[ $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" >"$run_root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ ! -e "$run_root" && ! -e "$archive" ]]
mkdir -p "$run_root/code" "$run_root/remote_server"
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ "$(sha256sum "$runtime_manifest" | awk '{print $1}')" == "$runtime_manifest_sha" ]]
[[ -x "$runtime_root/venv/bin/python" ]]
for name in verify_transformer_code.py verify_transformer_code_dataset_v2.py build_transformer_code_sft_v2.py; do
  cp "$frozen_code/$name" "$run_root/code/$name"
done
cp "$verifier_source" "$run_root/code/verify_arc2_direct_candidate_v1.py"
cp "$runner" "$run_root/code/run_arc2_direct_code_screen_v1.py"
[[ "$(sha256sum "$run_root/code/verify_transformer_code_dataset_v2.py" | awk '{print $1}')" == "$verifier_dependency_sha" ]]
[[ "$(sha256sum "$run_root/code/verify_transformer_code.py" | awk '{print $1}')" == "$sandbox_dependency_sha" ]]
ruff check "$run_root/code/run_arc2_direct_code_screen_v1.py" "$run_root/code/verify_arc2_direct_candidate_v1.py"
"$runtime_root/venv/bin/python" -m py_compile "$run_root/code/run_arc2_direct_code_screen_v1.py" "$run_root/code/verify_arc2_direct_candidate_v1.py"

python3 - "$run_root/PREFLIGHT.json" "$challenges" "$task_ids" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

output, challenges_path, task_csv = sys.argv[1:]
task_ids = task_csv.split(",")
challenges = json.loads(Path(challenges_path).read_text())
prompt_tokens = {
    "4c416de3": 6599,
    "581f7754": 3551,
    "62593bfd": 8157,
    "7666fa5d": 2671,
    "78332cb0": 1747,
    "7b0280bc": 5715,
    "7b3084d4": 3623,
    "9385bd28": 3815,
}
assert list(prompt_tokens) == task_ids
assert set(task_ids).issubset(challenges)
assert max(prompt_tokens.values()) + 7936 <= 16384
Path(output).write_text(json.dumps({
    "status": "PASS",
    "selection": "exact first8 challenge-only tasks from the prior untouched13 panel",
    "selection_used_solutions": False,
    "task_ids": task_ids,
    "prompt_tokens_by_task": prompt_tokens,
    "max_prompt_tokens": max(prompt_tokens.values()),
    "max_completion_tokens": 7936,
    "context_limit": 16384,
    "minimum_margin_tokens": 16384 - max(prompt_tokens.values()) - 7936,
    "challenge_sha256": hashlib.sha256(Path(challenges_path).read_bytes()).hexdigest(),
}, indent=2, sort_keys=True) + "\n")
PY

say 'verifying sole GH200 ownership and exact idle production server'
production_ready
# The single-quoted command is intentionally expanded only by the remote shell.
# shellcheck disable=SC2016
remote_cmd 'metrics=$(curl -fsS http://127.0.0.1:8000/metrics); test "$(printf "%s\n" "$metrics" | awk '\''/^vllm:num_requests_running\{/ {s+=$NF} END {print s+0}'\'')" = 0; test "$(printf "%s\n" "$metrics" | awk '\''/^vllm:num_requests_waiting\{/ {s+=$NF} END {print s+0}'\'')" = 0'
scp "${ssh_options[@]}" "$guardian_local" "$remote:$guardian"
local_guardian_sha=$(sha256sum "$guardian_local" | awk '{print $1}')
[[ "$(remote_cmd "sha256sum '$guardian'" | awk '{print $1}')" == "$local_guardian_sha" ]]

say 'starting one scoped BF16 server with matched base and teacher-mix adapter aliases'
remote_cmd "systemd-run --user --unit='$guardian_unit' --collect --property=TimeoutStartSec=7200 --setenv=QWEN38_TEACHER_MIX_EVAL_ROOT='$remote_server_root' --setenv=QWEN38_TEACHER_MIX_EVAL_CONTAINER='$evaluation_container' --setenv=QWEN38_TEACHER_MIX_EVAL_UNIT='$guardian_unit' /bin/bash '$guardian'"
guardian_started=true
for _ in $(seq 1 600); do
  if remote_cmd "test -f '$remote_server_root/SERVER_READY'"; then break; fi
  remote_cmd "test ! -f '$remote_server_root/FAILED'"
  sleep 2
done
remote_cmd "test -f '$remote_server_root/SERVER_READY'"
scp -r "${ssh_options[@]}" "$remote:$remote_server_root/." "$run_root/remote_server/"

say 'opening localhost-only tunnel'
ssh "${ssh_options[@]}" -N -L 18082:127.0.0.1:8000 "$remote" &
tunnel_pid=$!
for _ in $(seq 1 60); do
  curl -fsS --max-time 3 "$base_url/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS --max-time 3 "$base_url/health" >/dev/null

run_arm() {
  local name=$1 model=$2
  say "running challenge-only generation then host-side scoring for $name"
  "$runtime_root/venv/bin/python" "$run_root/code/run_arc2_direct_code_screen_v1.py" \
    --challenges "$challenges" --solutions "$solutions" --task-ids "$task_ids" \
    --base-url "$base_url" --model "$model" --output-dir "$run_root/$name" \
    --verifier "$run_root/code/verify_arc2_direct_candidate_v1.py" \
    --verifier-python "$runtime_root/venv/bin/python" \
    --executor-runtime-manifest "$runtime_manifest" \
    --expected-runtime-manifest-sha256 "$runtime_manifest_sha" \
    --expected-verifier-sha256 "$verifier_dependency_sha" \
    --expected-sandbox-sha256 "$sandbox_dependency_sha" \
    --samples-per-task 4 --concurrency 8 --max-tokens 7936 --seed 20260831 \
    --request-timeout 900 --request-retries 2 --candidate-timeout 2 --candidate-memory-mb 2048
}

run_arm base "$base_model"
run_arm adapter "$adapter_model"

say 'restoring exact production server before comparison and archive'
stop_tunnel
remote_cmd "touch '$remote_server_root/HANDOFF_DONE'"
for _ in $(seq 1 300); do
  if production_ready; then guardian_started=false; break; fi
  sleep 2
done
production_ready
scp -r "${ssh_options[@]}" "$remote:$remote_server_root/." "$run_root/remote_server/"

python3 - "$run_root" <<'PY'
import json
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
base = json.loads((root / "base/summary.json").read_text())
adapter = json.loads((root / "adapter/summary.json").read_text())
assert base["status"] == adapter["status"] == "COMPLETE"
assert base["task_ids"] == adapter["task_ids"]
assert base["challenge_sha256"] == adapter["challenge_sha256"]
def lane(summary, key):
    return summary["normalized"]["solve_at_k"][key]
deltas = {}
for key in ("1", "2", "4"):
    a, b = lane(adapter, key), lane(base, key)
    deltas[key] = {
        "official_task_macro_points": a["official_task_macro_points"] - b["official_task_macro_points"],
        "exact_tasks": a["exact_tasks"] - b["exact_tasks"],
        "query_hits": a["query_hits"] - b["query_hits"],
    }
positive = any(
    deltas[key][metric] > 0
    for key in ("1", "2", "4")
    for metric in ("official_task_macro_points", "exact_tasks", "query_hits")
)
no_material_regression = (
    deltas["2"]["official_task_macro_points"] >= 0
    and deltas["4"]["official_task_macro_points"] >= 0
)
contract_ok = adapter["normalized"]["rates"]["contract_ok"] >= 0.80
comparison = {
    "schema_version": "qwen38-teacher-mix-step15-arc-holdout8-direct-comparison-v1",
    "status": "COMPLETE",
    "created_unix": time.time(),
    "interpretation": "Difficulty-oriented label-free eight-task ARC-2 gate; directional, not an unbiased score estimate.",
    "base": base,
    "adapter": adapter,
    "delta_normalized": deltas,
    "promotion_gates": {
        "positive_actual_arc_coverage": positive,
        "no_top2_or_solve4_official_regression": no_material_regression,
        "normalized_contract_rate_at_least_0_80": contract_ok,
        "protocol_clean": True,
    },
}
comparison["decision"] = (
    "PROMOTE_TO_CONFIRM15_PAIRED_GATE"
    if all(comparison["promotion_gates"].values())
    else "REJECT_STEP15_FOR_ARC_DEPLOYMENT"
)
(root / "COMPARISON.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
print(json.dumps({"decision": comparison["decision"], "deltas": deltas}, sort_keys=True))
PY

printf 'utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$run_root/EVALUATION_COMPLETE"
mkdir -p "$(dirname "$archive")"
cp -a "$run_root" "$archive"
# SHA256SUMS does not exist when find starts and is explicitly excluded.
# shellcheck disable=SC2094
(cd "$archive" && find . -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nsha256sums_sha256=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')" >"$archive/AUDIT_COMPLETE"
chmod -R a-w "$archive"
say 'paired actual-ARC direct-code gate terminal, audited, and immutable'
