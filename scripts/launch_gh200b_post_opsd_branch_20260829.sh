#!/usr/bin/env bash
set -Eeuo pipefail

[[ $# -eq 1 ]] || { printf 'usage: %s DECISION_JSON\n' "$0" >&2; exit 2; }

decision=$1
repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opsd-curve-20260829
plan=$repo/docs/experiments/qwen38_opsd_learning_curve_dev8_plan_20260829.json
panel=$repo/docs/experiments/qwen38_opsd_structured_skill_dev8_panel_20260829.json
trainer=$bundle/train_qwen35_arc_opsd_lora.py
helper=$bundle/train_qwen35_arc_text_lora.py
audit_opsd=$repo/scripts/audit_qwen38_opsd_dev8.py
runner=$repo/scripts/run_nvarc_opencode_fallback.py
protocol_runtime=$repo/scripts/eval_opencode_precommit_reconcile_arc2.py
score_opencode=$repo/scripts/independent_rescore_opencode_records.py
sandbox_audit=$repo/scripts/audit_opencode_sandbox_run.py
runtime_tool=$repo/src/modules/arc_tools.py
opencode_harness=$repo/src/modules/opencode_arc_runner.py
ensemble_runtime=$repo/src/modules/nvarc_opencode_ensemble.py
training_challenges=$repo/data/arc-agi-2_training_challenges.json
training_solutions=$repo/data/arc-agi-2_training_solutions.json
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
production_container=qwen38-nvfp4-opencode-taskgroup-c30
opsd_root=$repo/eval_out/qwen38_bf16_opsd_curve_seed20260830_dev8_5_15_50_gh200b_20260829
status_root=$repo/eval_out/qwen38_bf16_opsd_post_pair_conditional_gh200b_20260829
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
expected_plan_sha=7ad7db111b72eff02f32abb224eca2720db55184d6c07f0a68a0d058870bea4e
expected_panel_sha=f85860b432c3827c0669133084de5e74a132138dfc5627838beb3ed52a268dd4
expected_challenges_sha=779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5
expected_solutions_sha=9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9
expected_runner_sha=149f801624688b8f9a2b827b80e7a4649932d6f15539ee626e30f8f9d0f72339
expected_protocol_runtime_sha=92a92f41edca245f0f2d815bfda3cc0a8f02cf0e734808fe958b7c0f4c7f5c49
expected_score_opencode_sha=02556ef754c35872dd3c50a8c74794c1fbf38c4fc1ed01f7645d880b7b553da3
expected_sandbox_audit_sha=87dad340a0de270a4c223dce2e0da2e37191c5067bc72729737f84968f501a37
expected_runtime_tool_sha=59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3
expected_opencode_harness_sha=1ab611bed192ba543405f4895e1694ee342359b03be1ef5554477bdfafdcf35f
expected_ensemble_runtime_sha=11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7
expected_dev='ff72ca3e,12422b43,31adaf00,88207623,dae9d2b5,3428a4f5,9110e3c5,1cf80156'
branch=
branch_root=
lora_container=
production_was_running=0

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

restore_production() {
  [[ "$production_was_running" == 1 ]] || return 0
  sudo -n docker inspect "$production_container" >/dev/null 2>&1 || return 1
  if [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" != true ]]; then
    say "restoring preserved production vLLM"
    sudo -n docker start "$production_container" >/dev/null
  fi
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      local id
      id=$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true)
      [[ "$id" == qwen38-nvfp4 ]] && { say "production vLLM restored"; return 0; }
    fi
    sleep 2
  done
  say "production vLLM rollback did not become healthy" >&2
  return 1
}

stop_lora_server() {
  [[ -n "$lora_container" ]] || return 0
  if sudo -n docker inspect "$lora_container" >/dev/null 2>&1; then
    sudo -n docker logs "$lora_container" >"$branch_root/lora_server.log" 2>&1 || true
    if [[ "$(sudo -n docker inspect "$lora_container" --format '{{.State.Running}}')" == true ]]; then
      sudo -n docker stop --time 60 "$lora_container" >/dev/null
    fi
  fi
}

on_exit() {
  local rc=$?
  [[ -z "$lora_container" ]] || stop_lora_server || true
  if [[ "$rc" -ne 0 && -n "$branch_root" && -d "$branch_root" ]]; then
    printf 'branch_failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$branch_root/BRANCH_FAILED" 2>/dev/null || true
  fi
  restore_production || true
  if [[ "$rc" -ne 0 ]]; then
    mkdir -p "$status_root" 2>/dev/null || true
    printf 'branch_dispatch_failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$status_root/BRANCH_FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
exec 9>"$repo/eval_out/.gh200b-post-opsd-branch.lock"
flock -n 9 || { say 'post-OPSD branch lock held; refusing duplicate' >&2; exit 11; }
[[ -s "$decision" ]]
[[ -s "$plan" && "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ -s "$panel" && "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ -s "$training_challenges" && "$(sha256sum "$training_challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ -s "$training_solutions" && "$(sha256sum "$training_solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$trainer" && -s "$helper" && -s "$audit_opsd" && -s "$runner" ]]
[[ -s "$protocol_runtime" && -s "$score_opencode" && -s "$sandbox_audit" ]]
[[ -s "$runtime_tool" && -s "$opencode_harness" && -s "$ensemble_runtime" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$expected_runner_sha" ]]
[[ "$(sha256sum "$protocol_runtime" | awk '{print $1}')" == "$expected_protocol_runtime_sha" ]]
[[ "$(sha256sum "$score_opencode" | awk '{print $1}')" == "$expected_score_opencode_sha" ]]
[[ "$(sha256sum "$sandbox_audit" | awk '{print $1}')" == "$expected_sandbox_audit_sha" ]]
[[ "$(sha256sum "$runtime_tool" | awk '{print $1}')" == "$expected_runtime_tool_sha" ]]
[[ "$(sha256sum "$opencode_harness" | awk '{print $1}')" == "$expected_opencode_harness_sha" ]]
[[ "$(sha256sum "$ensemble_runtime" | awk '{print $1}')" == "$expected_ensemble_runtime_sha" ]]
PYTHONPATH="$repo:$repo/scripts" python3 - <<'PY'
import eval_opencode_precommit_reconcile_arc2 as protocol
from src.modules import nvarc_opencode_ensemble, opencode_arc_runner  # noqa: F401

if protocol.ARC2_AGENT_SKILL_VERSION != "arc2-executable-induction-v1":
    raise SystemExit("ARC-2 skill runtime version mismatch")
if len(str(protocol.ARC2_AGENT_SKILL_SHA256)) != 64:
    raise SystemExit("ARC-2 skill runtime digest missing")
PY

branch=$(python3 - "$decision" "$expected_plan_sha" "$expected_dev" <<'PY'
import json, re, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
expected_plan, expected_dev = sys.argv[2:]
if data.get("protocol") != "qwen38-opsd-post-pair-conditional-b1":
    raise SystemExit("decision protocol mismatch")
if data.get("plan_sha256") != expected_plan:
    raise SystemExit("decision plan hash mismatch")
if data.get("dev_task_ids") != expected_dev.split(","):
    raise SystemExit("decision dev panel mismatch")
if int(data.get("split_seed", -1)) != 20260829:
    raise SystemExit("decision split seed mismatch")
if sorted(int(v) for v in data.get("training_seeds", [])) != [20260829, 20260830]:
    raise SystemExit("decision seed set mismatch")
if not re.fullmatch(r"[0-9a-f]{64}", str(data.get("pair_comparison_sha256", ""))):
    raise SystemExit("decision lacks pair comparison digest")
branches = {
    "third_seed": "inconclusive_requires_third_training_seed",
    "extended_curve": "endpoint_peak_requires_extended_curve",
    "selected_lora_opencode_gate": "consensus_candidate_requires_label_safe_opencode_gate",
    "structured_skill_replicate": "no_opsd_checkpoint_beats_base",
}
branch = str(data.get("branch") or "")
if branch not in branches or data.get("decision_status") != branches[branch]:
    raise SystemExit("decision branch/status policy mismatch")
checkpoint = data.get("selected_checkpoint")
if branch == "selected_lora_opencode_gate":
    if int(checkpoint) not in (5, 15):
        raise SystemExit("LoRA gate must select step 5 or 15")
elif checkpoint is not None:
    raise SystemExit("non-LoRA branch unexpectedly selects a checkpoint")
print(branch)
PY
)
decision_sha=$(sha256sum "$decision" | awk '{print $1}')
mkdir -p "$status_root"
printf 'decision_sha256=%s\nbranch=%s\naccepted_at=%s\n' "$decision_sha" "$branch" "$(date -Is)" \
  >"$status_root/BRANCH_ACCEPTED"
say "accepted gated branch=$branch decision_sha=$decision_sha"

if sudo -n docker inspect "$production_container" >/dev/null 2>&1 &&
   [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" == true ]]; then
  production_was_running=1
fi

assert_no_active_work() {
  if pgrep -af 'train_qwen35_arc_opsd_lora\.py|run_nvarc_opencode_fallback\.py|orchestrate_opencode_experiment_queue\.py|eval_qwen38_opsd_merged_adapter_dev8\.py' |
      grep -v 'pgrep -af' | grep -v "$BASHPID" | grep -q .; then
    say 'active evaluator/trainer remains; refusing scoped branch' >&2
    return 1
  fi
}

stop_for_training() {
  assert_no_active_work
  if [[ "$production_was_running" == 1 ]]; then
    say "stopping only preserved production container for BF16 training"
    sudo -n docker stop --time 60 "$production_container" >/dev/null
  fi
  for _ in $(seq 1 90); do
    local pids
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
      sed '/^[[:space:]]*$/d' || true)
    [[ -z "$pids" ]] && return 0
    sleep 2
  done
  local pids
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
    sed '/^[[:space:]]*$/d' || true)
  [[ -z "$pids" ]] || { say "unexpected GPU process after stop: $pids" >&2; return 1; }
}

prepare_root() {
  branch_root=$1
  [[ "$branch_root" == "$repo/eval_out/"* && ! -e "$branch_root" ]] || {
    say "stale branch root; refusing overwrite: $branch_root" >&2
    return 1
  }
  mkdir -p "$branch_root"
  printf '%s\n' "$(date -Is)" >"$branch_root/QUEUED"
}

common_provenance() {
  local root=$1
  {
    printf 'generated_at=%s\nhost=%s\ndecision_sha256=%s\nbranch=%s\n' \
      "$(date -Is)" "$(hostname)" "$decision_sha" "$branch"
    printf 'plan_sha256=%s\npanel_sha256=%s\nchallenges_sha256=%s\nsolutions_sha256=%s\n' \
      "$expected_plan_sha" "$expected_panel_sha" "$expected_challenges_sha" "$expected_solutions_sha"
    printf 'dev_task_ids=%s\nsplit_seed=20260829\nquery_labels_used_for_training=false\n' "$expected_dev"
    printf 'dispatcher_sha256=%s\n' "$(sha256sum "$0" | awk '{print $1}')"
    sha256sum "$trainer" "$helper" "$audit_opsd" "$runner" "$protocol_runtime" \
      "$score_opencode" "$sandbox_audit" "$runtime_tool" "$opencode_harness" \
      "$ensemble_runtime" "$training_challenges" "$training_solutions" "$panel" "$plan"
  } >"$root/PROVENANCE_START.txt"
}

finish_root() {
  local root=$1
  find "$root" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE \
    ! -name BRANCH_COMPLETE ! -name BRANCH_FAILED -print0 |
    sort -z | xargs -0 sha256sum >"$root/SHA256SUMS"
  (cd "$root" && sha256sum -c --quiet SHA256SUMS)
  printf '%s\n' "$(date -Is)" >"$root/AUDIT_COMPLETE"
  printf '%s\n' "$(date -Is)" >"$root/BRANCH_COMPLETE"
  printf 'branch=%s\nroot=%s\ncompleted_at=%s\n' "$branch" "$root" "$(date -Is)" \
    >"$status_root/BRANCH_COMPLETE"
  say "audited branch root: $root"
}

run_curve() {
  local root=$1 seed=$2 checkpoints=$3 kind=$4
  prepare_root "$root"
  common_provenance "$root"
  printf 'branch_kind=%s\nseed=%s\ncheckpoints=%s\n' "$kind" "$seed" "$checkpoints" >>"$root/PROVENANCE_START.txt"
  printf 'fresh_model_from_base=true\noptimizer_state_resume_supported=false\n' >>"$root/PROVENANCE_START.txt"
  if [[ "$kind" == extended_curve ]]; then
    printf 'extension_semantics=fresh_base_rerun_updates_1_to_100;step50_is_boundary_not_optimum\n' >>"$root/PROVENANCE_START.txt"
  else
    printf 'extension_semantics=fresh_independent_training_seed_same_frozen_dev8\n' >>"$root/PROVENANCE_START.txt"
  fi
  stop_for_training
  printf '%s\n' "$(date -Is)" >"$root/HANDOFF_READY"
  printf '%s\n' "$(date -Is)" >"$root/STARTED"
  printf '%s\n' "$BASHPID" >"$root/branch.pid"
  say "running OPSD branch=$kind seed=$seed checkpoints=$checkpoints"
  PYTHONPATH="$bundle" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$venv/bin/python" -u "$trainer" \
    --model-path "$model" --challenges "$training_challenges" --solutions "$training_solutions" \
    --output-dir "$root" --seed "$seed" --split-seed 20260829 \
    --eval-fraction 0.15 --eval-task-limit 8 --train-task-limit 128 --train-views 1 \
    --max-length 8192 --eval-max-new-tokens 2048 --rollout-max-new-tokens 512 \
    --rollout-temperature 0.7 --rollout-top-p 0.95 --teacher-top-k 32 \
    --distill-temperature 1.0 --checkpoints "$checkpoints" --learning-rate 1e-5 \
    --lora-r 16 --lora-alpha 32 --lora-dropout 0 --max-inference-batch-size 2 \
    --batch-memory-fraction 0.98 --inference-probe-new-tokens 64 \
    2>&1 | tee "$root/run.log"
  python3 - "$root/run.json" "$root/protocol.json" "$checkpoints" "$seed" "$expected_dev" <<'PY'
import json, sys
from pathlib import Path
run = json.loads(Path(sys.argv[1]).read_text())
protocol = json.loads(Path(sys.argv[2]).read_text())
checkpoints = [int(v) for v in sys.argv[3].split(",") if v]
seed = int(sys.argv[4])
dev = sys.argv[5].split(",")
if run.get("status") != "complete" or run.get("query_labels_used_for_training") is not False:
    raise SystemExit("OPSD run is incomplete or not label-safe")
if run.get("dev_task_ids") != dev or set(run.get("train_task_ids", [])) & set(dev):
    raise SystemExit("OPSD train/dev panel integrity failed")
if protocol.get("query_labels_used_for_training") is not False:
    raise SystemExit("OPSD protocol is not label-safe")
if int((protocol.get("args") or {}).get("seed", -1)) != seed:
    raise SystemExit("OPSD seed mismatch")
if [int(v) for v in protocol.get("checkpoints", [])] != checkpoints:
    raise SystemExit("OPSD checkpoints mismatch")
if [int(row.get("update", -1)) for row in run.get("trace", [])] != list(range(1, max(checkpoints) + 1)):
    raise SystemExit("OPSD trace is not cumulative")
if set(run.get("evaluations", {})) != {"0", *(str(v) for v in checkpoints)}:
    raise SystemExit("OPSD evaluations mismatch")
for value in run["evaluations"].values():
    if int(value.get("tasks", 0)) != 8 or int(value.get("rows", 0)) != 11:
        raise SystemExit("OPSD evaluation panel mismatch")
print("OPSD branch integrity gate passed")
PY
  python3 "$audit_opsd" --run "$root/run.json" --protocol "$root/protocol.json" \
    --output "$root/independent_audit.json"
  python3 - "$root/independent_audit.json" "$checkpoints" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
checkpoints = [int(v) for v in sys.argv[2].split(",") if v]
if report.get("status") != "passed" or report.get("dev_query_count") != 11:
    raise SystemExit("independent OPSD audit failed")
if sorted(int(v) for v in report.get("evaluations", {}) if v != "0") != checkpoints:
    raise SystemExit("independent OPSD audit checkpoint mismatch")
print("independent OPSD audit passed")
PY
  restore_production
  finish_root "$root"
}

make_empty() {
  python3 - "$training_challenges" "$1" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
empty = {task: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in value.get("test", [])]
         for task, value in data.items()}
Path(sys.argv[2]).write_text(json.dumps(empty, sort_keys=True) + "\n")
PY
}

run_opencode() {
  local root=$1 model_id=$2 variant=$3 kind=$4
  prepare_root "$root"
  common_provenance "$root"
  printf 'branch_kind=%s\nmodel_id=%s\nopencode_variant=%s\n' "$kind" "$model_id" "$variant" >>"$root/PROVENANCE_START.txt"
  make_empty "$root/empty_nvarc.json"
  printf '%s\n' "$(date -Is)" >"$root/HANDOFF_READY"
  printf '%s\n' "$(date -Is)" >"$root/STARTED"
  printf '%s\n' "$BASHPID" >"$root/branch.pid"
  assert_no_active_work
  assert_endpoint_healthy "$model_id"
  say "running label-safe OpenCode branch=$kind"
  env PYTHONPATH="$repo" python3 -u "$runner" \
    --challenges "$training_challenges" --nvarc-submission "$root/empty_nvarc.json" \
    --output "$root/submission.json" --records-output "$root/records.json" \
    --scratch-root "$root/scratch" --base-url http://127.0.0.1:8000 --model-id "$model_id" \
    --opencode-variant "$variant" --progressive-repair-opencode-variant "$variant" \
    --context-size 65536 --output-limit 32768 --stage-timeout 1800 \
    --max-unmodified-solver-steps 10 --structured-synthesis-prompt --detailed-training-feedback \
    --no-write-rescue-timeout 0 --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
    --reconcile-output-limit 12288 --reconcile-timeout 900 --precommit-reasoning-budget 8192 \
    --precommit-output-limit 1 --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
    --final-candidate-reasoning-budget 2048 --airv-mode single --single-code-only \
    --code-only-phase2-prompt --job-order visible-sjf --concurrency 8 --deadline-seconds 7200 \
    --final-buffer-seconds 60 --task-panel-manifest "$panel" --task-panel dev \
    --prompt-only-test-inputs --stop-on-training-pass --opencode-bin /home/ubuntu/.opencode/bin/opencode \
    --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated \
    2>&1 | tee "$root/run.log"
  [[ -s "$root/records.json" && -s "$root/submission.json" ]]
  python3 "$score_opencode" --records "$root/records.json" --solutions "$training_solutions" \
    --output "$root/independent_score.json"
  python3 "$sandbox_audit" --records "$root/records.json" --challenges "$training_challenges" \
    --scratch-root "$root/scratch" --runtime-tool "$runtime_tool" --output "$root/sandbox_audit.json"
  python3 - "$root/independent_score.json" "$root/sandbox_audit.json" <<'PY'
import json, sys
score = json.load(open(sys.argv[1]))
audit = json.load(open(sys.argv[2]))
if score.get("task_count") != 8 or score.get("query_count") != 11:
    raise SystemExit("OpenCode dev panel mismatch")
if score.get("protocol_clean_tasks") != 8 or score.get("successful_forbidden_executions") != 0:
    raise SystemExit("OpenCode protocol gate failed")
if audit.get("clean") is not True:
    raise SystemExit("OpenCode sandbox audit failed")
print("label-safe OpenCode branch audit passed")
PY
}

assert_endpoint_healthy() {
  local expected_model_id=$1
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
    python3 -c 'import json,sys; expected=sys.argv[1]; ids={str(row.get("id")) for row in json.load(sys.stdin).get("data", [])}; raise SystemExit(0 if expected in ids else 1)' \
      "$expected_model_id"
  if [[ "$expected_model_id" == qwen38-nvfp4 ]]; then
    [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" == true ]]
  elif [[ "$expected_model_id" == opsd ]]; then
    [[ -n "$lora_container" ]]
    [[ "$(sudo -n docker inspect "$lora_container" --format '{{.State.Running}}')" == true ]]
  else
    say "unsupported endpoint model id: $expected_model_id" >&2
    return 1
  fi
}

start_lora() {
  local step=$1
  local name=qwen38-opsd-lora-gate-step$step-20260829
  local adapter=$opsd_root/step_$step
  [[ -s "$adapter/adapter_model.safetensors" && -s "$adapter/adapter_config.json" ]]
  sudo -n docker inspect "$name" >/dev/null 2>&1 && {
    say "stale LoRA server container exists; refusing overwrite: $name" >&2
    return 1
  }
  lora_container=$name
  stop_for_training
  say "starting scoped vLLM LoRA gate server $name"
  sudo -n docker run -d --name "$name" --gpus all --ipc=host --network host \
    -v "$model:/models/Qwen3.8-27B:ro" -v "$adapter:/models/opsd_adapter:ro" \
    vllm/vllm-openai:v0.27.1 \
    --model /models/Qwen3.8-27B --dtype bfloat16 \
    --served-model-name qwen38-opsd-step$step \
    --enable-lora --lora-modules opsd=/models/opsd_adapter --max-lora-rank 16 --max-loras 1 \
    --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 16384 \
    --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 --language-model-only >/dev/null
  for _ in $(seq 1 300); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      if curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
          python3 -c 'import json,sys; ids={x.get("id") for x in json.load(sys.stdin).get("data",[])}; raise SystemExit(0 if "opsd" in ids or any("qwen38-opsd-step" in str(x) for x in ids) else 1)'; then
        return 0
      fi
    fi
    sleep 2
  done
  say "scoped LoRA vLLM server did not become healthy" >&2
  return 1
}

case "$branch" in
  third_seed)
    run_curve "$repo/eval_out/qwen38_bf16_opsd_curve_seed20260831_dev8_5_15_50_gh200b_20260829" \
      20260831 5,15,50 third_seed
    ;;
  extended_curve)
    run_curve "$repo/eval_out/qwen38_bf16_opsd_curve_seed20260830_dev8_5_15_50_75_100_gh200b_20260829" \
      20260830 5,15,50,75,100 extended_curve
    ;;
  selected_lora_opencode_gate)
    checkpoint=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_checkpoint"])' "$decision")
    root=$repo/eval_out/qwen38_opsd_selected_lora_opencode_gate_step$checkpoint-dev8-gh200b-20260829
    start_lora "$checkpoint"
    run_opencode "$root" opsd xhigh selected_lora_opencode_gate
    stop_lora_server
    restore_production
    finish_root "$root"
    ;;
  structured_skill_replicate)
    root=$repo/eval_out/qwen38_structured_skill_replicate_dev8_gh200b_20260829
    run_opencode "$root" qwen38-nvfp4 xhigh structured_skill_replicate
    finish_root "$root"
    ;;
esac
