#!/usr/bin/env bash
set -Eeuo pipefail

# Matched label-safe OpenCode confirmation of the already selected seed-20260830
# OPSD step-5 adapter.  This launcher is deliberately serial: the archived
# selected topology supports one dynamic-LoRA endpoint with max_loras=1, so a
# BF16 base control and the LoRA arm are evaluated one at a time at the exact
# max-num-seqs=8 serving topology.  The control and LoRA use the same frozen
# executable-induction prompt and runner settings; only the adapter changes.

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opsd-step5-independent8-20260830
eval_out=$repo/eval_out
panel=$bundle/docs/experiments/qwen38_opsd_step5_independent8_panel_20260830.json
plan=$bundle/docs/experiments/qwen38_opsd_step5_independent8_bf16_c8_plan_20260830.json
settings=$bundle/docs/experiments/qwen38_opsd_step5_independent8_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
adapter=/home/ubuntu/arc2026/eval_out/qwen38_opsd_selected_adapter_seed20260830_20260830/step_5
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
finalizer=$bundle/scripts/finalize_remote_gh200a_qwen38_opsd_step5_independent8_20260830.sh
static_audit=$bundle/scripts/audit_arc2_skill_v2_code.py
score_opencode=$bundle/scripts/independent_rescore_opencode_records.py
sandbox_audit=$bundle/scripts/audit_opencode_sandbox_run.py
runtime_tool=$bundle/src/modules/arc_tools.py
protocol_runtime=$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py
production_container=qwen38-opencode-precommit-fixed-c30
control_root=$eval_out/qwen38_opsd_step5_independent8_control_bf16_c8_gh200a_20260830
lora_root=$eval_out/qwen38_opsd_step5_independent8_lora_step5_bf16_c8_gh200a_20260830
status_file=$eval_out/qwen38_opsd_step5_independent8_ab.status
complete_marker=$eval_out/qwen38_opsd_step5_independent8_ab.COMPLETE
failed_marker=$eval_out/qwen38_opsd_step5_independent8_ab.FAILED
lock_file=$eval_out/.gh200a-opsd-step5-independent8.lock

expected_panel_sha=440ebe4a7a234afad3cc362aec3ab6e07db4df3ee2d84f690ad9352df6a9ae4b
expected_plan_sha=7657000b45b6b37a39346ffab2ed5b64d8bddd1f315f6b32288b00de50e63606
expected_settings_sha=1f7e9b5dc04191cd171b6ab7077f72e3fbb3c20c833b39a15733741887a88166
expected_challenges_sha=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
expected_solutions_sha=ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58
expected_adapter_sha=faac1d17509a13df218773d5beb792397c09b48d35f011c5f14c6df7911d3f3e
expected_adapter_config_sha=4bccf0f95637ce15e6cf3089907251ff4d39765ec019dee9c13ad6c3ac49b30f

active_container=
active_root=
production_was_running=0
control_status=99
lora_status=99
finalizer_status=99

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

assert_no_other_arc_processes() {
  local hit
  hit=$(pgrep -af '[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py|[t]rain_qwen35_arc_opsd_lora\.py|[e]val_qwen38_opsd_merged_adapter_dev8\.py' || true)
  if [[ -n "$hit" ]]; then
    say "another ARC evaluator/trainer is active; refusing handoff: $hit" >&2
    return 1
  fi
}

gpu_processes() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null |
    sed '/^[[:space:]]*$/d' || true
}

stop_production() {
  assert_no_other_arc_processes
  if ! sudo -n docker inspect "$production_container" >/dev/null 2>&1; then
    say "preserved production container is missing: $production_container" >&2
    return 1
  fi
  if [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" == true ]]; then
    say "stopping only preserved production container for BF16 c8 arm"
    sudo -n docker stop --time 60 "$production_container" >/dev/null
  fi
  for _ in $(seq 1 90); do
    [[ -z "$(gpu_processes)" ]] && return 0
    sleep 2
  done
  local pids
  pids=$(gpu_processes)
  [[ -z "$pids" ]] || { say "unexpected GPU process after scoped stop: $pids" >&2; return 1; }
}

restore_production() {
  [[ "$production_was_running" == 1 ]] || return 0
  sudo -n docker inspect "$production_container" >/dev/null 2>&1 || {
    say "cannot restore missing production container: $production_container" >&2
    return 1
  }
  if [[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}')" != true ]]; then
    say "restoring preserved production vLLM container"
    sudo -n docker start "$production_container" >/dev/null
  fi
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      if curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models |
          python3 -c 'import json,sys; ids={str(x.get("id")) for x in json.load(sys.stdin).get("data",[])}; raise SystemExit(0 if "qwen38-nvfp4" in ids else 1)' 2>/dev/null; then
        say "production vLLM restored and qwen38-nvfp4 is served"
        return 0
      fi
    fi
    sleep 2
  done
  say "production vLLM rollback did not become healthy" >&2
  return 1
}

stop_active_server() {
  [[ -n "$active_container" ]] || return 0
  local name=$active_container root=$active_root
  if sudo -n docker inspect "$name" >/dev/null 2>&1; then
    if [[ -n "$root" && -d "$root" ]]; then
      sudo -n docker logs "$name" >"$root/server.log" 2>&1 || true
      curl -fsS --max-time 5 http://127.0.0.1:8000/metrics >"$root/metrics_end.prom" 2>/dev/null || true
    fi
    if [[ "$(sudo -n docker inspect "$name" --format '{{.State.Running}}')" == true ]]; then
      say "stopping scoped BF16 server container $name"
      sudo -n docker stop --time 60 "$name" >/dev/null
    fi
  fi
  active_container=
  active_root=
}

on_exit() {
  local rc=$?
  stop_active_server || true
  restore_production || true
  if [[ $rc -eq 0 ]]; then
    printf 'control_status=%s\nlora_status=%s\nfinalizer_status=%s\nfinished_at=%s\n' \
      "$control_status" "$lora_status" "$finalizer_status" "$(date -Is)" >"$status_file"
  else
    printf 'status=failed\ncontrol_status=%s\nlora_status=%s\nfinalizer_status=%s\nfailed_at=%s\nrc=%s\n' \
      "$control_status" "$lora_status" "$finalizer_status" "$(date -Is)" "$rc" >"$status_file" 2>/dev/null || true
    printf '%s\n' "$(date -Is)" >"$failed_marker" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
mkdir -p "$eval_out"
exec 9>"$lock_file"
flock -n 9 || { say 'step5 independent8 launcher lock is held; refusing duplicate'; exit 11; }

[[ -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -x "$runner" && -x "$finalizer" && -s "$static_audit" && -s "$score_opencode" && -s "$sandbox_audit" ]]
[[ -s "$panel" && "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ -s "$plan" && "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ -s "$settings" && "$(sha256sum "$settings" | awk '{print $1}')" == "$expected_settings_sha" ]]
[[ -s "$challenges" && "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ -s "$solutions" && "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ -s "$model/SNAPSHOT_COMPLETE.json" ]]
[[ -s "$adapter/adapter_model.safetensors" && "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == "$expected_adapter_sha" ]]
[[ -s "$adapter/adapter_config.json" && "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == "$expected_adapter_config_sha" ]]
[[ ! -e "$control_root" && ! -e "$lora_root" && ! -e "$complete_marker" ]]
[[ -x /home/ubuntu/.opencode/bin/opencode && -x /usr/bin/bwrap ]]

python3 - "$panel" "$plan" "$settings" "$challenges" "$expected_panel_sha" "$expected_plan_sha" "$expected_settings_sha" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

(
    panel_path,
    plan_path,
    settings_path,
    challenges_path,
    expected_panel_sha,
    expected_plan_sha,
    expected_settings_sha,
) = sys.argv[1:]
panel_path = Path(panel_path)
plan_path = Path(plan_path)
settings_path = Path(settings_path)
challenges_path = Path(challenges_path)
panel = json.loads(panel_path.read_text())
plan = json.loads(plan_path.read_text())
settings = json.loads(settings_path.read_text())
challenges = json.loads(challenges_path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
if sha(panel_path) != expected_panel_sha or sha(plan_path) != expected_plan_sha:
    raise SystemExit("panel/plan hash mismatch")
if sha(settings_path) != expected_settings_sha:
    raise SystemExit("settings hash mismatch")
if sha(challenges_path) != panel.get("source", {}).get("sha256"):
    raise SystemExit("panel source challenge hash mismatch")
ids = [str(value) for value in panel.get("dev_task_ids") or []]
expected = [
    "4c416de3",
    "581f7754",
    "62593bfd",
    "7666fa5d",
    "78332cb0",
    "7b0280bc",
    "7b3084d4",
    "9385bd28",
]
if ids != expected or len(set(ids)) != 8 or any(value not in challenges for value in ids):
    raise SystemExit("independent8 panel IDs are not the frozen first eight")
if int(panel.get("task_count", -1)) != 8:
    raise SystemExit("independent8 task count mismatch")
query_count = sum(len((challenges[value].get("test") or [])) for value in ids)
if query_count != 12 or int(panel.get("query_count", -1)) != query_count:
    raise SystemExit("independent8 query count mismatch")
opsd_ids = {str(value) for value in panel.get("opsd_dev8_task_ids") or []}
if opsd_ids & set(ids) or panel.get("overlap_with_opsd_dev8_tasks") != []:
    raise SystemExit("independent8 panel overlaps OPSD dev8")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("panel selection used solution labels")
if panel.get("selection_used_opsd_dev8_labels") is not False:
    raise SystemExit("panel selection used OPSD labels")
plan_panel = plan.get("panel") or {}
if plan_panel.get("manifest_sha256") != expected_panel_sha:
    raise SystemExit("plan panel hash mismatch")
if plan_panel.get("task_ids") != ids:
    raise SystemExit("plan panel IDs mismatch")
if plan_panel.get("task_count") != 8 or plan_panel.get("query_count") != 12:
    raise SystemExit("plan panel counts mismatch")
runtime = plan.get("matched_runtime") or {}
if runtime.get("settings_sha256") != expected_settings_sha:
    raise SystemExit("plan settings hash mismatch")
if (plan.get("selected_adapter") or {}).get("source_adapter_sha256") != "faac1d17509a13df218773d5beb792397c09b48d35f011c5f14c6df7911d3f3e":
    raise SystemExit("plan selected adapter mismatch")
if (settings.get("vllm") or {}).get("max_num_seqs") != 8:
    raise SystemExit("settings are not c8")
if (settings.get("vllm") or {}).get("max_model_len") != 65536:
    raise SystemExit("settings context mismatch")
if (settings.get("opencode_runner") or {}).get("max_unmodified_solver_steps") != 10:
    raise SystemExit("settings solver-step bound mismatch")
if (settings.get("opencode_runner") or {}).get("structured_synthesis_prompt") is not True:
    raise SystemExit("settings do not pin the structured prompt")
print("independent8 panel, plan, and settings integrity gate passed")
PY

assert_no_other_arc_processes
[[ "$(sudo -n docker inspect "$production_container" --format '{{.State.Running}}' 2>/dev/null || true)" == true ]]
curl -fsS --max-time 15 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 15 http://127.0.0.1:8000/v1/models |
  python3 -c 'import json,sys; ids={str(x.get("id")) for x in json.load(sys.stdin).get("data",[])}; raise SystemExit(0 if "qwen38-nvfp4" in ids else 1)'
production_was_running=1

printf 'status=running\nphase=preflight_passed\nstarted_at=%s\nplan_sha256=%s\npanel_sha256=%s\nsettings_sha256=%s\nadapter_sha256=%s\n' \
  "$(date -Is)" "$expected_plan_sha" "$expected_panel_sha" "$expected_settings_sha" "$expected_adapter_sha" >"$status_file"

prepare_root() {
  local root=$1 arm=$2
  [[ ! -e "$root" ]] || { say "stale output root exists; refusing overwrite: $root" >&2; return 1; }
  mkdir -p "$root"
  printf '%s\n' "$(date -Is)" >"$root/QUEUED"
  printf 'arm=%s\ncreated_at=%s\nplan_sha256=%s\npanel_sha256=%s\nsettings_sha256=%s\n' \
    "$arm" "$(date -Is)" "$expected_plan_sha" "$expected_panel_sha" "$expected_settings_sha" \
    >"$root/PROVENANCE_START.txt"
}

make_empty_submission() {
  local output=$1
  python3 - "$challenges" "$output" <<'PY'
import json
from pathlib import Path
import sys
challenges = json.loads(Path(sys.argv[1]).read_text())
empty = {
    task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in (task.get("test") or [])]
    for task_id, task in challenges.items()
}
Path(sys.argv[2]).write_text(json.dumps(empty, sort_keys=True) + "\n")
PY
}

start_server() {
  local kind=$1 root=$2
  local name model_id served_name
  local -a command
  case "$kind" in
    control)
      name=qwen38-opsd-independent8-control-c8-20260830
      model_id=qwen38-opsd-independent8-control
      served_name=qwen38-opsd-independent8-control
      command=(sudo -n docker run -d --name "$name" --gpus all --ipc=host --network host
        -v "$model:/models/Qwen3.8-27B:ro" vllm/vllm-openai:v0.27.1
        --model /models/Qwen3.8-27B --dtype bfloat16
        --served-model-name "$served_name"
        --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 16384
        --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_coder
        --reasoning-parser qwen3 --language-model-only)
      ;;
    lora_step5)
      name=qwen38-opsd-independent8-lora-step5-c8-20260830
      model_id=opsd
      served_name=qwen38-opsd-step5-independent8
      command=(sudo -n docker run -d --name "$name" --gpus all --ipc=host --network host
        -v "$model:/models/Qwen3.8-27B:ro" -v "$adapter:/models/opsd_adapter:ro"
        vllm/vllm-openai:v0.27.1 --model /models/Qwen3.8-27B --dtype bfloat16
        --served-model-name "$served_name" --enable-lora --lora-modules opsd=/models/opsd_adapter
        --max-lora-rank 16 --max-loras 1 --max-model-len 65536 --max-num-seqs 8
        --max-num-batched-tokens 16384 --gpu-memory-utilization 0.95
        --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
        --language-model-only)
      ;;
    *)
      say "unknown server kind: $kind" >&2
      return 1
      ;;
  esac
  if sudo -n docker inspect "$name" >/dev/null 2>&1; then
    say "stale scoped server container exists; refusing overwrite: $name" >&2
    return 1
  fi
  stop_production
  active_container=$name
  active_root=$root
  printf 'kind=%s\nmodel_id=%s\n' "$kind" "$model_id" >"$root/server_settings.txt"
  printf 'command=' >>"$root/server_settings.txt"
  printf '%q ' "${command[@]}" >>"$root/server_settings.txt"
  printf '\n' >>"$root/server_settings.txt"
  say "starting exact BF16 c8 server for $kind: $name"
  "${command[@]}" >/dev/null
  for _ in $(seq 1 300); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      if curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models >"$root/models_server_ready.json" 2>/dev/null &&
          python3 - "$kind" "$root/models_server_ready.json" <<'PY'
import json
import sys
kind = sys.argv[1]
with open(sys.argv[2], encoding="utf-8") as handle:
    ids = {str(item.get("id")) for item in json.load(handle).get("data", [])}
if kind == "control":
    expected = "qwen38-opsd-independent8-control"
    ok = expected in ids
else:
    ok = "opsd" in ids or any("qwen38-opsd-step5-independent8" in value for value in ids)
raise SystemExit(0 if ok else 1)
PY
      then
        curl -fsS --max-time 10 http://127.0.0.1:8000/metrics >"$root/metrics_start.prom"
        nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv,noheader \
          >"$root/gpu_start.csv" 2>/dev/null || true
        printf '%s\n' "$(date -Is)" >"$root/SERVER_READY"
        return 0
      fi
    fi
    sleep 2
  done
  say "scoped BF16 server failed health/model readiness: $name" >&2
  return 1
}

run_arm() {
  local kind=$1 root=$2 model_id=$3
  prepare_root "$root" "$kind"
  make_empty_submission "$root/empty_nvarc.json"
  start_server "$kind" "$root"
  printf '%s\n' "$(date -Is)" >"$root/STARTED"
  printf 'model_id=%s\nserver_container=%s\n' "$model_id" "$active_container" >>"$root/PROVENANCE_START.txt"
  sha256sum "$runner" "$protocol_runtime" "$static_audit" "$score_opencode" "$sandbox_audit" \
    "$runtime_tool" "$panel" "$plan" "$settings" "$challenges" "$root/empty_nvarc.json" \
    "$model/SNAPSHOT_COMPLETE.json" >>"$root/PROVENANCE_START.txt"
  sha256sum "$adapter/adapter_model.safetensors" "$adapter/adapter_config.json" >>"$root/PROVENANCE_START.txt"
  say "running label-safe OpenCode arm=$kind model_id=$model_id on independent8"
  env PYTHONPATH="$bundle" python3 -u "$runner" \
    --challenges "$challenges" --nvarc-submission "$root/empty_nvarc.json" \
    --output "$root/submission.json" --records-output "$root/records.json" \
    --scratch-root "$root/scratch" --base-url http://127.0.0.1:8000 --model-id "$model_id" \
    --opencode-variant xhigh --progressive-repair-opencode-variant xhigh \
    --context-size 65536 --output-limit 32768 --stage-timeout 1800 \
    --max-unmodified-solver-steps 10 --structured-synthesis-prompt --detailed-training-feedback \
    --no-write-rescue-timeout 0 --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8 \
    --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
    --reconcile-output-limit 12288 --reconcile-timeout 900 --precommit-reasoning-budget 8192 \
    --precommit-output-limit 1 --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
    --final-candidate-reasoning-budget 2048 --airv-mode single --single-code-only \
    --code-only-phase2-prompt --job-order visible-sjf --concurrency 8 --deadline-seconds 7200 \
    --final-buffer-seconds 60 --task-panel-manifest "$panel" --task-panel dev \
    --prompt-only-test-inputs --stop-on-training-pass --opencode-bin /home/ubuntu/.opencode/bin/opencode \
    --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated \
    2>&1 | tee "$root/run.log"
  [[ -s "$root/records.json" && -s "$root/submission.json" ]]
  cp --reflink=auto "$root/records.json" "$root/final.records.json"
  printf '%s\n' "$(date -Is)" >"$root/ARM_COMPLETE"
  stop_active_server
}

run_arm control "$control_root" qwen38-opsd-independent8-control
control_status=0
run_arm lora_step5 "$lora_root" opsd
lora_status=0

say 'both matched arms completed; running independent score, sandbox, static, and archive finalizer'
if "$finalizer"; then
  finalizer_status=0
else
  finalizer_status=$?
  exit "$finalizer_status"
fi

printf 'status=complete\ncontrol_status=%s\nlora_status=%s\nfinalizer_status=%s\ncompleted_at=%s\n' \
  "$control_status" "$lora_status" "$finalizer_status" "$(date -Is)" >"$status_file"
printf '%s\n' "$(date -Is)" >"$complete_marker"
say "OPSD step5 independent8 A/B complete"
exit 0
