#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-commit-rescue-gate8-20260902
root=$repo/eval_out/qwen38_opencode_commit_rescue_gate8_c8_gh200b_20260902
generation=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_natural_dpo_generation_gate24_gh200b_20260901
plan=$bundle/docs/experiments/qwen38_opencode_commit_rescue_gate8_plan_20260902.json
panel=$bundle/docs/experiments/qwen38_opencode_commit_rescue_gate8_panel_20260902.json
challenges=$bundle/data/arc-agi-2_evaluation_challenges.json
empty=/home/ubuntu/arc2026-staged/qwen38-opencode-shortest120-timing-20260901/prepared/empty_baseline.json
runner=$bundle/scripts/run_nvarc_opencode_fallback.py
service_name=arc-gh200b-qwen38-opencode-commit-rescue-gate8-20260902.service
expected_plan_sha=192e4a4dcf97289ae5028c5a141bb4dd6aa54dd8bd2d64d2f62fa01aa7364081
expected_panel_sha=90fbbea597c530f21c915a56d14b467a9e9bb0ae7c57c19b454d8028045c1f52
expected_challenges_sha=e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
expected_empty_sha=a42fee902e0db977a3afaf1566f2b8090d7efb66f0f911bca4645220328879f9

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
on_exit() {
  rc=$?
  trap - EXIT INT TERM HUP
  if [[ -d "$root" && $rc -ne 0 ]]; then
    printf 'utc=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT INT TERM HUP

[[ "$(id -un)" == ubuntu ]]
[[ ! -e "$root" ]]
say 'waiting for the DPO generation gate and controller-side audit'
while true; do
  if [[ -s "$generation/LOCAL_AUDIT_COMPLETE" ]] && ! systemctl is-active --quiet arc-gh200b-qwen38-natural-dpo-generation-gate24-20260901.service; then
    break
  fi
  if [[ -s "$generation/FAILED" || -s "$generation/DEPENDENCY_FAILED" ]]; then
    mkdir -p "$root"
    printf 'utc=%s\nreason=dpo_generation_dependency_failed\n' "$(date -u +%FT%TZ)" >"$root/DEPENDENCY_FAILED"
    exit 20
  fi
  sleep 30
done
[[ -s "$generation/REMOTE_GENERATION_COMPLETE" ]]
[[ -s "$generation/SERVER_RESTORED" ]]
[[ -s "$generation/LOCAL_AUDIT_COMPLETE" ]]
! systemctl is-active --quiet arc-gh200b-qwen38-natural-dpo-generation-gate24-20260901.service
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == "$expected_challenges_sha" ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == "$expected_empty_sha" ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == e00939aad422e84fc55c9452770a60a659429575a8031f97324964d3ccccc0c8 ]]
[[ "$(sha256sum "$bundle/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" == 0d7169910a7b7092be70872ad22df65b96dda999f046e6e5833a02d651056a64 ]]
[[ "$(sha256sum "$bundle/src/modules/opencode_arc_runner.py" | awk '{print $1}')" == e09f137d50507b35c05b899f1cf39bb17648576de787a4f945add2c276ffc386 ]]
[[ -z "$(find "$bundle" -type f -iname '*solutions*' -print -quit)" ]]
python3 -m json.tool "$plan" >/dev/null
python3 -m json.tool "$panel" >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | grep -q '"id":"qwen38-nvfp4"'
metrics=$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics)
[[ "$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running\{/ {r+=$NF} /^vllm:num_requests_waiting\{/ {w+=$NF} END {print r+0,w+0}')" == '0 0' ]]
mapfile -t active_arc < <(systemctl list-units --type=service --all --no-legend 'arc-*' | awk '$3=="active" || $3=="activating" {print $1}')
[[ ${#active_arc[@]} -eq 1 && "${active_arc[0]}" == "$service_name" ]]
/usr/bin/bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net -- /bin/true
[[ "$(df --output=avail -B1 "$repo" | tail -1)" -ge 21474836480 ]]

task_ids=$(python3 - "$panel" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
ids=list(map(str,d['task_ids']))
assert len(ids)==len(set(ids))==8 and d['query_count']==10
print(','.join(ids))
PY
)
mkdir -p "$root"
cp "$plan" "$panel" "$root/"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -u +%FT%TZ >"$root/STARTED"

run_arm() {
  local arm=$1 unmodified=$2 rescue_steps=$3
  local arm_root=$root/$arm
  local started ended
  [[ ! -e "$arm_root" ]]
  mkdir -p "$arm_root"
  started=$(date +%s.%N)
  timeout --signal=TERM --kill-after=60 2400 \
    env PYTHONPATH="$bundle" python3 -u "$runner" \
      --challenges "$challenges" \
      --nvarc-submission "$empty" \
      --output "$arm_root/submission.json" \
      --records-output "$arm_root/records.json" \
      --scratch-root "$arm_root/scratch" \
      --base-url http://127.0.0.1:8000 \
      --model-id qwen38-nvfp4 \
      --opencode-variant xhigh \
      --context-size 65536 \
      --output-limit 32768 \
      --stage-timeout 1200 \
      --max-unmodified-solver-steps "$unmodified" \
      --stop-on-training-pass \
      --detailed-training-feedback \
      --no-write-rescue-timeout 600 \
      --no-write-rescue-variant xhigh \
      --no-write-rescue-max-steps "$rescue_steps" \
      --precommit-timeout 1 \
      --recovery-timeout 1 \
      --final-candidate-timeout 1 \
      --precommit-reasoning-budget 8192 \
      --precommit-output-limit 1 \
      --direct-output-limit 8192 \
      --direct-candidate-output-limit 12288 \
      --final-candidate-reasoning-budget 2048 \
      --airv-mode single \
      --structured-synthesis-prompt \
      --single-code-only \
      --code-only-phase2-prompt \
      --job-order visible-sjf \
      --concurrency 8 \
      --deadline-seconds 2280 \
      --final-buffer-seconds 60 \
      --allowed-task-ids "$task_ids" \
      --prompt-only-test-inputs \
      --opencode-bin /home/ubuntu/.opencode/bin/opencode \
      --bwrap-bin /usr/bin/bwrap \
      --opencode-sandbox \
      --sandbox-network-mode isolated \
      >"$arm_root/run.log" 2>&1
  ended=$(date +%s.%N)
  cp --reflink=auto "$arm_root/records.json" "$arm_root/final.records.json"
  python3 - "$arm_root/ARM_TIMING.json" "$started" "$ended" <<'PY'
import json,sys
from pathlib import Path
s=float(sys.argv[2]); e=float(sys.argv[3])
Path(sys.argv[1]).write_text(json.dumps({'started_unix':s,'ended_unix':e,'wall_seconds':e-s},indent=2,sort_keys=True)+'\n')
PY
  date -u +%FT%TZ >"$arm_root/COMPLETE"
}

say 'running matched turn-6 rescue-8 control'
run_arm control_turn6_rescue8 6 8
say 'running turn-4 rescue-10 candidate with identical total step bound'
run_arm candidate_turn4_rescue10 4 10

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
find "$root" -type f ! -name SHA256SUMS ! -name REMOTE_COMPLETE -printf '%P\0' | sort -z | while IFS= read -r -d '' path; do
  sha256sum "$root/$path" | sed "s#  $root/#  #"
done >"$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\n' "$(date -u +%FT%TZ)" >"$root/REMOTE_COMPLETE"
trap - EXIT INT TERM HUP
say 'matched commit-rescue gate complete; model server preserved'
