#!/usr/bin/env bash
set -Eeuo pipefail

readonly instance_id=49556231
readonly expected_label=arc-llada-step8-ttt16-occurrence2-runtime2-20260901
readonly remote_host=root@ssh2.vast.ai
readonly remote_port=36230
readonly remote_key=/home/jcole75/.ssh/vast_ai_ed25519
readonly repo=/home/jcole75/arc2026
readonly remote_bundle=/workspace/llada-occurrence2-runtime2-bundle-20260901
readonly remote_root=/workspace/llada-occurrence2-runtime2-result-20260901
readonly archive=/media/jcole75/8T/arc2026-runs/vast_llada_step8_ttt16_occurrence2_runtime2_20260901
readonly stage=${archive}.partial
readonly watchdog=arc-vast-llada-step8-ttt16-occurrence2-runtime2-watchdog-20260901.timer
readonly rental=$repo/eval_out/vast_llada_step8_ttt16_occurrence2_runtime2_20260901_rental.json
readonly package=/media/jcole75/8T/arc2026-kaggle-staging/architects-llada-recursive-nvarc-v2-seed20260901-step8
readonly plan=$repo/docs/experiments/architects_llada_step8_ttt16_occurrence2_runtime2_vast_l4_plan_20260901.json
readonly audit=$repo/scripts/audit_vast_llada_step8_ttt16_occurrence2_runtime2_20260901.py
ssh_args=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i "$remote_key" -p "$remote_port" "$remote_host")
rsync_shell="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -i $remote_key -p $remote_port"
finalized=false

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

destroy_instance() {
  set +e
  /usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
    --instance-id "$instance_id" --expected-label "$expected_label" \
    --env-file "$repo/.env" | tee -a "$stage/DESTROY_RECEIPT.jsonl"
  for _ in $(seq 1 20); do
    if /usr/bin/python3 "$repo/scripts/vast_daily_budget_guard.py" \
      --env-file "$repo/.env" --daily-limit 5 --reserve-dollars 0 \
      --require-no-active >"$stage/POST_DESTROY_ACCOUNT.json" 2>&1; then
      break
    fi
    sleep 5
  done
  /usr/bin/python3 "$repo/scripts/vast_daily_budget_guard.py" \
    --env-file "$repo/.env" --daily-limit 5 --reserve-dollars 0 \
    --require-no-active >"$stage/POST_DESTROY_ACCOUNT.json"
  systemctl --user stop "$watchdog" >/dev/null 2>&1 || true
  set -e
}

sync_remote() {
  set +e
  timeout 180 rsync -a --partial -e "$rsync_shell" "$remote_host:$remote_root/" "$stage/remote/"
  set -e
}

freeze_failure() {
  local rc=$1
  [[ "$finalized" == false ]] || return 0
  mkdir -p "$stage"
  sync_remote
  printf 'failed_at=%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" >"$stage/INFRASTRUCTURE_FAILURE"
  cp "$rental" "$stage/" 2>/dev/null || true
  destroy_instance
  (cd "$stage" && find . -type f ! -name ARCHIVE_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >ARCHIVE_SHA256SUMS)
  mv "$stage" "$archive"
  chmod -R a-w "$archive"
  finalized=true
}

on_error() {
  local rc=$?
  trap - ERR EXIT INT TERM
  say "actual-L4 LLaDA owner failed rc=$rc; preserving evidence and destroying exact rental"
  freeze_failure "$rc"
  exit "$rc"
}
trap on_error ERR EXIT INT TERM

[[ ! -e "$archive" && ! -e "$stage" ]]
mkdir -p "$stage/remote"
/usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
  --instance-id "$instance_id" --expected-label "$expected_label" \
  --env-file "$repo/.env" --dry-run >"$stage/INSTANCE_GUARD.json"

say "waiting for exact label-checked Vast L4"
for _ in $(seq 1 60); do
  ssh "${ssh_args[@]}" true >/dev/null 2>&1 && break
  sleep 10
done
ssh "${ssh_args[@]}" true
ssh "${ssh_args[@]}" 'nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader; df -h /workspace' >"$stage/REMOTE_PREFLIGHT.txt"
grep -q 'NVIDIA L4' "$stage/REMOTE_PREFLIGHT.txt"

bundle=$(mktemp -d /tmp/vast-llada-runtime2-bundle.XXXXXX)
mkdir -p "$bundle/scripts" "$bundle/src/modules" "$bundle/docs/experiments" \
  "$bundle/data" "$bundle/model" "$bundle/adapter"
cp "$repo/scripts/run_vast_llada_step8_ttt16_occurrence2_runtime2_20260901.sh" \
  "$repo/scripts/run_architects_llada_ttt_curve.py" "$bundle/scripts/"
cp "$repo/src/modules/architects_llada_runner.py" "$repo/src/modules/grid_utils.py" \
  "$bundle/src/modules/"
touch "$bundle/src/__init__.py" "$bundle/src/modules/__init__.py"
cp "$plan" "$bundle/docs/experiments/"
cp "$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json" "$bundle/data/"
for name in README.md chat_template.jinja config.json configuration_llada.py \
  configuration_recursive.py modeling_llada.py modeling_recursive.py \
  special_tokens_map.json tokenizer.json tokenizer_config.json; do
  cp "$package/$name" "$bundle/model/"
done
cp "$package/adapter__adapter_model.safetensors" "$bundle/adapter/adapter_model.safetensors"
cp "$package/adapter__adapter_config.json" "$bundle/adapter/adapter_config.json"
(cd "$bundle" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
sha256sum "$bundle/SHA256SUMS" >"$stage/BUNDLE_SHA256SUMS.sha256"

say "staging challenge-only bundle and 338MB persistent adapter"
ssh "${ssh_args[@]}" "test ! -e '$remote_bundle' && mkdir -p '$remote_bundle'"
rsync -a --partial --inplace -e "$rsync_shell" "$bundle/" "$remote_host:$remote_bundle/"
ssh "${ssh_args[@]}" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"

say "launching bounded actual-L4 two-task runtime gate"
ssh "${ssh_args[@]}" "nohup setsid env VAST_GATE_BUNDLE='$remote_bundle' VAST_GATE_ROOT='$remote_root' /bin/bash '$remote_bundle/scripts/run_vast_llada_step8_ttt16_occurrence2_runtime2_20260901.sh' >'$remote_bundle/nohup.log' 2>&1 </dev/null & echo \$! >'$remote_bundle/run.pid'"
sleep 3
ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_bundle/run.pid')"

while true; do
  sync_remote
  if ssh "${ssh_args[@]}" "test -f '$remote_root/TERMINAL.rc'"; then
    break
  fi
  if ! ssh "${ssh_args[@]}" "kill -0 \$(cat '$remote_bundle/run.pid') 2>/dev/null"; then
    say "remote process exited without terminal marker"
    exit 30
  fi
  sleep 30
done

sync_remote
remote_rc=$(cat "$stage/remote/TERMINAL.rc")
[[ "$remote_rc" == 0 ]]
(cd "$stage/remote" && sha256sum -c --quiet SHA256SUMS)
say "running host-only scorer and deployment gate"
"$repo/.venv/bin/python" "$audit" --root "$stage/remote" --plan "$plan" \
  --solutions "$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json" \
  --output "$stage/HOST_AUDIT.json" | tee "$stage/HOST_AUDIT.stdout.json"

mkdir -p "$stage/provenance"
cp "$plan" "$rental" "$audit" \
  "$repo/scripts/bootstrap_monitor_vast_llada_step8_ttt16_occurrence2_runtime2_20260901.sh" \
  "$repo/scripts/run_vast_llada_step8_ttt16_occurrence2_runtime2_20260901.sh" \
  "$stage/provenance/"
destroy_instance
(cd "$stage" && find . -type f ! -name ARCHIVE_SHA256SUMS ! -name ARCHIVE_COMPLETE -print0 | sort -z | xargs -0 sha256sum >ARCHIVE_SHA256SUMS)
(cd "$stage" && sha256sum -c --quiet ARCHIVE_SHA256SUMS)
sha256sum "$stage/ARCHIVE_SHA256SUMS" >"$stage/ARCHIVE_COMPLETE"
mv "$stage" "$archive"
chmod -R a-w "$archive"
finalized=true
trap - ERR EXIT INT TERM
say "actual-L4 LLaDA gate archived and exact rental destroyed"
