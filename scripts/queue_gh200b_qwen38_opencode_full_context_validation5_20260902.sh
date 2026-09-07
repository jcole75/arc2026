#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
training_archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_full_context_capture16_train_corpus_gh200b_20260902
local_bundle=$repo/eval_out/qwen38_opencode_full_context_validation5_bundle_20260902
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-full-context-validation5-20260902
remote_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_validation5_gh200b_20260902
remote_unit=arc-gh200b-qwen38-opencode-full-context-validation5-20260902.service
collector=$repo/scripts/collect_audit_qwen38_opencode_full_context_validation5_20260902.sh
collector_session=arc-collect-qwen38-opencode-full-context-validation5-20260902
decision_root=$repo/eval_out/qwen38_opencode_full_context_validation5_queue_20260902
collector_log=$decision_root/collector.log
expected_bundle_manifest_sha=26a5b4bb46e4600a6ea886bd81f61962ad315bd47cd1e49ab72cf0a0b595aada
expected_launcher_sha=b36c9e966e5c622d3c0aa5da6e6d02ad7e8d11242ff31e6aafc20eb46986dc21
expected_collector_sha=6d1974ec1acdde1cb8623a7520f8bc7f5280bbc3b1128447d03bd3474d6b94f0
expected_container=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$(id -un)" == jcole75 ]]
[[ -x /usr/bin/tmux && -s "$collector" && -s "$local_bundle/SHA256SUMS" ]]
[[ "$(sha256sum "$collector" | awk '{print $1}')" == "$expected_collector_sha" ]]
[[ "$(sha256sum "$local_bundle/SHA256SUMS" | awk '{print $1}')" == "$expected_bundle_manifest_sha" ]]
[[ "$(sha256sum "$local_bundle/scripts/launch_gh200b_qwen38_opencode_full_context_validation5_20260902.sh" | awk '{print $1}')" == "$expected_launcher_sha" ]]
(cd "$local_bundle" && sha256sum -c --quiet SHA256SUMS)
if find "$local_bundle" -type f -name '*evaluation_solutions*' -print -quit | grep -q .; then
  say 'refusing queue because a solution-label file is present in the remote bundle' >&2
  exit 16
fi

mkdir -p "$decision_root"
say 'waiting for immutable exact-context training corpus'
for _ in $(seq 1 540); do
  if [[ -s "$training_archive/POSTPROCESS_COMPLETE" && -s "$training_archive/SHA256SUMS" ]]; then
    break
  fi
  if ! systemctl --user is-active --quiet arc-postprocess-qwen38-opencode-full-context-capture16-20260902.service; then
    state=$(systemctl --user show arc-postprocess-qwen38-opencode-full-context-capture16-20260902.service -p Result --value 2>/dev/null || true)
    if [[ "$state" != success ]]; then
      say "training-corpus postprocessor stopped without success: $state" >&2
      exit 20
    fi
  fi
  sleep 20
done
[[ -s "$training_archive/POSTPROCESS_COMPLETE" && -s "$training_archive/SHA256SUMS" ]]
(cd "$training_archive" && sha256sum -c --quiet SHA256SUMS)

read -r selected_examples selected_full_pass_examples < <(
  python3 - "$training_archive/POSTPROCESS_SUMMARY.json" "$training_archive/tokenization_audit.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
tokenization = json.load(open(sys.argv[2], encoding="utf-8"))
if summary.get("status") != "PASS":
    raise SystemExit("training postprocess summary is not PASS")
counts = summary["corpus"]
if tokenization.get("status") != "PASS":
    raise SystemExit("exact served-tokenizer audit is not PASS")
if tokenization["counts"]["rows"] != counts["selected_examples"]:
    raise SystemExit("tokenization audit row count differs from selected corpus")
if tokenization["counts"]["over_context_rows"] != 0 or tokenization["max_context"] != 65536:
    raise SystemExit("training corpus does not satisfy the exact 65K context gate")
expected_tokenizer = {
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "tokenizer_config.json": "529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa",
    "chat_template.jinja": "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce",
}
if tokenization.get("tokenizer_files") != expected_tokenizer:
    raise SystemExit("tokenization audit is not bound to the exact served tokenizer")
print(int(counts["selected_examples"]), int(counts["selected_full_pass_examples"]))
PY
)
if (( selected_examples < 1 || selected_full_pass_examples < 1 )); then
  printf '{"status":"NOT_LAUNCHED","reason":"training_corpus_viability_gate_failed","selected_examples":%s,"selected_full_pass_examples":%s}\n' \
    "$selected_examples" "$selected_full_pass_examples" >"$decision_root/VALIDATION_NOT_LAUNCHED.json"
  say "validation not launched: selected=$selected_examples full_pass=$selected_full_pass_examples"
  exit 0
fi

say "training corpus gate passed: selected=$selected_examples full_pass=$selected_full_pass_examples"
if ssh "$host" test -e "$remote_root"; then
  say "refusing duplicate validation root: $remote_root" >&2
  exit 21
fi
if ssh "$host" systemctl is-active --quiet "$remote_unit"; then
  say "refusing duplicate active validation service: $remote_unit" >&2
  exit 22
fi
ssh "$host" bash -s -- "$expected_container" <<'SH'
set -e
expected_container=$1
test "$(sudo docker inspect --format '{{.Id}}' qwen38-nvfp4-opencode-taskgroup-c30)" = "$expected_container"
test "$(sudo docker inspect --format '{{.State.Running}}' "$expected_container")" = true
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
  | python3 -c 'import json,sys; assert [x["id"] for x in json.load(sys.stdin)["data"]] == ["qwen38-nvfp4"]'
for _ in 1 2; do
  curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | python3 -c '
import re,sys
text=sys.stdin.read()
values=[float(x) for name in ("running","waiting") for x in re.findall(rf"^vllm:num_requests_{name}.*? ([0-9.]+)$",text,re.M)]
assert values and max(values)==0.0, values
'
  sleep 3
done
if pgrep -af '/scripts/run_nvarc_opencode_fallback\.py|/scripts/orchestrate_opencode_experiment_queue\.py|/scripts/train_.*\.py|/scripts/run_qwen38_.*ttt.*\.py' >/dev/null; then
  echo 'an evaluator or trainer is still active' >&2
  exit 23
fi
if ss -ltnH 'sport = :8001' | grep -q .; then
  echo 'capture port 8001 is still occupied' >&2
  exit 24
fi
SH

say 'staging exact validation bundle atomically'
remote_stage=$(ssh "$host" "mktemp -d /home/ubuntu/arc2026-staged/.qwen38-opencode-full-context-validation5-20260902.XXXXXX")
case "$remote_stage" in
  /home/ubuntu/arc2026-staged/.qwen38-opencode-full-context-validation5-20260902.*) ;;
  *) say "unexpected remote staging path: $remote_stage" >&2; exit 25 ;;
esac
rsync -a --protect-args "$local_bundle/" "$host:$remote_stage/"
ssh "$host" bash -s -- "$remote_stage" "$remote_bundle" "$expected_bundle_manifest_sha" <<'SH'
set -e
stage=$1
target=$2
expected_manifest_sha=$3
test ! -e "$target"
test "$(sha256sum "$stage/SHA256SUMS" | awk '{print $1}')" = "$expected_manifest_sha"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
mv "$stage" "$target"
SH

say 'launching exact remote validation collection under a bounded transient service'
ssh "$host" bash -s -- "$remote_unit" "$remote_bundle" <<'SH'
set -e
unit=$1
bundle=$2
sudo systemctl reset-failed "$unit" 2>/dev/null || true
sudo systemd-run \
  --unit="$unit" \
  --uid=ubuntu \
  --property=Type=exec \
  --property=RuntimeMaxSec=2500 \
  --property=KillMode=control-group \
  --property=TimeoutStopSec=90 \
  /usr/bin/timeout --signal=TERM --kill-after=60 2500 \
  /bin/bash "$bundle/scripts/launch_gh200b_qwen38_opencode_full_context_validation5_20260902.sh"
SH
for _ in $(seq 1 20); do
  if ssh "$host" systemctl is-active --quiet "$remote_unit"; then
    break
  fi
  sleep 1
done
ssh "$host" systemctl is-active --quiet "$remote_unit"

if /usr/bin/tmux has-session -t "$collector_session" 2>/dev/null; then
  say "refusing duplicate collector tmux session: $collector_session" >&2
  exit 26
fi
# Bubblewrap network isolation works from the long-lived desktop namespace but
# not from this host's systemd user manager (RTM_NEWADDR is denied there).  A
# tmux server launched from this controller namespace preserves the exact
# isolated verifier contract while keeping the collector detached and durable.
/usr/bin/tmux new-session -d -s "$collector_session"
/usr/bin/tmux set-option -t "$collector_session" remain-on-exit on
/usr/bin/tmux pipe-pane -o -t "$collector_session" "cat >> '$collector_log'"
/usr/bin/tmux send-keys -t "$collector_session" "exec /bin/bash '$collector'" C-m
sleep 1
/usr/bin/tmux has-session -t "$collector_session"
printf '{"status":"LAUNCHED","selected_examples":%s,"selected_full_pass_examples":%s,"remote_unit":"%s","remote_root":"%s"}\n' \
  "$selected_examples" "$selected_full_pass_examples" "$remote_unit" "$remote_root" >"$decision_root/VALIDATION_LAUNCHED.json"
say "validation launched: remote=$remote_unit collector_tmux=$collector_session"
