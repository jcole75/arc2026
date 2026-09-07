#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
bundle_name=qwen38-precommit-only-ab8-c4x2-20260831
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
unit=arc-gh200b-qwen38-precommit-only-ab8-c4x2-20260831.service
finalizer_unit=arc-finalize-gh200b-qwen38-precommit-only-ab8-c4x2-20260831.service
archive=/media/jcole75/8T/arc2026-runs/qwen38_precommit_only_ab8_c4x2_gh200b_20260831

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
[[ ! -e "$archive" ]]
bash -n scripts/launch_gh200b_qwen38_precommit_only_ab8_c4x2_20260831.sh
bash -n scripts/finalize_gh200b_qwen38_precommit_only_ab8_c4x2_20260831.sh
jq empty docs/experiments/qwen38_precommit_ab8_panel_20260831.json \
  docs/experiments/qwen38_precommit_only_ab8_c4x2_gh200b_plan_20260831.json

tmp=$(mktemp -d /tmp/qwen38-precommit-ab8-bundle.XXXXXX)
cleanup() { [[ ! -d "$tmp" ]] || rm -rf -- "$tmp"; }
trap cleanup EXIT
mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments" "$tmp/eval_out"
cp --reflink=auto \
  scripts/launch_gh200b_qwen38_precommit_only_ab8_c4x2_20260831.sh \
  scripts/run_nvarc_opencode_fallback.py \
  scripts/eval_opencode_precommit_reconcile_arc2.py \
  scripts/arc_eval_parse.py "$tmp/scripts/"
cp --reflink=auto src/__init__.py "$tmp/src/"
cp --reflink=auto \
  src/modules/__init__.py src/modules/nvarc_opencode_ensemble.py \
  src/modules/opencode_arc_runner.py src/modules/arc_tools.py "$tmp/src/modules/"
cp --reflink=auto \
  docs/experiments/qwen38_precommit_ab8_panel_20260831.json \
  docs/experiments/qwen38_precommit_only_ab8_c4x2_gh200b_plan_20260831.json \
  "$tmp/docs/experiments/"
cp --reflink=auto eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json \
  "$tmp/eval_out/"
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)

say 'rechecking exact GH200B ownership and idle capacity'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test -z \"\$(systemctl list-units --type=service --state=running 'arc-*' --no-legend --no-pager)\"
  test -z \"\$(pgrep -af '/scripts/run_nvarc_opencode_fallback\\.py|/scripts/orchestrate_opencode_experiment_queue\\.py|/scripts/train_qwen35_arc_opsd_lora\\.py|/scripts/run_qwen38_light_ttt_airv\\.py|/scripts/evaluate_candidate_input_verifier\\.py' || true)\"
  test \"\$(sudo docker inspect -f '{{.State.Running}}' qwen38-nvfp4-opencode-taskgroup-c30)\" = true
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; assert any(x.get(\"id\")==\"qwen38-nvfp4\" for x in json.load(sys.stdin).get(\"data\",[]))'
  curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | python3 -c 'import re,sys; s=sys.stdin.read(); vals=[float(x) for x in re.findall(r\"vllm:num_requests_(?:running|waiting)\\{[^}]*\\} ([0-9.]+)\",s)]; assert vals and max(vals)==0.0, vals'
  test ! -e '$remote_bundle'
  test ! -e /home/ubuntu/arc2026/eval_out/qwen38_precommit_ab8_full_control_c4_gh200b_20260831
  test ! -e /home/ubuntu/arc2026/eval_out/qwen38_precommit_ab8_none_candidate_c4_gh200b_20260831
"

rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"

say 'launching exact paired c4+c4 unit without changing vLLM'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemd-run --uid=ubuntu --unit='$unit' --property=RuntimeMaxSec=8200 --collect /bin/bash '$remote_bundle/scripts/launch_gh200b_qwen38_precommit_only_ab8_c4x2_20260831.sh'"
if ! systemctl --user is-active --quiet "$finalizer_unit"; then
  systemd-run --user --unit="$finalizer_unit" --property=RuntimeMaxSec=9000 --collect \
    /bin/bash "$repo/scripts/finalize_gh200b_qwen38_precommit_only_ab8_c4x2_20260831.sh"
fi

sleep 8
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test \"\$(systemctl is-active '$unit')\" = active; systemctl show '$unit' -p MainPID -p ActiveState -p SubState --no-pager; curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | grep -E 'vllm:num_requests_(running|waiting)' | tail -4"
say 'paired precommit-only intervention gate launched'
