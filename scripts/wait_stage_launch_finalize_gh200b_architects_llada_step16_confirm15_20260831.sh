#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
prefix_unit=arc-gh200b-qwen38-prefix-sliding-rswa2048-long-c10-20260831.service
prefix_archive=/media/jcole75/8T/arc2026-runs/qwen38_vllm028_prefix_sliding_rswa2048_long_c10_gh200b_20260831
remaining_archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_remaining7_fixedmerge_local3090_20260831
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-step16-ttt-confirm15-fixedmerge-20260831
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_nvarc_v2_step16_ttt_confirm15_fixedmerge_gh200b_20260831
unit=arc-gh200b-architects-llada-step16-ttt-confirm15-fixedmerge-20260831.service
launcher=scripts/launch_gh200b_architects_llada_step16_ttt_confirm15_fixedmerge_20260831.sh
finalizer=scripts/finalize_gh200b_architects_llada_step16_ttt_confirm15_fixedmerge_20260831.sh

deadline=$(( $(date +%s) + 14400 ))
while (( $(date +%s) < deadline )); do
  if [[ -f "$remaining_archive/AUDIT_COMPLETE" && -f "$prefix_archive/AUDIT_COMPLETE.json" ]]; then
    break
  fi
  sleep 30
done
[[ -f "$remaining_archive/AUDIT_COMPLETE" && -f "$prefix_archive/AUDIT_COMPLETE.json" ]]
(cd "$remaining_archive" && sha256sum -c --quiet SHA256SUMS)
(cd "$prefix_archive" && sha256sum -c --quiet SHA256SUMS)
python3 - "$remaining_archive/run/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
if summary.get("confirm_pass_for_actual_l4_smoke") is not True:
    raise SystemExit("remaining7 fixed merge did not pass; refusing GH200 confirm15")
fixed = summary["fixed_step64"]
if fixed["net_official_delta_vs_production_top2"] < 0 or fixed["lost_query_keys_vs_production_top2"]:
    raise SystemExit("remaining7 fixed merge is not safe for the successor")
PY

[[ "$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active '$prefix_unit' 2>/dev/null || true")" != active ]]
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_root'; sudo docker inspect -f '{{.Id}} {{.State.Running}}' qwen38-nvfp4-opencode-taskgroup-c30 | grep -qx 'f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943 true'; curl -fsS --max-time 10 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_running\\{.*\\} 0(\\.0)?$'; curl -fsS --max-time 10 http://127.0.0.1:8000/metrics | grep -Eq '^vllm:num_requests_waiting\\{.*\\} 0(\\.0)?$'"

stage=$(mktemp -d /tmp/architects-llada-step16-confirm15-bundle.XXXXXX)
manifest=$(mktemp /tmp/architects-llada-step16-confirm15-manifest.XXXXXX)
cleanup() {
  [[ ! -d "$stage" ]] || rm -rf -- "$stage"
  [[ ! -e "$manifest" ]] || rm -f -- "$manifest"
}
trap cleanup EXIT
mkdir -p "$stage/scripts" "$stage/src/modules" "$stage/docs/experiments"
cp \
  "$repo/$launcher" \
  "$repo/$finalizer" \
  "$repo/scripts/run_architects_llada_ttt_curve.py" \
  "$repo/scripts/score_architects_llada_holdout.py" \
  "$repo/scripts/analyze_llada_deployable_two_attempt_merges.py" \
  "$stage/scripts/"
cp "$repo/src/modules/architects_llada_runner.py" "$repo/src/modules/grid_utils.py" "$stage/src/modules/"
touch "$stage/src/__init__.py" "$stage/src/modules/__init__.py"
cp \
  "$repo/docs/experiments/architects_llada_nvarc_v2_step16_ttt_confirm15_fixedmerge_gh200b_plan_20260831.json" \
  "$stage/docs/experiments/"
(cd "$stage" && find . -type f -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$stage/SHA256SUMS"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "mkdir -p '$remote_bundle'"
rsync -a --checksum "$stage/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemd-run --uid=ubuntu --unit '$unit' --collect --property RuntimeMaxSec=7800 /usr/bin/timeout --signal=TERM --kill-after=120 7680 /bin/bash '$remote_bundle/$launcher'"

exec /bin/bash "$repo/$finalizer"
