#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
plan=$repo/docs/experiments/architects_llada_arc15_hard81_100_zero_agreement_earlystop_confirm20_plan_20260901.json
challenge=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
runner=$repo/scripts/run_architects_llada_ttt_curve.py
reference=/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard81_100_confirm20_ttt16_r4_a8_b2_step16_gh200b_20260901
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-hard81-100-zero-agreement-earlystop-confirm20-20260901
remote_unit=arc-gh200b-architects-llada-zero-agreement-earlystop-confirm20-20260901.service
local_unit=arc-finalize-gh200b-architects-llada-zero-agreement-earlystop-confirm20-20260901.service

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == a083283586c2a92a237fe46bf161a1150b041d3cd692bd8aafead3c6770219d4 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 95b1993592181470bd769423d1f1df197da886f1067b4faa946e347e37c287cd ]]
[[ "$(sha256sum "$reference/SHA256SUMS" | awk '{print $1}')" == ce83e35ed92a842b9a2f45929387a8effbd763f6b006b9a36d2dc502a8aaadbd ]]
(cd "$reference" && sha256sum -c --quiet SHA256SUMS)
run_id=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["run_id"])' "$plan")
[[ "$run_id" == architects_llada_arc15_hard81_100_confirm20_earlystop_r4_a8_b2_step16_gh200b_20260901 ]]
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]

bundle=$(mktemp -d /tmp/architects-llada-earlystop20.XXXXXX)
cleanup() { [[ ! -d "$bundle" ]] || rm -rf -- "$bundle"; }
trap cleanup EXIT
mkdir -p "$bundle/data" "$bundle/scripts" "$bundle/src/modules"
install -m 0444 "$plan" "$bundle/plan.json"
python3 - "$challenge" "$bundle/data/arc15-hard81-100-challenges.json" <<'PY'
import json
import sys
from pathlib import Path

source = json.loads(Path(sys.argv[1]).read_text())
ids = [f"task_{number}" for number in range(81, 101)]
output = {
    key: {
        "train": source[key]["train"],
        "test": [{"input": row["input"]} for row in source[key]["test"]],
    }
    for key in ids
}
Path(sys.argv[2]).write_text(
    json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n"
)
PY
[[ "$(sha256sum "$bundle/data/arc15-hard81-100-challenges.json" | awk '{print $1}')" == 0bae8b7ec44103449920a9eeca755e5aff93ce1b0e271ddbe026dc42271b9af1 ]]
install -m 0555 "$runner" "$bundle/scripts/run_architects_llada_ttt_curve.py"
install -m 0555 scripts/launch_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh "$bundle/scripts/"
install -m 0444 src/__init__.py "$bundle/src/__init__.py"
install -m 0444 src/modules/__init__.py "$bundle/src/modules/__init__.py"
install -m 0444 src/modules/architects_llada_runner.py "$bundle/src/modules/"
install -m 0444 src/modules/grid_utils.py "$bundle/src/modules/"
manifest=$(mktemp)
(cd "$bundle" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$bundle/SHA256SUMS"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
bundle_manifest_sha=$(sha256sum "$bundle/SHA256SUMS" | awk '{print $1}')

# Fail closed on ownership, exact preserved server, and true request idleness.
readarray -t remote_state < <(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo -n docker inspect qwen38-nvfp4-opencode-taskgroup-c30 --format '{{.Id}} {{.State.Running}}'; curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_running/{if (\$2>r) r=\$2} /^vllm:num_requests_waiting/{if (\$2>w) w=\$2} END{print r+0; print w+0}'; systemctl list-units --type=service --state=running --no-legend 'arc-*' | wc -l")
[[ "${remote_state[0]}" == "f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943 true" ]]
[[ "${remote_state[1]}" == 0 || "${remote_state[1]}" == 0.0 ]]
[[ "${remote_state[2]}" == 0 || "${remote_state[2]}" == 0.0 ]]
[[ "${remote_state[3]}" == 0 ]]

remote_stage=${remote_bundle}.staging.$$
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_bundle' && test ! -e '$remote_stage' && test ! -e '$remote_root' && mkdir -p '$remote_stage'"
rsync -a --checksum "$bundle/" "$host:$remote_stage/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_stage' && sha256sum -c --quiet SHA256SUMS && mv '$remote_stage' '$remote_bundle'"

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo -n systemd-run --uid=ubuntu --gid=ubuntu --unit='${remote_unit%.service}' --collect --property=RuntimeMaxSec=4800 env LLADA_CONFIRM_BUNDLE='$remote_bundle' LLADA_CONFIRM_CHALLENGES='$remote_bundle/data/arc15-hard81-100-challenges.json' /bin/bash '$remote_bundle/scripts/launch_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh'"
systemd-run --user --unit="${local_unit%.service}" --collect --property=RuntimeMaxSec=6000 \
  env LLADA_EARLYSTOP_PLAN="$plan" LLADA_EARLYSTOP_REMOTE_BUNDLE="$remote_bundle" \
  /bin/bash "$repo/scripts/finalize_gh200b_architects_llada_zero_agreement_confirm20_20260901.sh"
printf 'run_id=%s\nplan_sha256=%s\nbundle_manifest_sha256=%s\nremote_unit=%s\nlocal_unit=%s\n' \
  "$run_id" "$(sha256sum "$plan" | awk '{print $1}')" "$bundle_manifest_sha" "$remote_unit" "$local_unit"
