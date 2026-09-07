#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
prior_plan=$repo/docs/experiments/architects_llada_arc15_hard61_80_confirm20_selected_plan_20260901.json
prior_archive=/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard61_80_confirm20_ttt16_r4_a8_b2_step16_gh200b_20260901
plan=$repo/docs/experiments/architects_llada_arc15_hard81_100_confirm20_selected_plan_20260901.json
challenge=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
runner=$repo/scripts/run_architects_llada_ttt_curve.py
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-arc15-hard81-100-confirm20-selected-20260901
remote_unit=arc-gh200b-architects-llada-arc15-hard81-100-confirm20-selected-20260901.service
local_unit=arc-finalize-gh200b-architects-llada-arc15-hard81-100-confirm20-selected-20260901.service

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
(cd "$prior_archive" && sha256sum -c --quiet SHA256SUMS)
if [[ ! -e "$plan" ]]; then
  python3 scripts/prepare_architects_llada_arc15_confirm81_100.py \
    --prior-plan "$prior_plan" --prior-archive "$prior_archive" \
    --challenges "$challenge" --runner "$runner" --output "$plan"
fi
readarray -t identity < <(python3 - "$plan" <<'PY'
import json, sys
p=json.load(open(sys.argv[1])); print(p["run_id"]); print(p["panel"]["challenge_sha256"])
PY
)
run_id=${identity[0]}
challenge_sha=${identity[1]}
[[ "$run_id" == architects_llada_arc15_hard81_100_confirm20_ttt16_r4_a8_b2_step16_gh200b_20260901 ]]
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then (cd "$archive" && sha256sum -c --quiet SHA256SUMS); exit 0; fi
[[ ! -e "$archive" ]]

bundle=$(mktemp -d /tmp/architects-llada-confirm81-100.XXXXXX)
mkdir -p "$bundle/data" "$bundle/scripts" "$bundle/src/modules"
install -m 0444 "$plan" "$bundle/plan.json"
python3 - "$challenge" "$bundle/data/arc15-hard81-100-challenges.json" <<'PY'
import json, sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
ids=[f"task_{n}" for n in range(81,101)]
o={k:{"train":s[k]["train"],"test":[{"input":r["input"]} for r in s[k]["test"]]} for k in ids}
Path(sys.argv[2]).write_text(json.dumps(o,sort_keys=True,separators=(",",":"))+"\n")
PY
[[ "$(sha256sum "$bundle/data/arc15-hard81-100-challenges.json" | awk '{print $1}')" == "$challenge_sha" ]]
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
remote_stage=${remote_bundle}.staging.$$
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test ! -e '$remote_bundle' && test ! -e '$remote_stage' && test ! -e '$remote_root' && mkdir -p '$remote_stage'"
rsync -a --checksum "$bundle/" "$host:$remote_stage/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_stage' && sha256sum -c --quiet SHA256SUMS && mv '$remote_stage' '$remote_bundle'"

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo -n systemd-run --uid=ubuntu --gid=ubuntu --unit='${remote_unit%.service}' --collect --property=RuntimeMaxSec=4800 env LLADA_CONFIRM_BUNDLE='$remote_bundle' LLADA_CONFIRM_CHALLENGES='$remote_bundle/data/arc15-hard81-100-challenges.json' /bin/bash '$remote_bundle/scripts/launch_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh'"
systemd-run --user --unit="${local_unit%.service}" --collect --property=RuntimeMaxSec=6000 \
  env LLADA_CONFIRM_PLAN="$plan" LLADA_CONFIRM_REMOTE_BUNDLE="$remote_bundle" \
  /bin/bash "$repo/scripts/finalize_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh"
