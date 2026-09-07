#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
dev_run=architects_llada_arc15_hard51_60_dev10_settings_b2_gh200b_retry1_20260901
dev_archive=/media/jcole75/8T/arc2026-runs/$dev_run
plan=$repo/docs/experiments/architects_llada_arc15_hard61_80_confirm20_selected_plan_20260901.json
runner=$repo/scripts/run_architects_llada_ttt_curve.py
challenge=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-arc15-hard61-80-confirm20-selected-20260901
remote_launcher=$remote_bundle/scripts/launch_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh
remote_unit=arc-gh200b-architects-llada-arc15-hard61-80-confirm20-selected-20260901.service
local_unit=arc-finalize-gh200b-architects-llada-arc15-hard61-80-confirm20-selected-20260901.service

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ -s "$runner" && -s "$challenge" ]]

say "waiting for immutable dev10 selection archive"
while [[ ! -e "$dev_archive/AUDIT_COMPLETE" ]]; do
  if systemctl --user is-failed --quiet \
    arc-finalize-gh200b-architects-llada-arc15-hard51-60-dev10-settings-b2-retry1-20260901.service; then
    say "dev10 finalizer failed" >&2
    exit 13
  fi
  sleep 20
done
(cd "$dev_archive" && sha256sum -c --quiet SHA256SUMS)

tmp_dir=$(mktemp -d "$repo/docs/experiments/.llada-confirm20-plan.XXXXXX")
tmp_plan=$tmp_dir/plan.json
cleanup() {
  [[ -z "${tmp_dir:-}" || ! -d "$tmp_dir" ]] || rm -rf -- "$tmp_dir"
  [[ -z "${bundle_stage:-}" || ! -d "$bundle_stage" ]] || rm -rf -- "$bundle_stage"
}
trap cleanup EXIT
python3 scripts/prepare_architects_llada_arc15_confirm20.py \
  --dev-archive "$dev_archive" \
  --runner "$runner" \
  --output "$tmp_plan"
python3 -m json.tool "$tmp_plan" >/dev/null
if [[ -e "$plan" ]]; then
  cmp -s "$tmp_plan" "$plan" || { say "existing frozen confirm plan differs" >&2; exit 17; }
  rm -f -- "$tmp_plan"
  tmp_plan=
else
  mv "$tmp_plan" "$plan"
  tmp_plan=
fi
rm -rf -- "$tmp_dir"
tmp_dir=

readarray -t identity < <(python3 - "$plan" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1]))
print(plan["run_id"])
print(plan["runtime"]["runner_sha256"])
PY
)
run_id=${identity[0]}
runner_sha=${identity[1]}
[[ "$run_id" =~ ^architects_llada_arc15_hard61_80_confirm20_[a-zA-Z0-9_]+_step(0|5|16)_gh200b_20260901$ ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == "$runner_sha" ]]
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id

if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "confirm20 already audited: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]

bundle_stage=$(mktemp -d /tmp/architects-llada-confirm20-bundle.XXXXXX)
mkdir -p "$bundle_stage/data" "$bundle_stage/scripts" "$bundle_stage/src/modules"
install -m 0444 "$plan" "$bundle_stage/plan.json"
python3 - "$challenge" "$bundle_stage/data/arc15-hard51-80-challenges.json" <<'PY'
import json
import sys
from pathlib import Path

source = json.loads(Path(sys.argv[1]).read_text())
task_ids = [f"task_{number}" for number in range(51, 81)]
subset = {}
for task_id in task_ids:
    task = source[task_id]
    subset[task_id] = {
        "train": task["train"],
        "test": [{"input": row["input"]} for row in task["test"]],
    }
Path(sys.argv[2]).write_text(
    json.dumps(subset, sort_keys=True, separators=(",", ":")) + "\n"
)
PY
[[ "$(sha256sum "$bundle_stage/data/arc15-hard51-80-challenges.json" | awk '{print $1}')" == \
  0d5f81a0b5655d507533f50762268c21a322d5468f1a81059eec24cc61691563 ]]
install -m 0555 "$runner" "$bundle_stage/scripts/run_architects_llada_ttt_curve.py"
install -m 0555 scripts/launch_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh \
  "$bundle_stage/scripts/launch_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh"
install -m 0444 src/__init__.py "$bundle_stage/src/__init__.py"
install -m 0444 src/modules/__init__.py "$bundle_stage/src/modules/__init__.py"
install -m 0444 src/modules/architects_llada_runner.py "$bundle_stage/src/modules/architects_llada_runner.py"
install -m 0444 src/modules/grid_utils.py "$bundle_stage/src/modules/grid_utils.py"
manifest=$(mktemp)
(cd "$bundle_stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$bundle_stage/SHA256SUMS"
(cd "$bundle_stage" && sha256sum -c --quiet SHA256SUMS)

remote_stage=${remote_bundle}.staging.$$
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_bundle' && test ! -e '$remote_stage' && mkdir -p '$remote_stage' && test ! -e '$remote_root'"
rsync -a --checksum "$bundle_stage/" "$host:$remote_stage/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_stage' && sha256sum -c --quiet SHA256SUMS && mv '$remote_stage' '$remote_bundle'"
rm -rf -- "$bundle_stage"
bundle_stage=

if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "systemctl is-active --quiet '$remote_unit' || systemctl is-failed --quiet '$remote_unit'"; then
  say "refusing duplicate or stale remote confirm unit" >&2
  exit 19
fi
say "launching frozen confirm20 winner $run_id"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo -n systemd-run --uid=ubuntu --gid=ubuntu --unit='${remote_unit%.service}' --collect --property=RuntimeMaxSec=4800 \
    env LLADA_CONFIRM_BUNDLE='$remote_bundle' /bin/bash '$remote_launcher'"

if systemctl --user is-active --quiet "$local_unit" || systemctl --user is-failed --quiet "$local_unit"; then
  say "refusing duplicate or stale local confirm finalizer" >&2
  exit 23
fi
systemd-run --user --unit="${local_unit%.service}" --collect --property=RuntimeMaxSec=6000 \
  env LLADA_CONFIRM_PLAN="$plan" /bin/bash \
  "$repo/scripts/finalize_gh200b_architects_llada_arc15_hard61_80_confirm20_20260901.sh"
say "confirm20 and independent finalizer launched"
