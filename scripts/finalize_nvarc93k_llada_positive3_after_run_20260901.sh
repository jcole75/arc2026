#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
run_unit=arc-local3090-nvarc93k-llada-positive3-after-upload-20260901.service
run_root=$repo/eval_out/nvarc93k_llada_positive3_local3090_20260901
audit_root=/media/jcole75/8T/arc2026-runs/nvarc93k_llada_step16_positive3_gate_20260901
llada_archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_20260901
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
task_ids=3dc255db,c7f57c3e,d35bdbdc

while systemctl --user is-active --quiet "$run_unit"; do
  sleep 30
done
[[ "$(systemctl --user show "$run_unit" -p Result --value)" == success ]]

if [[ -e "$audit_root/AUDIT_COMPLETE" ]]; then
  (cd "$audit_root" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$audit_root" ]]
cd "$repo"
"$repo/.venv/bin/python" -u scripts/audit_nvarc93k_llada_positive3_gate.py \
  --nvarc-run "$run_root" \
  --llada-archive "$llada_archive" \
  --challenges "$challenge" \
  --solutions "$solutions" \
  --task-ids "$task_ids" \
  --output-dir "$audit_root"
