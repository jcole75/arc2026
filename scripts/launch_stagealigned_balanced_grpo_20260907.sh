#!/usr/bin/env bash
set -Eeuo pipefail

remote_host=${1:-ubuntu@192.222.56.189}
ssh_key=${ARC_GH200_SSH_KEY:-/home/jcole75/.ssh/tpu_key}
current_bundle=/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907
current_result=$current_bundle/RESULT.json
current_archive=/media/jcole75/8T/arc2026-runs/arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907
balanced_bundle=/home/ubuntu/arc2026-staged/qwen38-27b-stage-aligned-balanced-grpo-train-v1-20260907
validation_bundle=/home/ubuntu/arc2026-staged/arc2-eval-support-fold-hard15-stagealigned-balanced-grpo27-v1-20260907
training_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_27b_stage_aligned_balanced_grpo_train_v1_20260907
validation_root=/lambda/nfs/east-3/arc2026-drm/runs/arc2_eval_support_fold_hard15_stagealigned_balanced_grpo27_v1_20260907
training_unit=arc-qwen38-27b-stage-aligned-balanced-grpo-train-v1-20260907.service
validation_unit=arc2-eval-support-fold-hard15-stagealigned-balanced-grpo27-v1-20260907.service

hold=/home/jcole75/arc2026/eval_out/qwen38_27b_stage_aligned_balanced_grpo_train_v1_20260907/RESEARCH_HOLD.json
if [[ -f "$hold" ]]; then
  echo "Balanced GRPO is held pending matched-control review: $hold" >&2
  exit 1
fi
[[ -f "$current_result" ]]
[[ -f "$current_archive/RESULT.json" ]]
[[ -f "$current_archive/SHA256SUMS.absolute" ]]
sha256sum -c --quiet "$current_archive/SHA256SUMS.absolute"
python3 - "$current_result" "$current_archive/RESULT.json" <<'PY'
import hashlib,json,sys
result_path,archive_path=sys.argv[1:]
result=json.load(open(result_path)); archived=json.load(open(archive_path))
assert result==archived
assert result['status']=='frozen_scored'
assert result['scored_host_side_after_all_arms_frozen'] is True
assert result['evaluation_query_answers_used'] is False
assert result['original_evaluation_queries_present'] is False
assert len(result['arms'])==1
arm=result['arms'][0]
# A full neighboring 32-group sweep is justified only after the stage-aligned
# adapter beats the frozen 2/15 unadapted hard-panel control.  A non-improving
# result may receive a separately prepared eight-group smoke, but this launcher
# must fail closed rather than spend the full GH200 budget automatically.
assert float(arm['official_equivalent_top2_points']) > 2.0
PY

ssh -i "$ssh_key" -o BatchMode=yes "$remote_host" \
  "set -Eeuo pipefail
   test -z \"\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\"
   test ! -e '$training_root'
   test ! -e '$validation_root'
   cd '$balanced_bundle' && sha256sum -c --quiet SHA256SUMS
   cd '$validation_bundle' && sha256sum -c --quiet SHA256SUMS
   sudo install -m 0644 '$balanced_bundle/$training_unit' '/etc/systemd/system/$training_unit'
   sudo install -m 0644 '$validation_bundle/$validation_unit' '/etc/systemd/system/$validation_unit'
   sudo systemctl daemon-reload
   sudo systemctl start --no-block '$training_unit'
   for _ in \$(seq 1 20); do
     state=\$(systemctl show '$training_unit' -p ActiveState --value)
     [[ \"\$state\" == active || \"\$state\" == activating ]] && break
     sleep 1
   done
   [[ \"\$state\" == active || \"\$state\" == activating ]]
   sudo systemctl start --no-block '$validation_unit'
   systemctl show '$training_unit' -p ActiveState -p MainPID --no-pager
   systemctl show '$validation_unit' -p ActiveState -p MainPID --no-pager"

python3 - "$current_result" <<'PY'
import datetime,json,sys
result=json.load(open(sys.argv[1])); arm=result['arms'][0]
receipt={
  'schema':'stagealigned-balanced-grpo-launch-receipt-v1',
  'launched_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'launch_gate':{
    'current_validation_status':result['status'],
    'current_top1_points':arm['official_equivalent_top1_points'],
    'current_top2_points':arm['official_equivalent_top2_points'],
    'current_elapsed_seconds':arm['elapsed_seconds'],
    'current_result_sha256':__import__('hashlib').sha256(open(sys.argv[1],'rb').read()).hexdigest(),
    'required_top2_points_strictly_greater_than':2.0,
  },
  'training_unit':'arc-qwen38-27b-stage-aligned-balanced-grpo-train-v1-20260907.service',
  'validation_unit':'arc2-eval-support-fold-hard15-stagealigned-balanced-grpo27-v1-20260907.service',
  'query_labels_visible_to_model':False,
}
open('/home/jcole75/arc2026/eval_out/qwen38_27b_stage_aligned_balanced_grpo_train_v1_20260907/LAUNCH_RECEIPT.json','w').write(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
print(json.dumps(receipt,sort_keys=True))
PY
