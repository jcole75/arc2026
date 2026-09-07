#!/usr/bin/env bash
set -Eeuo pipefail
unit=${1:-arc-opencode-pro-next-compaction-training-v2-20260904.service}
pipeline=${2:-/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_compact_training_pipeline_next16_20260904}
staged=/home/ubuntu/arc2026-staged
bundle=$staged/opencode-pro-compact-development-20260904
runtime=$staged/opencode-pro-collection16-retry1-20260904
root=${3:-/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_development_arms_20260904}
own_unit=${4:-arc-opencode-pro-development-arms-20260904.service}
for _ in $(seq 1 5000); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 10 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
if [[ ! -f "$pipeline/PIPELINE_COMPLETE" ]]; then echo 'No completed training pipeline; this comparison is skipped.'; exit 0; fi
[[ -f "$pipeline/PIPELINE_COMPLETE" && -f "$pipeline/training/COMPLETE.json" ]]
[[ ! -e "$root" ]]
mkdir "$root"
python3 - "$pipeline" "$root" <<'PY'
import json,sys
from pathlib import Path
pipeline,root=map(Path,sys.argv[1:])
audit=json.loads((pipeline/'tokens/report.json').read_text())
done=json.loads((pipeline/'training/COMPLETE.json').read_text())
assert done['status']=='TRAINING_COMPLETE' and len(done['trace'])==audit['optimizer_updates']
updates=audit['checkpoint_updates']
assert 1<=len(updates)<=2
for u in updates:assert (pipeline/f'training/checkpoint-{u}/adapter/adapter_model.safetensors').is_file()
(root/'checkpoints.txt').write_text(''.join(str(u)+'\n' for u in updates))
(root/'generation_order.json').write_text(json.dumps({'replicates':[0,1],'order_per_replicate':['compact_base','original_champion']+[f'adapter_update_{u}' for u in updates],'query_labels_read':False},indent=2)+'\n')
PY
for replicate in 0 1; do
  /bin/bash "$staged/run_opencode_compact_bf16_arm_20260904.sh" "$bundle" "$runtime" "$root/base-r$replicate" "$replicate"
  /bin/bash "$staged/run_opencode_champion_arm_20260904.sh" "$bundle" "$runtime" "$root/champion-r$replicate" "$own_unit"
  while read -r update; do
    /bin/bash "$staged/run_opencode_compact_bf16_arm_20260904.sh" "$bundle" "$runtime" "$root/adapter-u$update-r$replicate" "$replicate" "$pipeline/training/checkpoint-$update/adapter"
  done < "$root/checkpoints.txt"
done
date -Is > "$root/ALL_ARMS_FROZEN"
