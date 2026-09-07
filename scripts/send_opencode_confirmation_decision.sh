#!/usr/bin/env bash
set -Eeuo pipefail
unit=arc-opencode-pro-confirmation-selection-watch-20260904.service
decision=/media/jcole75/8T/arc2026-runs/opencode_pro_confirmation_candidate_20260904.json
for _ in $(seq 1 3550); do
  state=$(systemctl --user show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 60 ;; *) break ;; esac
done
[[ "$(systemctl --user show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl --user show "$unit" -p Result --value)" == success ]]
[[ -f "$decision" ]]
# Publish only after the complete file arrives; the remote queue waits on its final name.
scp -q -i /home/jcole75/.ssh/tpu_key "$decision" ubuntu@192.222.56.189:/home/ubuntu/arc2026-staged/opencode_pro_confirmation_candidate_20260904.json.pending
ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key ubuntu@192.222.56.189 \
  'test ! -e /home/ubuntu/arc2026-staged/opencode_pro_confirmation_candidate_20260904.json && mv /home/ubuntu/arc2026-staged/opencode_pro_confirmation_candidate_20260904.json.pending /home/ubuntu/arc2026-staged/opencode_pro_confirmation_candidate_20260904.json'
