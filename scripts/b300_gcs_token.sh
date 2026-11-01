#!/bin/bash
# Refresh the 1-h GCS token on Keith's node every 45 min (scripts/b300_gcs_push.py reads /mnt/nvme/.gcs_token). Token never printed.
H=${H:-ubuntu@204.52.23.187}
while true; do
  T=$(/home/jcole75/google-cloud-sdk/bin/gcloud auth print-access-token --impersonate-service-account=fnx-cache-rw@arc-challenge-research-409722.iam.gserviceaccount.com 2>/dev/null)
  if [ -n "$T" ]; then printf '%s' "$T" | ssh -i $HOME/.ssh/arc2_gb300_ed25519 -o ConnectTimeout=15 $H 'umask 077; cat > /mnt/nvme/.gcs_token.new && mv /mnt/nvme/.gcs_token.new /mnt/nvme/.gcs_token' \
    && echo "$(date '+%F %T') token refreshed" || echo "$(date '+%F %T') token push FAILED"; else echo "$(date '+%F %T') mint FAILED"; fi
  sleep 2700
done
