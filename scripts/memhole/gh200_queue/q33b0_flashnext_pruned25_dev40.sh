#!/bin/bash
# C23d: q33 dev40 with a hash-verified routing-derived 25% mask; 3.5-hour total cap.
set -Eeuo pipefail
exec bash /home/ubuntu/arc2026-staged/memhole/c23b_20261015/c23_flashnext_job.sh prune25 "$@"
