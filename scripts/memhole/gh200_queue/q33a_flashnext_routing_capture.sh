#!/bin/bash
# C23b: Training-only 60-task routing capture; 75-minute total cap.
set -Eeuo pipefail
exec bash /home/ubuntu/arc2026-staged/memhole/c23b_20261015/c23_flashnext_job.sh capture "$@"
