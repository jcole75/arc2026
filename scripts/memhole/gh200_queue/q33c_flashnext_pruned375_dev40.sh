#!/bin/bash
# C23b: q33 dev40 with a hash-verified routing-derived 37.5% mask.
set -Eeuo pipefail
exec bash /home/ubuntu/arc2026-staged/memhole/c23b_20261015/c23_flashnext_job.sh prune375 "$@"
