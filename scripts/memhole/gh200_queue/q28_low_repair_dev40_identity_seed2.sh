#!/bin/bash
# C18: standing queue only, after q22z; low + EOS repair, identity, second seed.
set -euo pipefail
JOB=/home/ubuntu/arc2026-staged/memhole/scripts/c18_20261013/c18_low_dev40_job.sh
printf '%s  %s\n' 4f58f0d216c9d15b55da87a3d826ac726cdc0f6168ef0453d35e54a1647b6c17 "$JOB" | sha256sum -c -
exec bash "$JOB" identity_seed2
