#!/bin/bash
# C16: picked up by the standing queue; never launch by hand.
set -euo pipefail
JOB=/home/ubuntu/arc2026-staged/memhole/scripts/memhole/gh200_queue/c16_program_dev40_job.sh
printf '%s  %s\n' 79dd9d7c24649a521a8660527d7bc82bfe8318d4d8fe6a6092cdb11f47bd5959 "$JOB" | sha256sum -c -
exec bash "$JOB" direct_then_program
