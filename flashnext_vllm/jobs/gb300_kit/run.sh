#!/bin/bash
# see README.md; env: GPU, DOCKER, WORK, TPS, LANES
exec bash "$(dirname "$0")/kit.sh" run "$@"
