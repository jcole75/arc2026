#!/bin/bash
# see README.md; env: GPU, DOCKER, WORK
exec bash "$(dirname "$0")/kit.sh" setup "$@"
