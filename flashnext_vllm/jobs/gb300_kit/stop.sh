#!/bin/bash
# see README.md: stop.sh [LINE|all] stops lines after their next saved step
exec bash "$(dirname "$0")/kit.sh" stop "$@"
