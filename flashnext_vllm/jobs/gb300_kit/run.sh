#!/bin/bash
# see README.md: run.sh LINE GPU [K=V ...] runs one line; run_all.sh launches the planned lines
exec bash "$(dirname "$0")/kit.sh" run "$@"
