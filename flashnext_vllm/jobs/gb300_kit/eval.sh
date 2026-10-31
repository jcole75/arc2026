#!/bin/bash
# see README.md: eval.sh LINE STEP [GPU] [MODEL=k256]  x3 holdout judge (STEP 0 = base model of MODEL)
exec bash "$(dirname "$0")/kit.sh" eval "$@"
