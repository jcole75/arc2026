#!/usr/bin/env bash
set -euo pipefail

export NUMERICCHARS_PREFIX=GEMMA4_12B_NUMERICCHARS
export NUMERICCHARS_MODEL_CONFIG_MODULE=gemma4_12b_numericchars_nvarc
export NUMERICCHARS_MODEL_PATH="${GEMMA4_12B_NUMERICCHARS_MODEL_PATH:-/media/jcole75/8T/arc2026-models/gemma/gemma-4-12b-it-numericchars-textonly}"
export NUMERICCHARS_RUN_SLUG=gemma4_12b_numericchars

exec bash "$(dirname "$0")/run_numericchars_causal_pretrain1k_ttt_airv.sh"
