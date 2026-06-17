#!/usr/bin/env bash
set -euo pipefail

export NUMERICCHARS_PREFIX=LFM25_8B_A1B_NUMERICCHARS
export NUMERICCHARS_MODEL_CONFIG_MODULE=lfm25_8b_a1b_numericchars_nvarc
export NUMERICCHARS_MODEL_PATH="${LFM25_8B_A1B_NUMERICCHARS_MODEL_PATH:-/media/jcole75/8T/arc2026-models/lfm/LFM2.5-8B-A1B-numericchars-textonly}"
export NUMERICCHARS_RUN_SLUG=lfm25_8b_a1b_numericchars

exec bash "$(dirname "$0")/run_numericchars_causal_pretrain1k_ttt_airv.sh"
