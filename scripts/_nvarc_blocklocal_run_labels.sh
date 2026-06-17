#!/usr/bin/env bash
# Shared run/report labeling for DiffusionBlocks block-local NVARC runs.
# Source from run_nvarc_qwen2b_diffusionblocks_blocklocal_*.sh wrappers.

nvarc_blocklocal_run_label() {
  local grid="${1:-on}"
  grid="${grid//;/,}"
  grid="${grid// /}"
  grid="${grid,,}"
  case "$grid" in
    on|true|1|enabled|blocklocal|block_local)
      echo "blocklocal_ON"
      ;;
    off|false|0|disabled|baseline|full)
      echo "blocklocal_baseline"
      ;;
    off,on|on,off)
      echo "blocklocal_ab_grid"
      ;;
    *)
      echo "blocklocal_${grid//,/_}"
      ;;
  esac
}

nvarc_blocklocal_apply_run_labels() {
  local stamp="$1"
  local scope="${2:-smoke}"
  local grid="${NVARC_DBLOCK_LOCAL_GRID:-on}"
  local run_label
  run_label="$(nvarc_blocklocal_run_label "$grid")"
  export NVARC_DBLOCK_LOCAL_RUN_LABEL="$run_label"

  REPORT_PREFIX="${REPORT_PREFIX:-nvarc_qwen2b_${run_label}_${scope}_${stamp}}"
  case "$run_label" in
    blocklocal_ON)
      REPORT_TITLE="${REPORT_TITLE:-NVARC Qwen2B block-local ON (tail block LoRA) ${scope}}"
      ;;
    blocklocal_baseline)
      REPORT_TITLE="${REPORT_TITLE:-NVARC Qwen2B block-local baseline (full LoRA) ${scope}}"
      ;;
    blocklocal_ab_grid)
      REPORT_TITLE="${REPORT_TITLE:-NVARC Qwen2B block-local A/B grid ${scope}}"
      ;;
    *)
      REPORT_TITLE="${REPORT_TITLE:-NVARC Qwen2B block-local ${run_label} ${scope}}"
      ;;
  esac
  RUN_TITLE_TEMPLATE="${RUN_TITLE_TEMPLATE:-nvarc_qwen2b_${run_label}_${scope}_combo{combo_id}}"
  export REPORT_PREFIX REPORT_TITLE RUN_TITLE_TEMPLATE
}
