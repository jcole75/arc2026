#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
RUNS_ROOT="$BASE/runs"
CRITIC_RUN="$RUNS_ROOT/drm_w2048_step1600k_ttt5k_path_critic_rl_20260809"
GSPO12_RUN="$RUNS_ROOT/drm_w2048_step1600k_ttt5k_gspo12_rl_20260809"
GDSD_RUN="$RUNS_ROOT/drm_w2048_step1600k_ttt5k_gdsd_tlc_rl_20260809"
EGSPO_RUN="$RUNS_ROOT/drm_w2048_step1600k_ttt5k_egspo_sa_rl_20260809"
DPO_RUN="$RUNS_ROOT/drm_w2048_step1600k_ttt5k_pairwise_dpo_rl_20260809"
TRAFL_RUN="$RUNS_ROOT/drm_w2048_step1600k_ttt5k_trafl_rl_20260809"
RSPO_RUN="$RUNS_ROOT/drm_w2048_step1600k_ttt5k_rspo_rl_20260809"
OUTPUT_DIR="${DRM_OUTPUT_DIR:-$RUNS_ROOT/drm_w2048_step1600k_ttt5k_rl_queue_summary_20260809}"

mkdir -p "$OUTPUT_DIR"
cd "$ROOT"
export PYTHONPATH="$ROOT"

while ! test -f "$CRITIC_RUN/PATH_CRITIC_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for path-state critic RL screen"
  sleep 30
done
while ! test -f "$GSPO12_RUN/GSPO12_DECISION_COMPLETE"; do
  echo "[$(date -Is)] waiting for conditional GSPO-12 decision or result"
  sleep 30
done
while ! test -f "$GDSD_RUN/GDSD_TLC_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for GDSD-TLC RL screen"
  sleep 30
done
while ! test -f "$EGSPO_RUN/EGSPO_SA_DECISION_COMPLETE"; do
  echo "[$(date -Is)] waiting for conditional EGSPO-SA decision or result"
  sleep 30
done
while ! test -f "$DPO_RUN/PAIRWISE_DPO_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for pairwise-DPO RL screen"
  sleep 30
done
while ! test -f "$TRAFL_RUN/TRAFL_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for TraFL RL screen"
  sleep 30
done
while ! test -f "$RSPO_RUN/RSPO_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for RSPO RL screen"
  sleep 30
done

"$PY" scripts/summarize_w2048_rl_queue.py \
  --runs-root "$RUNS_ROOT" --output-dir "$OUTPUT_DIR"
test -s "$OUTPUT_DIR/combined_summary.json"
test -s "$OUTPUT_DIR/combined_summary.md"
touch "$OUTPUT_DIR/RL_QUEUE_SUMMARY_COMPLETE"
echo "[$(date -Is)] consolidated width-2048 RL queue summary complete"
