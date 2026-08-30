#!/usr/bin/env bash
set -Eeuo pipefail

BUNDLE=/home/ubuntu/arc2026-staged/w512-conjoint-verifier5k-v2-preflight3-20260830
ROOT=$BUNDLE/drm
PY=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
SOURCE=/home/ubuntu/arc2026-staged/w512-conjoint-verifier5k-v2-20260830/source/step_20000
RUN_ROOT=/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier5k_v2_preflight3_gh200a_20260830
CONFIG=cfg_pretrain_support_idfree_w512_c4_candidate_conditioned_input_denoising_pilot
NVARC=/lambda/nfs/east-3/arc2026-drm/data/drm_pool_nvarc_v2_all_seed42
MEGA=/lambda/nfs/east-3/arc2026-drm/data/drm_pool_arc_mega_8m_seed1039
ARCGEN=/lambda/nfs/east-3/arc2026-drm/data/drm_pool_arc_gen_v2_all_seed2036

trap 'rc=$?; if (( rc != 0 )); then mkdir -p "$RUN_ROOT"; printf "rc=%s\nfailed_at=%s\n" "$rc" "$(date -Is)" >"$RUN_ROOT/FAILED"; fi' EXIT
[[ "$(id -un)" == ubuntu && ! -e "$RUN_ROOT" && -s "$SOURCE" ]]
mkdir -p "$RUN_ROOT/checkpoints" "$RUN_ROOT/wandb"
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled WANDB_DIR="$RUN_ROOT/wandb" DRM_TRAIN_METRICS_JSONL="$RUN_ROOT/train_metrics.jsonl"

"$PY" -m pytest -q \
  tests/test_input_denoising_adapter.py::test_conjoint_output_direction_sanitizes_ignore_label_padding \
  tests/test_candidate_input_verifier_eval.py
"$PY" -m torch.distributed.run \
  --nproc-per-node 1 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
  pretrain.py --config-name "$CONFIG" \
  "data_paths=[$NVARC,$MEGA,$ARCGEN]" \
  '+data_sampling_weights=[0.80,0.15,0.05]' +data_sampling_weight_unit=example \
  global_batch_size=128 load_checkpoint="$SOURCE" resume_checkpoint_state=false \
  project_name=null seed=42 max_steps=1 stop_after_steps=1 \
  checkpoint_path="$RUN_ROOT/checkpoints" checkpoint_interval_steps=1 checkpoint_keep=2 \
  run_name=w512_conjoint_verifier_preflight3_gh200a_20260830 \
  2>&1 | tee "$RUN_ROOT/run.log"
[[ -s "$RUN_ROOT/checkpoints/step_1" && -s "$RUN_ROOT/train_metrics.jsonl" ]]
touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
trap - EXIT
