#!/usr/bin/env bash
set -Eeuo pipefail

# Local-to-GH200 guarded handoff.  Never mutate the DRM source snapshot while
# the W1280 factorial is active; the native CodeT5 queue uses a separate tree.

HOST="${GH200_HOST:-ubuntu@192.222.50.245}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
LOCAL_ROOT="${LOCAL_ROOT:-/home/jcole75/arc2026}"
REMOTE_ROOT="$BASE/repo_codet5_support_20260815"
FACTORIAL="$BASE/runs/drm_w1280_codet5_edit_factorial_arc1easy24_20260815"
W512="$BASE/runs/drm_w512_support_codet5_arc1easy24_12k_b64_20260815"
LARGE_RUN="$BASE/runs/drm_w1280_large_support_encoders_arc1easy24_20260815"
POLL_SECONDS="${HANDOFF_POLL_SECONDS:-30}"

echo "[handoff] waiting for immutable factorial source lineage: $FACTORIAL"
while ! ssh -o BatchMode=yes "$HOST" "test -s '$FACTORIAL/COMPLETE'"; do
  if ssh -o BatchMode=yes "$HOST" "test -s '$FACTORIAL/FAILED'"; then
    echo "[handoff] factorial failed; refusing source synchronization" >&2
    exit 1
  fi
  sleep "$POLL_SECONDS"
done

cd "$LOCAL_ROOT/drm/DenoisingRecursionModels"
if ssh -o BatchMode=yes "$HOST" "test -e '$W512/STARTED'"; then
  echo "[handoff] W512 is active; validating its immutable contract and skipping source synchronization"
  queue_sha256="$(sha256sum scripts/queue_gh200_w1280_large_support_encoders_arc1.sh | cut -d' ' -f1)"
  audit_sha256="$(sha256sum prompt_length_preflight.json | cut -d' ' -f1)"
  consolidator_sha256="$(sha256sum "$LOCAL_ROOT/scripts/consolidate_arc1_support_experiments.py" | cut -d' ' -f1)"
  consolidation_queue_sha256="$(sha256sum "$LOCAL_ROOT/scripts/queue_gh200_arc1_support_consolidation.sh" | cut -d' ' -f1)"
  ssh -o BatchMode=yes "$HOST" "
    set -Eeuo pipefail
    cd '$REMOTE_ROOT'
    sha256sum -c '$W512/source_contract.sha256' >/dev/null
    printf '%s  %s\n' '$queue_sha256' scripts/queue_gh200_w1280_large_support_encoders_arc1.sh | sha256sum --check --status
    printf '%s  %s\n' '$audit_sha256' prompt_length_preflight.json | sha256sum --check --status
    printf '%s  %s\n' '$consolidator_sha256' scripts/consolidate_arc1_support_experiments.py | sha256sum --check --status
    printf '%s  %s\n' '$consolidation_queue_sha256' scripts/queue_gh200_arc1_support_consolidation.sh | sha256sum --check --status
  "
else
  echo "[handoff] synchronizing reviewed original-encoding support implementation"
  source_files=(
    pretrain.py
    puzzle_dataset.py
    initialize_codet5_residual_from_checkpoint.py
    prompt_length_preflight.json
    models/codet5_support.py
    models/recursive_reasoning/rm.py
    configs/arch/drm_support_w1280_c4_codet5_large_residual.yaml
    configs/arch/drm_support_w1280_c4_giotto_residual.yaml
    configs/arch/drm_support_w1280_c4_t5gemma2_1b_residual.yaml
    configs/arch/drm_support_w1280_c4_nvarc_qwen4b_residual.yaml
    configs/cfg_local_arc1_easy_support_w1280_codet5_large_residual_eval.yaml
    configs/cfg_local_arc1_easy_support_w1280_giotto_residual_eval.yaml
    configs/cfg_local_arc1_easy_support_w1280_t5gemma2_1b_residual_eval.yaml
    configs/cfg_local_arc1_easy_support_w1280_nvarc_qwen4b_residual_eval.yaml
    scripts/merge_t5gemma_longmix_encoder.py
    scripts/queue_gh200_w1280_large_support_encoders_arc1.sh
    tests/test_support_context.py
  )
  rsync -a --relative "${source_files[@]}" "$HOST:$REMOTE_ROOT/"
  rsync -a \
    "$LOCAL_ROOT/scripts/consolidate_arc1_support_experiments.py" \
    "$LOCAL_ROOT/scripts/queue_gh200_arc1_support_consolidation.sh" \
    "$HOST:$REMOTE_ROOT/scripts/"
fi

echo "[handoff] transferring pretrained models without altering local sources"
rsync -a --partial /kaggle/input/codet5-large/ \
  "$HOST:$BASE/models/codet5_large_20260815/"
rsync -a --partial /media/jcole75/Acer/arc2026-models/giotto/arc-model/ \
  "$HOST:$BASE/models/giotto_longt5_20260815/"
ssh -o BatchMode=yes "$HOST" "
set -Eeuo pipefail
printf '%s  %s\n' c2b6a121f45589a9fd20d618c192cd7253be1ab686139540fb8ed90e2bc7f6ce '$BASE/models/codet5_large_20260815/pytorch_model.bin' | sha256sum --check --status
printf '%s  %s\n' 48a55bb4f2f6b8451ba8742fd1c886cdc9b80b87ca78846cc8767c847985ba20 '$BASE/models/giotto_longt5_20260815/model.safetensors' | sha256sum --check --status
printf '%s  %s\n' 416e2ceb221f7a0550bdb91fdfa887533940e6097a190ab442452936f55da7b7 '$BASE/models/t5gemma2_1b_longmix_chunk129_merged_20260815/model.safetensors' | sha256sum --check --status
printf '%s  %s\n' 1202e74ebd50fe7d29432748d02d252e1d477d419fbf856596b1a0feae9a3461 '$BASE/models/t5gemma2_1b_longmix_chunk129_merged_20260815/merge_manifest.json' | sha256sum --check --status
printf '%s  %s\n' 379de219f74a1402a67d26fe7dcacdacadbf686947e08e41117dd9c884ee4529 '/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/models/qwen3_4b_grids15_sft139/model-00001-of-00002.safetensors' | sha256sum --check --status
printf '%s  %s\n' 3b8470b83355ccbc527afcb7a77664bd679e63899a80e79169c016658e6b92e0 '/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/models/qwen3_4b_grids15_sft139/model-00002-of-00002.safetensors' | sha256sum --check --status
printf '%s  %s\n' 932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0 '/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/models/qwen3_4b_grids15_sft139/config.json' | sha256sum --check --status
printf '%s  %s\n' af6b9e855f9db3192bd9152607708ebd7700b40f9fc5f792a26af70150a96cd5 '/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/models/qwen3_4b_grids15_sft139/tokenizer.json' | sha256sum --check --status
printf '%s  %s\n' e1912aeba4050616cbfe01b34df3f3df2818207eda0056f6eb87c2336936ea90 '/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/models/qwen3_4b_grids15_sft139/tokenizer_config.json' | sha256sum --check --status
cd '$REMOTE_ROOT'
bash -n scripts/queue_gh200_w1280_large_support_encoders_arc1.sh
'$BASE/venv/bin/python' -m pytest -q tests/test_support_context.py tests/test_finetune_checkpoint.py
if tmux has-session -t drm_w1280_large_support_20260815 2>/dev/null; then
  echo '[handoff] large-support tmux already exists'
else
  tmux new-session -d -s drm_w1280_large_support_20260815 \
    \"cd '$REMOTE_ROOT' && exec bash scripts/queue_gh200_w1280_large_support_encoders_arc1.sh\"
fi
if tmux has-session -t arc1_support_consolidation_20260815 2>/dev/null; then
  echo '[handoff] consolidation tmux already exists'
else
  tmux new-session -d -s arc1_support_consolidation_20260815 \
    \"cd '$REMOTE_ROOT' && exec bash scripts/queue_gh200_arc1_support_consolidation.sh\"
fi
"

sleep 2
ssh -o BatchMode=yes "$HOST" "
test -s '$LARGE_RUN/QUEUED'
test ! -e '$LARGE_RUN/STARTED'
tail -5 '$LARGE_RUN/run.log'
"
echo "[handoff] complete; larger encoders are queued behind $W512"
