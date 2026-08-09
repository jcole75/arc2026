#!/usr/bin/env bash
set -euo pipefail

# Wait for head-to-head AIRV-8/64 eval to complete, then run Generalized GRPO on the best post-TTT checkpoint.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
HEADTOHEAD_RUN="/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_airv8_select64_20260805"
SENTINEL="$HEADTOHEAD_RUN/AIRV8_SELECT_AIRV64_COMPLETE"

echo "Waiting for head-to-head eval to finish sentinel: $SENTINEL ..."
while [[ ! -f "$SENTINEL" ]]; do
  sleep 15
done

echo "[$(date -Is)] Head-to-head eval completed! Identifying best post-TTT checkpoint..."

# Use python to extract best arm and winner TTT step from final_summary.json
BEST_INFO=$("$PY" - "$HEADTOHEAD_RUN/final_summary.json" <<'PY_BEST'
import json, sys
data = json.load(open(sys.argv[1]))
best_arm = None
best_score = -1.0
best_step = 2000

for arm, d in data.items():
    m = d.get('airv64_metrics', {})
    p2 = m.get('pass@2') or 0.0
    p1 = m.get('pass@1') or 0.0
    da = m.get('dense_accuracy') or 0.0
    score = (p2, p1, da)
    if score > (best_score if isinstance(best_score, tuple) else (-1.0, -1.0, -1.0)):
        best_score = score
        best_arm = arm
        best_step = d.get('winner_step', 2000)

print(f"{best_arm}:{best_step}")
PY_BEST
)

BEST_ARM="${BEST_INFO%%:*}"
BEST_STEP="${BEST_INFO##*:}"

echo "Best post-TTT checkpoint identified: Arm=$BEST_ARM, Step=$BEST_STEP"

CHECKPOINT="$HEADTOHEAD_RUN/$BEST_ARM/checkpoints/step_$BEST_STEP"
if [[ "$BEST_ARM" == "edit_elastic" ]]; then
  CONFIG="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
else
  CONFIG="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval"
fi

CONFIG_FILE="$HEADTOHEAD_RUN/$BEST_ARM/checkpoints/all_config.yaml"
[[ ! -f "$CONFIG_FILE" ]] && CONFIG_FILE="$ROOT/configs/$CONFIG.yaml"

OUT_DIR="/media/jcole75/8T/arc2026-runs/drm_w2048_${BEST_ARM}_step1225k_generalized_grpo100_20260805"

echo "Launching Generalized GRPO RL test on $CHECKPOINT ..."
DRM_POST_TTT_CHECKPOINT="$CHECKPOINT" \
DRM_POST_TTT_CONFIG="$CONFIG_FILE" \
DRM_RL_OUT_DIR="$OUT_DIR" \
DRM_TTT_CONFIG="$CONFIG" \
  "$ROOT/scripts/test_best_drm_generalized_grpo.sh"
