#!/usr/bin/env bash
set -Eeuo pipefail

# Wait for the complete reduced-dev50 LR/exposure comparison, then launch the
# matched normalized-vs-exact action-likelihood RL pair from the best retained
# short-TTT checkpoint. The external 102k reference is never selected here.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_short_ttt_exact_action_rl_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SWEEP_RUN="${DRM_TTT_LR_SWEEP_RUN:-$BASE/runs/drm_w2048_dev50_ttt_lr_sweep_20260811}"
WAIT_MARKER="$SWEEP_RUN/TTT_LR_SWEEP_SUMMARY_COMPLETE"
SUMMARY="$SWEEP_RUN/summary.json"
RAW_DIAGNOSTIC="${DRM_RAW_DIAGNOSTIC_RUN:-$BASE/runs/drm_w2048_dev50_raw_vs_ema_lr1e5_20260811}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_short_ttt_exact_action_rl_20260811}"
SOURCE_LINEAGE_ROOT="${DRM_SOURCE_LINEAGE_ROOT:-$BASE/repo_w2048_pmpo_20260811}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for complete reduced-dev50 TTT LR sweep"
  sleep 30
done
while ! test -f "$RAW_DIAGNOSTIC/RAW_EMA_DIAGNOSTIC_COMPLETE"; do
  echo "[$(date -Is)] waiting for reduced-dev50 raw-vs-EMA diagnostic"
  sleep 30
done
if test -f "$RAW_DIAGNOSTIC/RAW_OUTPERFORMS_CROSS_LR"; then
  echo "raw learner outperformed the cross-LR EMA source; refusing stale source selection" >&2
  exit 3
fi

mkdir -p "$RUN"
eval "$("$PY" - "$SUMMARY" "$RUN/source_selection.json" <<'PY_SELECT'
import hashlib, json, shlex, sys
from pathlib import Path
summary_path,output=map(Path,sys.argv[1:])
summary=json.loads(summary_path.read_text())
assert summary["status"]=="complete" and summary["airv"]==8
assert summary["selection_uses_query_labels"] is True
row=summary["best_short_available"]
assert row is not None and row["kind"]=="new_short_curve"
checkpoint=Path(row["checkpoint"]); assert checkpoint.is_file()
h=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert h==row["checkpoint_sha256"]
record=Path(row["run_root"])/"best_new_short_source.json"
r=json.loads(record.read_text())
assert Path(r["checkpoint"])==checkpoint and r["checkpoint_sha256"]==h
assert int(r["effective_examples"])==int(row["effective_ttt_examples"])
payload={"status":"pass","selection_uses_query_labels":True,
         "evaluation_scope":summary["evaluation_scope"],
         "source_record":str(record),"source_checkpoint":str(checkpoint),
         "source_checkpoint_sha256":h,
         "effective_examples":int(r["effective_examples"]),
         "learning_rate":float(r["learning_rate"]),
         "optimizer_steps":int(r["optimizer_steps"])}
output.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print("SOURCE_RECORD="+shlex.quote(str(record)))
print("MINIMUM_EXAMPLES="+shlex.quote(str(int(r["effective_examples"]))))
PY_SELECT
)"

"$PY" "$ROOT/scripts/validate_online_ttt_source.py" "$SOURCE_RECORD" \
  --minimum-examples "$MINIMUM_EXAMPLES"

exec env DRM_ROOT="$ROOT" DRM_RUN_ROOT="$RUN" \
  DRM_ONLINE_TTT_RECORD="$SOURCE_RECORD" \
  DRM_MINIMUM_TTT_EXAMPLES="$MINIMUM_EXAMPLES" DRM_MAX_AIRV=8 \
  DRM_WAIT_MARKER="$WAIT_MARKER" DRM_SOURCE_LINEAGE_ROOT="$SOURCE_LINEAGE_ROOT" \
  bash "$ROOT/scripts/run_gh200_w2048_exact_augmented_action_rl.sh"
