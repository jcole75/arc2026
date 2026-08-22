#!/usr/bin/env bash
set -Eeuo pipefail

LOCAL_BASE="${DRM_LOCAL_BASE:-/media/jcole75/8T}"
ROOT="${DRM_LOCAL_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_LOCAL_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
SSH_KEY="${DRM_GH200_SSH_KEY:-/home/jcole75/.ssh/tpu_key}"
REMOTE="${DRM_GH200_REMOTE:-ubuntu@192.222.50.245}"
REMOTE_BASE="${DRM_GH200_BASE:-/lambda/nfs/east-3/arc2026-drm}"
FINALS="$REMOTE_BASE/runs/drm_w1280_codet5_compute_matched_finals_20260816"
REMOTE_POLICY_ROOT="$REMOTE_BASE/repo_codet5_policy_supplemental_20260817"
PILOTS="$REMOTE_BASE/runs/drm_w1280_codet5_layerdo_compute_match_pilots_20260816"
LR_SCREEN="$REMOTE_BASE/runs/drm_w1280_codet5_compute_match_lr_screen_20260816"
LOCAL_V2="$LOCAL_BASE/arc2026-runs/drm_w1280_codet5_nvarc_v2_trainseed1_20260817"
LOCAL_ORIGINAL="$LOCAL_BASE/arc2026-runs/drm_w1280_codet5_original_parent_clean_trainseed1_20260817"
REMOTE_V2="$REMOTE_BASE/runs/drm_w1280_codet5_nvarc_v2_trainseed2_gh200_20260817"
REMOTE_ORIGINAL="$REMOTE_BASE/runs/drm_w1280_codet5_original_parent_clean_trainseed2_gh200_20260817"
LOCAL_FULL="$LOCAL_BASE/arc2026-data/drm/nvarc_original_parent_clean_full_20260817"
REMOTE_FULL="$REMOTE_BASE/data/nvarc_original_parent_clean_full_20260817"
EVIDENCE="$LOCAL_BASE/arc2026-runs/drm_w1280_codet5_parent_clean_decision_20260817"
DECISION="$EVIDENCE/data_mix_decision.json"
DATA_REPORT="$LOCAL_BASE/arc2026-runs/drm_w1280_codet5_nvarc_comparison_20260817/experiment_report.md"
CONTROLLER_LOG="$EVIDENCE/controller.log"

mkdir -p "$EVIDENCE"
exec > >(tee -a "$CONTROLLER_LOG") 2>&1
printf '[pipeline] started %s\n' "$(date --iso-8601=seconds)"

wait_local() {
  local marker="$1" failed="$2"
  while [[ ! -s "$marker" ]]; do
    if [[ -n "$failed" && -s "$failed" ]]; then
      echo "dependency failed: $failed" >&2
      exit 1
    fi
    sleep 30
  done
}

wait_remote() {
  local marker="$1" failed="$2"
  while ! ssh -o BatchMode=yes -i "$SSH_KEY" "$REMOTE" "test -s '$marker'"; do
    if [[ -n "$failed" ]] && ssh -o BatchMode=yes -i "$SSH_KEY" "$REMOTE" "test -s '$failed'"; then
      echo "remote dependency failed: $failed" >&2
      exit 1
    fi
    sleep 30
  done
}

wait_local "$LOCAL_V2/parent_clean27_rescore.json" "$LOCAL_V2/FAILED"
wait_local "$LOCAL_ORIGINAL/COMPLETE" "$LOCAL_ORIGINAL/FAILED"
wait_remote "$FINALS/COMPLETE" "$FINALS/FAILED"
wait_remote "$REMOTE_V2/COMPLETE" "$REMOTE_V2/FAILED"
wait_remote "$REMOTE_ORIGINAL/COMPLETE" "$REMOTE_ORIGINAL/FAILED"

ssh -o BatchMode=yes -i "$SSH_KEY" "$REMOTE" \
  "cd '$REMOTE_POLICY_ROOT' && PYTHONPATH='$REMOTE_POLICY_ROOT' \
  '$REMOTE_BASE/venv/bin/python' scripts/render_codet5_compute_match_results.py \
  --pilots '$PILOTS' --lr-screen '$LR_SCREEN' --finals '$FINALS' \
  --output '$FINALS/experiment_report.md'"
rsync -a -e "ssh -o BatchMode=yes -i $SSH_KEY" \
  "$REMOTE:$FINALS/experiment_report.md" \
  "$ROOT/docs/codet5_compute_matched_results_20260817.md"

rsync -a -e "ssh -o BatchMode=yes -i $SSH_KEY" \
  "$REMOTE:$REMOTE_V2/summary.json" "$EVIDENCE/gh200_v2_summary.json"
rsync -a -e "ssh -o BatchMode=yes -i $SSH_KEY" \
  "$REMOTE:$REMOTE_ORIGINAL/summary.json" "$EVIDENCE/gh200_original_summary.json"

"$PY" "$ROOT/scripts/select_parent_clean_nvarc_mix.py" \
  --local-v2 "$LOCAL_V2/parent_clean27_rescore.json" \
  --local-original "$LOCAL_ORIGINAL/summary.json" \
  --gh200-v2 "$EVIDENCE/gh200_v2_summary.json" \
  --gh200-original "$EVIDENCE/gh200_original_summary.json" \
  --output "$DECISION"

PYTHONPATH="$ROOT" "$PY" "$ROOT/scripts/render_parent_clean_nvarc_results.py" \
  --base-report "$DATA_REPORT" \
  --local-v2 "$LOCAL_V2/parent_clean27_rescore.json" \
  --local-original "$LOCAL_ORIGINAL/summary.json" \
  --gh200-v2 "$EVIDENCE/gh200_v2_summary.json" \
  --gh200-original "$EVIDENCE/gh200_original_summary.json" \
  --decision "$DECISION" \
  --output "$DATA_REPORT"

promoted="$($PY - "$DECISION" <<'PY'
import json
import sys
print("1" if json.load(open(sys.argv[1]))["original_nvarc_promoted"] else "0")
PY
)"
if [[ "$promoted" == "1" ]]; then
  wait_local "$LOCAL_FULL/experiment_dataset_manifest.json" ""
  "$PY" - "$LOCAL_FULL/experiment_dataset_manifest.json" <<'PY'
import json
import sys
d = json.load(open(sys.argv[1]))
assert d["status"] == "complete"
assert d["lineage_filter"]["enabled"] is True
assert d["lineage_filter"]["excluded_rows"] > 0
assert d["arms"]["nvarc_original"]["tasks"] == 9589
assert d["arms"]["nvarc_original"]["support_pairs"] == 43150
PY
  rsync -a -e "ssh -o BatchMode=yes -i $SSH_KEY" \
    "$LOCAL_FULL/" "$REMOTE:$REMOTE_FULL/"
fi

rsync -a -e "ssh -o BatchMode=yes -i $SSH_KEY" \
  "$DECISION" "$REMOTE:$FINALS/data_mix_decision.json"

ssh -o BatchMode=yes -i "$SSH_KEY" "$REMOTE" "FINALS='$FINALS' python3 -" <<'PY'
import json
import os
from pathlib import Path

finals = Path(os.environ["FINALS"])
winner = json.loads((finals / "winner.json").read_text())
candidate = winner["winner"]["candidate"]
approval = {
    "policy_version": "architecture-frontier-v1",
    "track": "B",
    "decision": "explicit_single_scale_risk_exception",
    "pretraining_authorized": True,
    "architecture_scaling_claim": False,
    "inherited_weights_reinitialized": False,
    "candidate": candidate,
    "winner_manifest": str(finals / "winner.json"),
}
path = finals / "pretraining_approval.json"
temporary = path.with_name(path.name + ".tmp")
temporary.write_text(json.dumps(approval, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY

ssh -o BatchMode=yes -i "$SSH_KEY" "$REMOTE" "
set -e
session=codet5_compute_winner_pretraining_20260817
if ! tmux has-session -t \"\$session\" 2>/dev/null; then
  tmux new-session -d -s \"\$session\" \"env \\
    DRM_ROOT='$REMOTE_POLICY_ROOT' \\
    PYTHONPATH='$REMOTE_POLICY_ROOT' \\
    DRM_FINALS_RUN='$FINALS' \\
    DRM_POLICY_PRETRAIN_APPROVAL='$FINALS/pretraining_approval.json' \\
    DRM_DATA_MIX_DECISION='$FINALS/data_mix_decision.json' \\
    '$REMOTE_BASE/venv/bin/python' -u \\
    '$REMOTE_POLICY_ROOT/scripts/run_codet5_compute_winner_pretraining.py' \\
    > '$FINALS/pretraining_controller.log' 2>&1\"
fi
tmux list-sessions | grep \"\$session\"
"

printf '%s\n' "$(date --iso-8601=seconds) decision=$DECISION" >"$EVIDENCE/PIPELINE_LAUNCHED"
printf '[pipeline] pretraining handoff launched %s\n' "$(date --iso-8601=seconds)"
