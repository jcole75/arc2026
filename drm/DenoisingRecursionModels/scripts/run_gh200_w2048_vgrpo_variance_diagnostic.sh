#!/usr/bin/env bash
set -Eeuo pipefail

# Zero-update, support-only variance gate for the discrete V-GRPO adaptation.
# It waits behind the active exact-action/DiSPO comparison and never loads
# query labels or creates a model checkpoint.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_short_ttt_exact_action_rl_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_short_ttt_exact_action_rl_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$PREDECESSOR/EXACT_ACTION_RL_TERMINAL}"
SOURCE_SELECTION="${DRM_SOURCE_SELECTION:-$PREDECESSOR/source_selection.json}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dev50_vgrpo_variance_20260811}"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for exact-action terminal before V-GRPO diagnostic"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another V-GRPO diagnostic launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

eval "$("$PY" - "$SOURCE_SELECTION" <<'PY_SOURCE'
import hashlib, json, shlex, sys
from pathlib import Path
x=json.load(open(sys.argv[1])); assert x["status"]=="pass"
checkpoint=Path(x["source_checkpoint"]); assert checkpoint.is_file()
digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert digest==x["source_checkpoint_sha256"]
config=checkpoint.parent/"all_config.yaml"; assert config.is_file()
print("SOURCE="+shlex.quote(str(checkpoint)))
print("SOURCE_CONFIG="+shlex.quote(str(config)))
print("SOURCE_SHA="+shlex.quote(digest))
PY_SOURCE
)"

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_vgrpo_variance_diagnostic.sh
  "$PY" -m py_compile scripts/diagnose_vgrpo_variance.py train_drm_rl.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_diagnose_vgrpo_variance.py tests/test_train_drm_rl.py -k vgrpo
  "$PY" - "$DATA/eval_suite_manifest.json" <<'PY_DATA'
import json,sys
x=json.load(open(sys.argv[1]))
assert x["num_aug"]==0 and x["seed"]==20260810
assert x["task_groups"]=={
 "arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
 "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
PY_DATA
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

test ! -e "$RUN/summary.json" || {
  "$PY" - "$RUN/summary.json" <<'PY_EXISTING'
import json,sys
x=json.load(open(sys.argv[1])); assert x["status"]=="complete"
assert x["optimizer_updates"]==0 and x["query_labels_loaded"] is False
PY_EXISTING
  rm -f "$RUN/BLOCKED"
  touch "$RUN/VGRPO_VARIANCE_DIAGNOSTIC_TERMINAL"
  exit 0
}

env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u \
  scripts/diagnose_vgrpo_variance.py \
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
  --source-selection "$SOURCE_SELECTION" \
  --data-path "$DATA" --output-dir "$RUN" --max-prompts 8 \
  --prompt-batch-size 4 --group-size 4 --mc-samples 4 --repeats 6 \
  --token-temperature 0.9 --position-temperature 0.5 \
  --rollout-inference-steps 16 --seed 820260 --disable-compile

"$PY" - "$RUN/summary.json" "$SOURCE" "$SOURCE_SHA" <<'PY_AUDIT'
import json,sys
x=json.load(open(sys.argv[1]))
assert x["status"]=="complete" and x["optimizer_updates"]==0
assert x["query_labels_loaded"] is False and x["data_split"]=="train support only"
assert x["source_selection_uses_query_labels"] is True
assert x["prompt_count"]==8 and x["group_size"]==4
assert x["mc_samples"]==4 and x["repeats"]==6
assert x["paired_repeat_seeds_across_strategies"] is True
assert x["source_checkpoint"]==sys.argv[2]
for row in x["strategies"].values():
    assert row["behavior_current_replay_error_abs_max"] <= 1e-3
PY_AUDIT

rm -f "$RUN/BLOCKED"
touch "$RUN/VGRPO_VARIANCE_DIAGNOSTIC_COMPLETE"
touch "$RUN/VGRPO_VARIANCE_DIAGNOSTIC_TERMINAL"
echo "[$(date -Is)] V-GRPO zero-update variance diagnostic terminal"
