#!/usr/bin/env bash
set -euo pipefail

# Compare the learned-ID and ID-free support architectures with no pretraining:
# matched random shared weights -> 20k full-weight TTT -> complete AIRV-1000.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-arc_drm_idembed50k_control20k_long_ttt}"

GROUP_ID="${DRM_GROUP_ID:-untrained_arch_ttt20k_airv1000_20260718}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$REMOTE_BASE/runs/$GROUP_ID}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$REMOTE_BASE/checkpoints/$GROUP_ID/sources}"
ID_SOURCE="$SOURCE_ROOT/id_embed/step_0"
SUPPORT_SOURCE="$SOURCE_ROOT/support_idfree/step_0"
SOURCE_DATA_PATH="${DRM_SOURCE_DATA_PATH:-$REMOTE_BASE/data/drm_hf_80_15_5_50k}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"

TTT_STEPS="${DRM_TTT_MAX_STEPS:-20000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-20000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"

mkdir -p "$GROUP_ROOT" "$SOURCE_ROOT"

validate_sources() {
  [[ -s "$ID_SOURCE" && -s "$SUPPORT_SOURCE" ]] || return 1
  "$PYTHON_BIN" - "$ID_SOURCE" "$SUPPORT_SOURCE" 2>/dev/null <<'PY'
from pathlib import Path
import sys
import torch

id_path, support_path = sys.argv[1:]
id_payload = torch.load(id_path, map_location="cpu", weights_only=False)
support_payload = torch.load(support_path, map_location="cpu", weights_only=False)
for payload, architecture in (
    (id_payload, "learned_id_embedding"),
    (support_payload, "support_encoder_idfree"),
):
    assert payload["stage"] == "untrained_initialization"
    assert int(payload["step"]) == 0
    assert int(payload["total_steps"]) == 0
    assert payload["optimizer_state_dicts"] == []
    init = payload["initialization"]
    assert init["architecture"] == architecture
    assert int(init["optimizer_steps"]) == 0
    assert int(init["pretraining_examples"]) == 0
    assert init["shared_initialization"] is True

id_state = id_payload["model_state_dict"]
support_state = support_payload["model_state_dict"]
id_config = id_payload["config"]
support_config = support_payload["config"]
assert int(id_config["arch"]["puzzle_emb_ndim"]) == 1024
assert id_config["support_context"] is False
assert int(support_config["arch"]["puzzle_emb_ndim"]) == 0
assert support_config["support_context"] is True
puzzle_keys = [key for key in id_state if key.endswith(".puzzle_emb.weights")]
assert len(puzzle_keys) == 1
assert torch.count_nonzero(id_state[puzzle_keys[0]]).item() == 0
assert not any(".puzzle_emb." in key for key in support_state)
assert any(".support_encoder." in key for key in support_state)
shared = [
    key for key, value in id_state.items()
    if key in support_state
    and value.shape == support_state[key].shape
    and ".puzzle_emb." not in key
    and ".support_encoder." not in key
]
assert len(shared) == int(id_payload["initialization"]["shared_state_key_count"])
assert len(shared) == int(support_payload["initialization"]["shared_state_key_count"])
assert all(torch.equal(id_state[key], support_state[key]) for key in shared)
assert Path(id_path).is_file() and Path(support_path).is_file()
PY
}

branch_paths() {
  local branch="$1"
  ADAPT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/adapted/$branch"
  ADAPTED_CHECKPOINT="$ADAPT_DIR/step_${TTT_STEPS}"
  EVAL_DIR="$GROUP_ROOT/$branch"
  METRICS="$EVAL_DIR/step_${TTT_STEPS}/metrics.json"
}

validate_adaptation() {
  local source_checkpoint="$1" expected_support="$2"
  local report="$ADAPT_DIR/finetune_report.json"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$source_checkpoint" "$TTT_STEPS" "$expected_support" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source_checkpoint, expected_steps, expected_support = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source_checkpoint
assert int(report["source"]["step"]) == 0
assert int(report["source"]["payload"]["total_steps"]) == 0
assert int(adaptation["optimizer_steps"]) == int(expected_steps)
assert int(adaptation["global_batch_size"]) == 160
assert config["support_aux_loss"] == "none"
assert float(config["support_aux_weight"]) == 0.0
assert bool(config["support_context"]) is (expected_support == "true")
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  [[ -s "$METRICS" ]] || return 1
  "$PYTHON_BIN" - "$METRICS" "$ADAPTED_CHECKPOINT" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

metrics_path, adapted_checkpoint = sys.argv[1:]
payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == adapted_checkpoint
metrics = payload["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@5",
    "ARC/pass@10",
    "ARC/pass@100",
    "ARC/pass@1000",
    "ARC/arc2_holdout30/pass@1",
    "ARC/arc15_hard100/pass@1",
):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

run_branch() {
  local branch="$1" source_checkpoint="$2" config_name="$3" expected_support="$4"
  branch_paths "$branch"

  if validate_metrics; then
    echo "[untrained-arch] branch=$branch already complete metrics=$METRICS"
    printf '%s\n' "$METRICS" > "$GROUP_ROOT/${branch}_metrics_path.txt"
    return
  fi

  if validate_adaptation "$source_checkpoint" "$expected_support"; then
    echo "[untrained-arch] branch=$branch reusing adaptation=$ADAPTED_CHECKPOINT"
  else
    if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED_CHECKPOINT" ]]; then
      echo "[untrained-arch] invalid existing adaptation in $ADAPT_DIR" >&2
      exit 1
    fi
    mkdir -p "$ADAPT_DIR"
    echo "[untrained-arch] branch=$branch starting TTT steps=$TTT_STEPS batch=$TTT_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$source_checkpoint" \
        --data-path "$EVAL_DATA_PATH" \
        --output-dir "$ADAPT_DIR" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every 100 \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation "$source_checkpoint" "$expected_support"
  fi

  echo "[untrained-arch] branch=$branch starting AIRV-1000 batch=$EVAL_BATCH_SIZE"
  mkdir -p "$EVAL_DIR"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_eval}" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$config_name" \
      --checkpoint "$ADAPTED_CHECKPOINT" \
      --output-dir "$EVAL_DIR" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$EVAL_DATA_PATH]" \
      "data_paths_test=[$EVAL_DATA_PATH]"
  validate_metrics
  printf '%s\n' "$METRICS" > "$GROUP_ROOT/${branch}_metrics_path.txt"
}

echo "[untrained-arch] waiting for prior session=$PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do
  sleep 60
done

for required in "$SOURCE_DATA_PATH" "$EVAL_DATA_PATH"; do
  if [[ ! -d "$required" ]]; then
    echo "[untrained-arch] required dataset is missing: $required" >&2
    exit 1
  fi
done

if validate_sources; then
  echo "[untrained-arch] reusing validated zero-pretraining sources"
else
  if [[ -e "$ID_SOURCE" || -e "$SUPPORT_SOURCE" ]]; then
    echo "[untrained-arch] invalid existing source checkpoint in $SOURCE_ROOT" >&2
    exit 1
  fi
  echo "[untrained-arch] creating matched random zero-pretraining sources"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" "$ROOT_DIR/initialize_untrained_ablation.py" \
      --data-path "$SOURCE_DATA_PATH" \
      --output-root "$SOURCE_ROOT" \
      --seed 42 \
      --global-batch-size 128
  validate_sources
fi

run_branch id_embed "$ID_SOURCE" cfg_full_ttt_airv_eval false
run_branch support_idfree "$SUPPORT_SOURCE" cfg_full_ttt_airv_support_eval true

ID_METRICS="$(<"$GROUP_ROOT/id_embed_metrics_path.txt")"
SUPPORT_METRICS="$(<"$GROUP_ROOT/support_idfree_metrics_path.txt")"
"$PYTHON_BIN" "$ROOT_DIR/scripts/summarize_support_aux_ablation.py" \
  --metrics "id_embed=$ID_METRICS" \
  --metrics "support_idfree=$SUPPORT_METRICS" \
  --output "$GROUP_ROOT/summary.json"

echo "[untrained-arch] complete summary=$GROUP_ROOT/summary.json"
