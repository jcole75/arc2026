#!/usr/bin/env bash
set -euo pipefail

# Diagnose the abrupt L8 optimization collapse before scheduling another full
# depth sweep. All variants are regenerated together from the original
# W512/L2/C4 seed-42 baseline so common tensors, including recurrent-state
# initializers, are identical. The short runs isolate:
#   L4/C2: known-good control, 12 gradient-path layer applications
#   L8/C1: questionable architecture, 16 gradient-path layer applications
#   L8/C0: same eight unique layers, 8 gradient-path layer applications

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_w2048_step175k_eval}"
GROUP_ID="${DRM_GROUP_ID:-drm_arc1_easy_l8_causal_probe_20260724}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
SOURCE_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/sources_seed42_matched"
ADAPT_ROOT="$REMOTE_BASE/checkpoints/$GROUP_ID/adapted"
GROUP_ROOT="$REMOTE_BASE/runs/$GROUP_ID"
PROBE_STEPS="${DRM_PROBE_STEPS:-250}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
exec > >(tee -a "$GROUP_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do
  echo "[$(date -Is)] waiting for priority session=$PRIOR_SESSION"
  sleep 30
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -q '[0-9]'; do
  echo "[$(date -Is)] waiting for the GH200 to become idle"
  sleep 15
done

if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "incomplete source root exists: $SOURCE_ROOT" >&2
    exit 1
  fi
  echo "[$(date -Is)] creating jointly matched L2/L4/L8 seed-42 sources"
  env DISABLE_COMPILE=1 "$PYTHON_BIN" initialize_untrained_support_variants.py \
    --data-path "$DATA_PATH" \
    --output-root "$SOURCE_ROOT" \
    --seed 42 \
    --global-batch-size "$TTT_BATCH_SIZE" \
    --variant w512_l2_c4=cfg_local_arc1_easy_support_eval \
    --variant w512_l4_c2=cfg_local_arc1_easy_support_w512_l4_c2_eval \
    --variant w512_l8_c1=cfg_local_arc1_easy_support_w512_l8_c1_eval
fi

"$PYTHON_BIN" - "$SOURCE_ROOT" <<'PY'
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
states = {
    name: torch.load(
        root / name / "step_0",
        map_location="cpu",
        weights_only=True,
    )["model_state_dict"]
    for name in ("w512_l4_c2", "w512_l8_c1")
}
common = sorted(set(states["w512_l4_c2"]) & set(states["w512_l8_c1"]))
different = [
    key
    for key in common
    if not torch.equal(states["w512_l4_c2"][key], states["w512_l8_c1"][key])
]
assert not different, different
assert "model.core.decode_init" in common
assert "model.core.scratchpad_init" in common
print(f"[probe] validated {len(common)} identical common L4/L8 tensors")
PY

run_arm() {
  local arm="$1" source_name="$2" config_name="$3" l_cycles="$4"
  local source="$SOURCE_ROOT/$source_name/step_0"
  local output_dir="$ADAPT_ROOT/$arm"
  local report="$output_dir/finetune_report.json"

  if [[ -s "$report" ]]; then
    echo "[$(date -Is)] arm=$arm already complete"
    return
  fi
  if [[ -e "$output_dir" ]]; then
    echo "incomplete output exists: $output_dir" >&2
    exit 1
  fi
  mkdir -p "$output_dir"
  echo "[$(date -Is)] arm=$arm steps=$PROBE_STEPS batch=$TTT_BATCH_SIZE L_cycles=$l_cycles"
  env -u DISABLE_COMPILE \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/$arm" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$config_name" \
      --checkpoint "$source" \
      --data-path "$DATA_PATH" \
      --output-dir "$output_dir" \
      --adapt-epochs 100000 \
      --max-steps "$PROBE_STEPS" \
      --log-every 25 \
      --wandb-mode disabled \
      "global_batch_size=$TTT_BATCH_SIZE" \
      "+arch.halt_loss_backprop_to_backbone=false" \
      "arch.L_cycles=$l_cycles" \
      "lr=1e-4" \
      "lr_min_ratio=1.0" \
      "lr_warmup_steps=2000"
}

run_arm matched_l4_c2 w512_l4_c2 \
  cfg_local_arc1_easy_support_w512_l4_c2_eval 2
run_arm matched_l8_c1 w512_l8_c1 \
  cfg_local_arc1_easy_support_w512_l8_c1_eval 1
run_arm matched_l8_c0 w512_l8_c1 \
  cfg_local_arc1_easy_support_w512_l8_c1_eval 0

"$PYTHON_BIN" - "$ADAPT_ROOT" "$GROUP_ROOT/summary.json" <<'PY'
from pathlib import Path
import json
import os
import sys

adapt_root, output = map(Path, sys.argv[1:])
rows = []
for arm in ("matched_l4_c2", "matched_l8_c1", "matched_l8_c0"):
    report = json.loads((adapt_root / arm / "finetune_report.json").read_text())
    cfg = report["adaptation"]["config"]
    rows.append(
        {
            "arm": arm,
            "layers": int(cfg["arch"]["L_layers"]),
            "cycles": int(cfg["arch"]["L_cycles"]),
            "gradient_path_layer_applications": (
                int(cfg["arch"]["L_layers"])
                * (int(cfg["arch"]["L_cycles"]) + 1)
            ),
            "last_train_metrics": report["adaptation"]["last_train_metrics"],
            "optimizer_steps": int(report["adaptation"]["optimizer_steps"]),
            "runtime_seconds": float(
                report["runtime_seconds"]["training_loop_including_interval_saves"]
            ),
        }
    )
payload = {
    "group_id": output.parent.name,
    "purpose": "isolate L8 initialization-lineage versus gradient-depth collapse",
    "rows": rows,
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

touch "$GROUP_ROOT/COMPLETE"
echo "[$(date -Is)] L8 causal probe complete"
