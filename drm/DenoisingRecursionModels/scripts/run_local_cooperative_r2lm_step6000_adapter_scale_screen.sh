#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_capacity_tournament_only6k_20260721}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
STEP="${DRM_CHECKPOINT_STEP:-6000}"
CHECKPOINT="${DRM_CHECKPOINT:-$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_$STEP}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4/fold_1}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w256_cooperative_r2lm_capacity_tournament_only_eval}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-512}"
SCREEN_ROOT="$GROUP_ROOT/ema_step_$STEP/adapter_scale_screen_airv8"

mkdir -p "$SCREEN_ROOT/.locks"
exec 9>"$SCREEN_ROOT/.locks/worker.lock"
flock -n 9 || { echo "[adapter-scale] another worker owns $SCREEN_ROOT" >&2; exit 1; }
exec > >(tee -a "$SCREEN_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

validate_metrics() {
  local root="$1"
  [[ -s "$root/step_$STEP/metrics.json" ]] || return 1
  "$PYTHON_BIN" - "$root/step_$STEP/metrics.json" "$CHECKPOINT" <<'PY'
import json, math, sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(payload["metrics"][key]))
PY
}

run_eval() {
  local policy="$1" scale="$2" label="${1}_scale_${2//./p}"
  local output="$SCREEN_ROOT/$label"
  if validate_metrics "$output"; then
    echo "[adapter-scale] policy=$policy scale=$scale already complete"
    return
  fi
  echo "[adapter-scale] $(date -Is) policy=$policy scale=$scale"
  mkdir -p "$output"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$CHECKPOINT" \
      --output-dir "$output" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]" \
      "arch.routed_inference_strategy=$policy" \
      "arch.routed_adapter_eval_scale=$scale"
  validate_metrics "$output"
}

[[ -s "$CHECKPOINT" ]] || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
for policy in centered_learned standardized_learned capacity_learned balanced_fixed; do
  for scale in 1.0 2.0 4.0; do
    run_eval "$policy" "$scale"
  done
done

"$PYTHON_BIN" - "$SCREEN_ROOT" "$STEP" <<'PY'
import json, os, sys
from pathlib import Path

root, step = Path(sys.argv[1]), int(sys.argv[2])
rows = []
for metrics_path in sorted(root.glob(f"*/step_{step}/metrics.json")):
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    rows.append({
        "policy": metrics_path.parents[1].name,
        "pass@1": float(metrics["ARC/pass@1"]),
        "pass@2": float(metrics["ARC/pass@2"]),
        "pass@5": float(metrics["ARC/pass@5"]),
        "pass@10": float(metrics["ARC/pass@10"]),
        "pass@32": float(metrics["ARC/pass@32"]),
        "accuracy": float(metrics["all"]["accuracy"]),
        "lm_loss": float(metrics["all"]["lm_loss"]),
        "seconds": float(payload["benchmark"]["evaluation_seconds"]),
    })
rows.sort(
    key=lambda row: (
        row["pass@32"], row["pass@10"], row["pass@5"],
        row["pass@2"], row["pass@1"], row["accuracy"], -row["seconds"],
    ),
    reverse=True,
)
summary = {"step": step, "selection_protocol": "AIRV-8", "rows": rows, "selected": rows[0]}
temporary = root / f".summary.json.tmp-{os.getpid()}"
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, root / "summary.json")
lines = [
    "# Cooperative R²LM adapter-scale screen",
    "",
    "| Policy | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | LM loss | Seconds |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    cells = [f'{int(round(row[f"pass@{k}"] * 24))}/24' for k in (1, 2, 5, 10, 32)]
    lines.append(
        f'| {row["policy"]} | ' + " | ".join(cells) +
        f' | {row["accuracy"]:.4f} | {row["lm_loss"]:.4f} | {row["seconds"]:.1f} |'
    )
lines.extend(("", f'Winner: **{rows[0]["policy"]}**.', ""))
temporary = root / f".summary.md.tmp-{os.getpid()}"
temporary.write_text("\n".join(lines), encoding="utf-8")
os.replace(temporary, root / "summary.md")
PY

touch "$SCREEN_ROOT/done"
echo "[adapter-scale] $(date -Is) complete summary=$SCREEN_ROOT/summary.json"
