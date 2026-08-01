#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
RUN="/media/jcole75/8T/arc2026-runs/drm_w2048_step575k_muon5k_airv300_20260729"
CHECKPOINTS="$RUN/checkpoints/muon"
EVALS="$RUN/evals/muon"
DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr1e4_flat_eval"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"

cd "$ROOT"
mkdir -p "$EVALS"
exec > >(tee -a "$RUN/horizon_eval.log") 2>&1

printf 'steps=1000,2000,3000,4000,5000\neval_batch=%s\neval_seed=4242\n' \
  "$EVAL_BATCH"
printf 'data=%s\nstarted_at=%s\n' "$DATA" "$(date -Is)"

for step in 1000 2000 3000 4000; do
  checkpoint="$CHECKPOINTS/step_$step"
  metrics="$EVALS/step_$step/metrics.json"
  [[ -s "$checkpoint" ]]
  if [[ ! -s "$metrics" ]]; then
    env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
      TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_muon5k_eval \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$EVALS" --step "$step" \
        "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" \
        "data_paths_test=[$DATA]" eval_seed=4242
  fi
  [[ -s "$metrics" ]]
done

"$PY" - "$RUN" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for step in (1000, 2000, 3000, 4000, 5000):
    payload = json.loads(
        (root / "evals" / "muon" / f"step_{step}" / "metrics.json").read_text()
    )
    metrics = payload["metrics"]
    row = {
        "ttt_steps": step,
        "ttt_batch": 20,
        "ttt_examples": step * 20,
        "dense_accuracy": metrics["all"]["accuracy"],
        "exact_accuracy": metrics["all"]["exact_accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "shape_accuracy": metrics["all"]["shape_accuracy"],
    }
    for k in (1, 2, 5, 10, 100, 300):
        row[f"pass@{k}"] = metrics.get(
            f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
        )
    rows.append(row)
(root / "horizon_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=2))
PY

touch "$RUN/HORIZON_EVAL_COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
