#!/usr/bin/env bash
set -euo pipefail

# Confirm the first-screen winner against the matched control on a disjoint
# query-blind ARC-AGI-1 slice.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42}"
FIRST_GROUP_ROOT="${DRM_FIRST_GROUP_ROOT:-$ROOT_DIR/results/local_arc1_easy_support_ttt2k_airv32_seed42}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_next_support_confirm_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2100}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

FIRST_SUMMARY="$FIRST_GROUP_ROOT/summary.json"
if [[ ! -s "$FIRST_SUMMARY" ]]; then
  echo "[local-confirm] first-screen summary is missing: $FIRST_SUMMARY" >&2
  exit 1
fi

mapfile -t BRANCHES < <(
  "$PYTHON_BIN" - "$FIRST_SUMMARY" <<'PY'
import json
from pathlib import Path
import sys

ranking = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["ranking"]
winner = ranking[0]
print(winner)
print(ranking[1] if winner == "control" else "control")
PY
)
if [[ "${#BRANCHES[@]}" -ne 2 || "${BRANCHES[0]}" == "${BRANCHES[1]}" ]]; then
  echo "[local-confirm] could not resolve winner-plus-control branches" >&2
  exit 1
fi

config_for() {
  case "$1" in
    control) echo cfg_local_arc1_easy_next_support_eval ;;
    diffmap) echo cfg_local_arc1_easy_next_support_eval_diffmap ;;
    meanmax) echo cfg_local_arc1_easy_next_support_eval_meanmax ;;
    queryattn) echo cfg_local_arc1_easy_next_support_eval_queryattn ;;
    diffmap_queryattn) echo cfg_local_arc1_easy_next_support_eval_diffmap_queryattn ;;
    *) echo "[local-confirm] unknown branch: $1" >&2; return 1 ;;
  esac
}

validate_adaptation() {
  local report="$1" source_checkpoint="$2" branch="$3"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$source_checkpoint" "$branch" "$TTT_STEPS" \
    "$TTT_BATCH_SIZE" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source, branch, steps, batch = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 0
assert int(report["adaptation"]["optimizer_steps"]) == int(steps)
assert int(report["adaptation"]["global_batch_size"]) == int(batch)
assert report["source"]["payload"]["total_steps"] == 0
assert Path(report["adaptation"]["checkpoint"]).is_file()
source_payload = __import__("torch").load(source, map_location="cpu", weights_only=False)
assert source_payload["initialization"]["architecture"] == branch
PY
}

validate_metrics() {
  local metrics="$1" checkpoint="$2"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$checkpoint" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
metrics = payload["metrics"]
for k in (1, 2, 5, 10, 32):
    assert math.isfinite(float(metrics[f"ARC/arc1_easy_next/pass@{k}"]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

for branch in "${BRANCHES[@]}"; do
  config_name="$(config_for "$branch")"
  source_checkpoint="$SOURCE_ROOT/$branch/step_0"
  adapt_dir="$ADAPT_ROOT/$branch"
  checkpoint="$adapt_dir/step_${TTT_STEPS}"
  report="$adapt_dir/finetune_report.json"
  eval_dir="$GROUP_ROOT/$branch"
  metrics="$eval_dir/step_${TTT_STEPS}/metrics.json"
  if [[ ! -s "$source_checkpoint" ]]; then
    echo "[local-confirm] source is missing: $source_checkpoint" >&2
    exit 1
  fi

  if validate_metrics "$metrics" "$checkpoint"; then
    echo "[local-confirm] branch=$branch already complete"
  else
    if validate_adaptation "$report" "$source_checkpoint" "$branch"; then
      echo "[local-confirm] branch=$branch reusing adaptation"
    else
      if [[ -e "$report" || -e "$checkpoint" ]]; then
        echo "[local-confirm] invalid existing adaptation: $adapt_dir" >&2
        exit 1
      fi
      mkdir -p "$adapt_dir"
      echo "[local-confirm] branch=$branch TTT steps=$TTT_STEPS batch=$TTT_BATCH_SIZE"
      env -u DISABLE_COMPILE \
        PYTHONPATH="$ROOT_DIR" \
        TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt" \
        "$PYTHON_BIN" finetune_checkpoint.py \
          --config-name "$config_name" \
          --checkpoint "$source_checkpoint" \
          --data-path "$DATA_PATH" \
          --output-dir "$adapt_dir" \
          --adapt-epochs "$TTT_EPOCHS" \
          --max-steps "$TTT_STEPS" \
          --log-every 100 \
          "global_batch_size=$TTT_BATCH_SIZE"
      validate_adaptation "$report" "$source_checkpoint" "$branch"
    fi

    mkdir -p "$eval_dir"
    echo "[local-confirm] branch=$branch AIRV-32 batch=$EVAL_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/eval" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$checkpoint" \
        --output-dir "$eval_dir" \
        "global_batch_size=$EVAL_BATCH_SIZE" \
        "data_paths=[$DATA_PATH]" \
        "data_paths_test=[$DATA_PATH]"
    validate_metrics "$metrics" "$checkpoint"
  fi
  printf '%s\n' "$metrics" > "$GROUP_ROOT/${branch}_metrics_path.txt"
done

"$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$TTT_STEPS" "${BRANCHES[@]}" <<'PY'
import json
import os
from pathlib import Path
import sys

root, adapt_root, steps, *branches = sys.argv[1:]
root = Path(root)
adapt_root = Path(adapt_root)
steps = int(steps)
rows = []
for branch in branches:
    metrics_path = Path(
        (root / f"{branch}_metrics_path.txt").read_text(encoding="utf-8").strip()
    )
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = json.loads(
        (adapt_root / branch / "finetune_report.json").read_text(encoding="utf-8")
    )
    metrics = evaluation["metrics"]
    rows.append(
        {
            "branch": branch,
            "ttt_steps": steps,
            "ttt_seconds": report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ],
            **{
                f"pass_at_{k}": metrics[f"ARC/arc1_easy_next/pass@{k}"]
                for k in (1, 2, 5, 10, 32)
            },
            "cell_accuracy": metrics["all"]["accuracy"],
            "metrics_path": str(metrics_path),
        }
    )
summary = {
    "format_version": 1,
    "experiment": "winner_vs_control_disjoint_easy_arc1_confirmation",
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[local-confirm] complete summary=$GROUP_ROOT/summary.json"
