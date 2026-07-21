#!/usr/bin/env bash
set -euo pipefail

# Longer matched zero-pretraining control versus target-independent change-map
# experiment on the leakage-safe ARC-AGI-1 easy suite.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_changemap_ttt4k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-4000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-4200}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
BRANCHES_CSV="${DRM_BRANCHES:-control,control_changemap}"
IFS=',' read -r -a BRANCHES <<< "$BRANCHES_CSV"

if [[ "${#BRANCHES[@]}" -eq 0 ]]; then
  echo "[local-changemap-long] no branches selected" >&2
  exit 1
fi
for branch in "${BRANCHES[@]}"; do
  case "$branch" in
    control|control_changemap) ;;
    *)
      echo "[local-changemap-long] invalid branch: $branch" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

config_for() {
  case "$1" in
    control) echo cfg_local_arc1_easy_support_eval ;;
    control_changemap) echo cfg_local_arc1_easy_support_eval_changemap ;;
    *) echo "unknown branch: $1" >&2; return 1 ;;
  esac
}

validate_source() {
  local branch="$1" checkpoint="$2"
  "$PYTHON_BIN" - "$branch" "$checkpoint" <<'PY'
from pathlib import Path
import sys
import torch

branch, checkpoint = sys.argv[1:]
path = Path(checkpoint)
assert path.is_file(), path
payload = torch.load(path, map_location="cpu", weights_only=False)
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
assert int(payload["initialization"]["pretraining_examples"]) == 0
expected_architecture = "control" if branch == "control" else "control_changemap"
assert payload["initialization"]["architecture"] == expected_architecture
arch = payload["config"]["arch"]
assert int(arch["puzzle_emb_ndim"]) == 0
assert arch["support_diffmap"] is False
assert arch["support_pooling"] == "mean"
assert bool(arch.get("change_map_aux", False)) is (branch == "control_changemap")
PY
}

validate_adaptation() {
  local branch="$1" report="$2" source="$3"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$branch" "$report" "$source" "$TTT_STEPS" \
    "$TTT_BATCH_SIZE" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

branch, report_path, source, steps, batch = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 0
assert int(report["source"]["payload"]["total_steps"]) == 0
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["global_batch_size"]) == int(batch)
enabled = branch == "control_changemap"
assert bool(adaptation["config"]["arch"].get("change_map_aux", False)) is enabled
if enabled:
    assert float(adaptation["config"]["change_map_aux_weight"]) == 0.15
    assert int(adaptation["config"]["change_map_aux_warmup_steps"]) == 200
assert Path(adaptation["checkpoint"]).is_file()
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
    assert math.isfinite(float(metrics[f"ARC/arc1_easy/pass@{k}"]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
diagnostics = (
    Path(sys.argv[1]).parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
)
assert diagnostics.is_file()
PY
}

run_branch() {
  local branch="$1"
  local config_name source adapt_dir report checkpoint eval_dir metrics
  config_name="$(config_for "$branch")"
  source="$SOURCE_ROOT/$branch/step_0"
  adapt_dir="$ADAPT_ROOT/$branch"
  report="$adapt_dir/finetune_report.json"
  checkpoint="$adapt_dir/step_${TTT_STEPS}"
  eval_dir="$GROUP_ROOT/$branch"
  metrics="$eval_dir/step_${TTT_STEPS}/metrics.json"

  validate_source "$branch" "$source"
  if validate_metrics "$metrics" "$checkpoint"; then
    echo "[local-changemap-long] branch=$branch already complete"
    return
  fi
  if validate_adaptation "$branch" "$report" "$source"; then
    echo "[local-changemap-long] branch=$branch reusing adaptation"
  else
    if [[ -e "$report" || -e "$checkpoint" ]]; then
      echo "[local-changemap-long] invalid adaptation: $adapt_dir" >&2
      exit 1
    fi
    mkdir -p "$adapt_dir"
    echo "[local-changemap-long] branch=$branch TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE"
    env -u DISABLE_COMPILE \
      PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt" \
      "$PYTHON_BIN" finetune_checkpoint.py \
        --config-name "$config_name" \
        --checkpoint "$source" \
        --data-path "$DATA_PATH" \
        --output-dir "$adapt_dir" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation "$branch" "$report" "$source"
  fi

  mkdir -p "$eval_dir"
  echo "[local-changemap-long] branch=$branch AIRV-32 batch=$EVAL_BATCH_SIZE"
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
}

for branch in "${BRANCHES[@]}"; do
  run_branch "$branch"
done

"$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$TTT_STEPS" \
  "$BRANCHES_CSV" <<'PY'
import json
import os
from pathlib import Path
import sys

group_root, adapt_root, steps, branches_csv = sys.argv[1:]
group_root = Path(group_root)
adapt_root = Path(adapt_root)
steps = int(steps)
branches = tuple(branch for branch in branches_csv.split(",") if branch)
rows = []
for branch in branches:
    report = json.loads(
        (adapt_root / branch / "finetune_report.json").read_text(encoding="utf-8")
    )
    evaluation = json.loads(
        (group_root / branch / f"step_{steps}" / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    metrics = evaluation["metrics"]
    diagnostic = json.loads(
        (
            group_root
            / branch
            / f"step_{steps}"
            / "evaluators"
            / "ARC"
            / "candidate_diagnostics.json"
        ).read_text(encoding="utf-8")
    )
    correct_ranks = [
        query["correct_rank"]
        for query in diagnostic["queries"]
        if query["correct_rank"] is not None
    ]
    rows.append(
        {
            "branch": branch,
            "ttt_steps": steps,
            "ttt_seconds": report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ],
            "ttt_peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
            "eval_seconds": evaluation["benchmark"]["evaluation_seconds"],
            **{
                f"pass_at_{k}": metrics[f"ARC/arc1_easy/pass@{k}"]
                for k in (1, 2, 5, 10, 32)
            },
            "cell_accuracy": metrics["all"]["accuracy"],
            "correct_candidate_ranks": correct_ranks,
        }
    )
summary = {"format_version": 1, "rows": rows}
if len(rows) == 1:
    summary["experiment"] = "matched_control_long_ttt"
else:
    control = next(row for row in rows if row["branch"] == "control")
    candidate = next(
        row for row in rows if row["branch"] == "control_changemap"
    )
    summary.update(
        {
            "experiment": "target_independent_changemap_matched_long_ttt",
            "delta": {
                **{
                    f"pass_at_{k}": (
                        candidate[f"pass_at_{k}"] - control[f"pass_at_{k}"]
                    )
                    for k in (1, 2, 5, 10, 32)
                },
                "cell_accuracy": (
                    candidate["cell_accuracy"] - control["cell_accuracy"]
                ),
            },
        }
    )
path = group_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[local-changemap-long] complete summary=$GROUP_ROOT/summary.json"
