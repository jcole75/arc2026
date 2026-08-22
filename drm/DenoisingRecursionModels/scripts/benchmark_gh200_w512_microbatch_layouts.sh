#!/usr/bin/env bash
set -Eeuo pipefail

# Compare physical microbatch layouts at a fixed logical optimizer batch of 64.
# This is a throughput-only probe; its checkpoints are never evaluated as ARC
# results or substituted for the matched 12k experiment arms.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_20260815}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
DATA="${DRM_DATA_PATH:-$BASE/data/arc1_easy24_aug32_codet5_20260815}"
SOURCE_RUN="${DRM_SOURCE_RUN:-$BASE/runs/drm_w512_support_codet5_arc1easy24_12k_20260815}"
CODET5_MODEL="${DRM_CODET5_MODEL_PATH:-$BASE/models/codet5_small_nvarc_augmented_20260815}"
RUN="${DRM_PROBE_ROOT:-$BASE/runs/drm_w512_microbatch_probe_arc1easy24_20260815}"
STEPS="${DRM_PROBE_STEPS:-200}"
WARMUP="${DRM_PROBE_WARMUP_STEPS:-25}"

declare -A CONFIG=(
  [se128]=cfg_local_arc1_easy_support_eval_se128
  [codet5_frozen]=cfg_local_arc1_easy_support_eval_codet5
)
ARMS=(se128 codet5_frozen)
LAYOUTS=(16x4 32x2 64x1)

test -x "$PY"
test -s "$DATA/train/dataset.json"
test -s "$SOURCE_RUN/control64.COMPLETE"
test -s "$SOURCE_RUN/sources_seed42/initialization_manifest.json"
test -s "$CODET5_MODEL/model.safetensors"
findmnt -T "$BASE" >/dev/null

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export WANDB_MODE=disabled
export DRM_CODET5_MODEL_PATH="$CODET5_MODEL"
export HF_HOME="$BASE/cache/huggingface"
export HF_HUB_CACHE="$BASE/cache/huggingface/hub"
export HF_DATASETS_CACHE="$BASE/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BASE/cache/huggingface/transformers"
export TORCH_HOME="$BASE/cache/torch"

contract_files=(
  finetune_checkpoint.py pretrain.py puzzle_dataset.py drm_optimizers.py
  models/recursive_reasoning/rm.py models/codet5_support.py models/losses.py
  configs/arch/drm_support_w512_c4.yaml
  configs/arch/drm_support_w512_c4_se128.yaml
  configs/arch/drm_support_w512_c4_codet5.yaml
  configs/cfg_local_arc1_easy_support_eval.yaml
  configs/cfg_local_arc1_easy_support_eval_se128.yaml
  configs/cfg_local_arc1_easy_support_eval_codet5.yaml
  scripts/benchmark_gh200_w512_microbatch_layouts.sh
)
sha256sum "${contract_files[@]}" >"$RUN/source_contract.sha256"

"$PY" - "$RUN/program_manifest.json" "$SOURCE_RUN" "$DATA" "$STEPS" "$WARMUP" <<'PY'
import json
import os
from pathlib import Path
import sys

path, source_run, data, steps, warmup = sys.argv[1:]
payload = {
    "format_version": 1,
    "experiment": "w512_fixed_optimizer_batch64_microbatch_probe",
    "scope": "throughput only; no ARC quality claims",
    "source_run": str(Path(source_run).resolve()),
    "dataset": str(Path(data).resolve()),
    "arms": ["se128", "codet5_frozen"],
    "layouts": [
        {"microbatch": 16, "gradient_accumulation": 4},
        {"microbatch": 32, "gradient_accumulation": 2},
        {"microbatch": 64, "gradient_accumulation": 1},
    ],
    "optimizer_batch": 64,
    "steps_per_probe": int(steps),
    "warmup_steps_excluded": int(warmup),
}
target = Path(path)
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if target.exists() and target.read_text(encoding="utf-8") != text:
    raise SystemExit("immutable probe manifest changed")
if not target.exists():
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)
print(text, end="")
PY

for arm in "${ARMS[@]}"; do
  source="$SOURCE_RUN/sources_seed42/$arm/step_0"
  test -s "$source"
  for layout in "${LAYOUTS[@]}"; do
    microbatch="${layout%x*}"
    accumulation="${layout#*x}"
    output="$RUN/checkpoints/${arm}_${layout}"
    report="$output/finetune_report.json"
    if [[ -s "$report" ]]; then continue; fi
    mkdir -p "$output"
    echo "[w512-layout] arm=$arm layout=$layout optimizer_batch=$((microbatch * accumulation))"
    "$PY" -u finetune_checkpoint.py \
      --config-name "${CONFIG[$arm]}" \
      --checkpoint "$source" \
      --data-path "$DATA" \
      --output-dir "$output" \
      --adapt-epochs 13000 \
      --max-steps "$STEPS" \
      --gradient-accumulation-steps "$accumulation" \
      --timing-warmup-steps "$WARMUP" \
      --record-step-timings \
      --log-every 100 \
      --checkpoint-every "$STEPS" \
      --recovery-keep 1 \
      --wandb-mode disabled \
      "global_batch_size=$microbatch"
  done
done

"$PY" - "$RUN" "$STEPS" "$WARMUP" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps, warmup = map(int, sys.argv[2:])
rows = []
for arm in ("se128", "codet5_frozen"):
    for microbatch, accumulation in ((16, 4), (32, 2), (64, 1)):
        layout = f"{microbatch}x{accumulation}"
        report_path = root / "checkpoints" / f"{arm}_{layout}" / "finetune_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        timing = report["timing_window"]
        memory = report["memory"]
        adaptation = report["adaptation"]
        configured_batch = int(adaptation["config"]["global_batch_size"])
        recorded_accumulation = int(adaptation["gradient_accumulation_steps"])
        if configured_batch != microbatch or recorded_accumulation != accumulation:
            raise SystemExit(f"layout mismatch for {arm} {layout}")
        if configured_batch * recorded_accumulation != 64:
            raise SystemExit(f"optimizer batch mismatch for {arm} {layout}")
        rows.append({
            "arm": arm,
            "layout": layout,
            "microbatch": microbatch,
            "gradient_accumulation": accumulation,
            "optimizer_batch": 64,
            "steps_per_second": timing["steps_per_second"],
            "examples_per_second": timing["examples_per_second"],
            "cuda_step_median_ms": timing["cuda_step_median_ms"],
            "cuda_step_p90_ms": timing["cuda_step_p90_ms"],
            "peak_allocated_gib": memory["cuda_peak_allocated_gib"],
            "peak_reserved_gib": memory["cuda_peak_reserved_gib"],
            "report_path": str(report_path),
        })
selected = {}
for arm in ("se128", "codet5_frozen"):
    candidates = [row for row in rows if row["arm"] == arm]
    winner = max(candidates, key=lambda row: float(row["steps_per_second"]))
    selected[arm] = {
        "layout": winner["layout"],
        "microbatch": winner["microbatch"],
        "gradient_accumulation": winner["gradient_accumulation"],
        "steps_per_second": winner["steps_per_second"],
        "selection_rule": "maximum synchronized post-warmup optimizer steps per second",
    }
summary = {
    "format_version": 1,
    "status": "complete",
    "experiment": "w512_fixed_optimizer_batch64_microbatch_probe",
    "steps_per_probe": steps,
    "warmup_steps_excluded": warmup,
    "rows": rows,
    "selected": selected,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[w512-layout] complete summary=$RUN/summary.json"
