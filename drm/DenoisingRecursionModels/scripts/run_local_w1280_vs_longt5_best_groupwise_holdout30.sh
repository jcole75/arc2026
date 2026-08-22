#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
LAUNCHER="$ROOT/scripts/run_local_w1280_holdout30_group_size_pad_screen.sh"
PLAIN="${DRM_W1280_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
LONG="${DRM_LONGT5_DRM_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_longt5_step1650000_20260820/step_1650000}"
LONGT5="${DRM_LONGT5_MODEL_PATH:-$EXT/arc2026-models/longt5_large_layerdo_gcs_20260816}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_vs_longt5_step1650k_group15x3500_holdout30_20260820}"
PLAIN_SHA256=d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00
LONG_SHA256=defbf77c136e25d28f24f2e4691618a6bd0526e73d4c96144de349b0fe9e1a0b
LONGT5_SHA256=75e4848a4882d4770524e58f6bb6d58fbd6dae422212d9b877359bab3d35a474
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
SCORER="$ROOT/scripts/score_holdout30_official.py"

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$LAUNCHER"
test -x "$PY" && test -s "$SCORER"
test -s "$PLAIN" && test -s "$LONG" && test -s "$LONGT5/model.safetensors"
printf '%s  %s\n' "$PLAIN_SHA256" "$PLAIN" | sha256sum --check --status
printf '%s  %s\n' "$LONG_SHA256" "$LONG" | sha256sum --check --status
printf '%s  %s\n' "$LONGT5_SHA256" "$LONGT5/model.safetensors" | sha256sum --check --status

mkdir -p "$RUN"
exec 9>"$RUN/queue.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date --iso-8601=seconds)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

common=(
  DRM_GROUP_ARMS=g15_3500:15:0
  DRM_TTT_TOTAL_STEPS=7000
  DRM_TTT_BATCH_SIZE_OVERRIDE=12
  DRM_EVAL_BATCH_SIZE_OVERRIDE=32
  DRM_LR_WARMUP_FRACTION_OVERRIDE=0.14285714285714285
  DRM_TTT_DETERMINISTIC=true
  DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
)

echo "[$(date --iso-8601=seconds)] plain W1280 group15 x 3500"
env "${common[@]}" \
  DRM_SOURCE_CHECKPOINT="$PLAIN" \
  DRM_RUN_ROOT="$RUN/plain" \
  DRM_CONFIG_NAME_OVERRIDE=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval \
  DRM_HYDRA_OVERRIDES_OVERRIDE='augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2' \
  bash "$LAUNCHER"
"$PY" "$SCORER" \
  --submission "$RUN/plain/g15_3500/submission.json" \
  --output "$RUN/plain/g15_3500/official_score.json"

echo "[$(date --iso-8601=seconds)] LongT5+W1280 group15 x 3500"
env "${common[@]}" \
  DRM_SOURCE_CHECKPOINT="$LONG" \
  DRM_RUN_ROOT="$RUN/longt5" \
  DRM_CONFIG_NAME_OVERRIDE=cfg_eval_support_w1280_edit_longt5_large_arc2_holdout30 \
  DRM_HYDRA_OVERRIDES_OVERRIDE="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 arch.support_codet5_model_path=$LONGT5 arch.support_codet5_encoder_microbatch_size=16" \
  bash "$LAUNCHER"
"$PY" "$SCORER" \
  --submission "$RUN/longt5/g15_3500/submission.json" \
  --output "$RUN/longt5/g15_3500/official_score.json"

"$PY" - "$RUN" <<'PY'
import json
import os
from pathlib import Path
import sys

run = Path(sys.argv[1])
rows = []
for arm in ("plain", "longt5"):
    report_path = run / arm / "g15_3500" / "holdout_score_report.json"
    official_path = run / arm / "g15_3500" / "official_score.json"
    run_report_path = run / arm / "g15_3500" / "output" / "run_report.json"
    report = json.loads(report_path.read_text())
    official = json.loads(official_path.read_text())
    run_report = json.loads(run_report_path.read_text())
    rows.append({
        "arm": arm,
        "official_points": float(official["points"]),
        "attempt_1_query_hits": report["attempt_1_query_hits"],
        "top_2_query_hits": report["top_2_query_hits"],
        "query_count": report["query_count"],
        "attempt_1_task_hits": report["attempt_1_task_hits"],
        "top_2_task_hits": report["top_2_task_hits"],
        "task_count": report["task_count"],
        "runtime_seconds": run_report["runtime_seconds"],
        "score_report": str(report_path),
        "run_report": str(run_report_path),
    })
summary = {
    "format_version": 1,
    "status": "complete",
    "protocol": {
        "dataset_role": "ARC2 holdout30 evaluation-only",
        "task_group_size": 15,
        "cohort_count": 2,
        "ttt_steps_per_cohort": 3500,
        "ttt_total_steps": 7000,
        "ttt_batch_size": 12,
        "airv_augmentations_per_test_item": 8,
        "ema_rate": 0.999,
        "optimizer": "adam_atan2",
        "deterministic_ttt": true,
        "deterministic_sdpa_backend": "flash",
        "seed": 20260817,
        "augmentation": ["dihedral", "color", "translation"],
    },
    "rows": rows,
}
temporary = run / f"summary.json.tmp-{os.getpid()}"
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, run / "summary.json")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

touch "$RUN/COMPLETE"
rm -f "$RUN/FAILED"
trap - ERR
echo "[$(date --iso-8601=seconds)] complete summary=$RUN/summary.json"
