#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
TOOL_DIR="${DRM_ADAPTIVE_TOOL_DIR:-$BASE/analysis_tools/adaptive_compute_20260810}"
RUN_ROOT="${DRM_ADAPTIVE_DATA_RUN_ROOT:-$BASE/runs/drm_w2048_adaptive_compute_data_20260810}"
QUERY_ROOT="${DRM_ADAPTIVE_QUERY_ROOT:-$BASE/data/adaptive_depth_breadth_query_full220_seed20260810}"
SUPPORT_ROOT="${DRM_ADAPTIVE_SUPPORT_ROOT:-$BASE/data/adaptive_depth_breadth_support_full220_seed20260810}"
SEED="${DRM_ADAPTIVE_DATA_SEED:-20260810}"

ARC15_CHALLENGES="$BASE/data/eval_sources/arc-agi-1-5_eval_set_100_hard_challenges.json"
ARC15_SOLUTIONS="$BASE/data/eval_sources/arc-agi-1-5_eval_set_100_hard_solutions.json"
ARC2_CHALLENGES="$BASE/data/eval_sources/arc-agi-2_evaluation_challenges.json"
ARC2_SOLUTIONS="$BASE/data/eval_sources/arc-agi-2_evaluation_solutions.json"
COMBINED_CHALLENGES="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808/source/arc_eval_suite_evaluation_challenges.json"
SUPPORT_BUILDER="$TOOL_DIR/build_arc_support_probe_suite.py"

mkdir -p "$RUN_ROOT" "$QUERY_ROOT" "$SUPPORT_ROOT"
cd "$ROOT"
export PYTHONPATH="$ROOT"

for path in "$ARC15_CHALLENGES" "$ARC15_SOLUTIONS" \
  "$ARC2_CHALLENGES" "$ARC2_SOLUTIONS" "$COMBINED_CHALLENGES" \
  "$SUPPORT_BUILDER" dataset/build_arc_eval_suite.py; do
  test -s "$path" || { echo "missing adaptive-compute source: $path" >&2; exit 1; }
done

actions=("4:32:31" "8:16:15" "16:8:7" "32:4:3")
for spec in "${actions[@]}"; do
  IFS=: read -r steps views augmentations <<<"$spec"
  test "$((steps * views))" -eq 128
  test "$((augmentations + 1))" -eq "$views"
  query="$QUERY_ROOT/depth${steps}_views${views}_aug${augmentations}"
  support="$SUPPORT_ROOT/depth${steps}_views${views}_aug${augmentations}"

  if ! test -s "$query/eval_suite_manifest.json" \
    || ! test -s "$query/test/all__inputs.npy"; then
    "$PY" dataset/build_arc_eval_suite.py \
      --arc2-challenges "$ARC2_CHALLENGES" \
      --arc2-solutions "$ARC2_SOLUTIONS" \
      --arc2-group-name arc2_full120 \
      --arc15-challenges "$ARC15_CHALLENGES" \
      --arc15-solutions "$ARC15_SOLUTIONS" \
      --output-dir "$query" --seed "$SEED" --num-aug "$augmentations"
  fi
  if ! test -s "$support/support_probe_manifest.json" \
    || ! test -s "$support/test/all__inputs.npy"; then
    "$PY" "$SUPPORT_BUILDER" \
      --source-challenges "$COMBINED_CHALLENGES" \
      --output-dir "$support" --seed "$SEED" --num-aug "$augmentations"
  fi
done

"$PY" - "$QUERY_ROOT" "$SUPPORT_ROOT" "$RUN_ROOT/action_data_manifest.json" <<'PY_VALIDATE'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

query_root, support_root, output = map(Path, sys.argv[1:])
actions = ((4, 32, 31), (8, 16, 15), (16, 8, 7), (32, 4, 3))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


rows = []
for steps, views, augmentations in actions:
    suffix = f"depth{steps}_views{views}_aug{augmentations}"
    query = query_root / suffix
    support = support_root / suffix
    query_manifest_path = query / "eval_suite_manifest.json"
    support_manifest_path = support / "support_probe_manifest.json"
    query_manifest = json.loads(query_manifest_path.read_text())
    support_manifest = json.loads(support_manifest_path.read_text())
    assert query_manifest["num_aug"] == augmentations
    assert query_manifest["task_groups"] == {
        "arc15_hard100": {
            "tasks": 100,
            "support_pairs": 400,
            "query_outputs": 100,
        },
        "arc2_full120": {
            "tasks": 120,
            "support_pairs": 358,
            "query_outputs": 172,
        },
    }
    assert support_manifest["contains_query_labels"] is False
    assert support_manifest["contains_support_labels"] is True
    assert support_manifest["additional_ttt_permitted"] is False
    assert support_manifest["task_count"] == 220
    assert support_manifest["support_output_count"] == 758
    assert support_manifest["num_aug"] == augmentations
    query_inputs = np.load(query / "test/all__inputs.npy", mmap_mode="r")
    support_inputs = np.load(support / "test/all__inputs.npy", mmap_mode="r")
    assert query_inputs.shape == (272 * views, 900), query_inputs.shape
    assert support_inputs.shape == (758 * views, 900), support_inputs.shape
    rows.append(
        {
            "name": f"depth{steps}_views{views}",
            "denoising_steps": steps,
            "candidate_views": views,
            "offline_augmentations": augmentations,
            "model_calls_per_query": steps * views,
            "query_dataset": str(query),
            "query_rows": int(query_inputs.shape[0]),
            "query_manifest_sha256": sha(query_manifest_path),
            "support_dataset": str(support),
            "support_rows": int(support_inputs.shape[0]),
            "support_manifest_sha256": sha(support_manifest_path),
            "contains_query_labels_for_selection": False,
        }
    )

payload = {
    "format_version": 1,
    "status": "pass",
    "seed": 20260810,
    "task_count": 220,
    "query_output_count": 272,
    "support_output_count": 758,
    "actions": rows,
}
temporary = output.with_suffix(output.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY_VALIDATE

touch "$RUN_ROOT/ADAPTIVE_COMPUTE_DATA_COMPLETE"
echo "[$(date -Is)] adaptive depth/breadth datasets complete"
