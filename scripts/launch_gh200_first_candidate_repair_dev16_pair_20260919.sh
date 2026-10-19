#!/usr/bin/env bash
set -Eeuo pipefail

# Negative-gate successor for the update-2 RLVR comparison. The immutable
# bundles must already be transferred and their manifests revalidated here.

SETUP=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
CURRENT="$SETUP/native_r9_update2_dev8_pair"
RUN_BASE=/lambda/nfs/east-3/arc2026-drm/runs
ON="$RUN_BASE/opencode_qwen38_nvfp4_first_candidate_repair_on_dev16_20260919_v1"
OFF="$RUN_BASE/opencode_qwen38_nvfp4_first_candidate_repair_off_dev16_20260919_v1"
PYTHON=/lambda/nfs/east-3/arc2026-drm/venv/bin/python

[[ -f "$CURRENT/RESULT.json" ]] || {
  echo "active RLVR comparison has no terminal RESULT.json" >&2
  exit 71
}
[[ ! -e "$ON/STARTED" && ! -e "$OFF/STARTED" ]] || {
  echo "repair pair already started; refusing an in-place restart" >&2
  exit 72
}

exec 9>"$SETUP/gpu.lock"
flock -n 9 || { echo "GH200 GPU lock is occupied" >&2; exit 73; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo "GH200 has an active compute process; refusing to interfere" >&2
  exit 74
fi

for root in "$ON" "$OFF"; do
  [[ -d "$root/bundle" ]] || { echo "missing bundle: $root/bundle" >&2; exit 75; }
  (cd "$root/bundle" && sha256sum -c --quiet SHA256SUMS)
done

started=$(date +%s)
"$PYTHON" -u "$ON/bundle/scripts/run_opencode_fixed_run_budget.py" --bundle "$ON/bundle" --run
"$PYTHON" -u "$OFF/bundle/scripts/run_opencode_fixed_run_budget.py" --bundle "$OFF/bundle" --run
finished=$(date +%s)

"$PYTHON" - "$RUN_BASE" "$started" "$finished" <<'PY'
import json, pathlib, sys
base = pathlib.Path(sys.argv[1])
started, finished = map(int, sys.argv[2:])
names = {
    'repair_on': 'opencode_qwen38_nvfp4_first_candidate_repair_on_dev16_20260919_v1',
    'repair_off': 'opencode_qwen38_nvfp4_first_candidate_repair_off_dev16_20260919_v1',
}
receipt = {
    'schema': 'opencode-first-candidate-repair-dev16-pair-terminal-v1',
    'status': 'generation_complete_pending_host_score',
    'started_unix': started,
    'finished_unix': finished,
    'elapsed_seconds': finished - started,
    'query_labels_visible_to_generation': False,
    'arms': {},
}
for arm, name in names.items():
    root = base / name
    receipt['arms'][arm] = {
        'root': str(root),
        'terminal': (root / 'TERMINAL').is_file(),
        'completed': (root / 'COMPLETED').is_file(),
        'external_budget_result': json.loads((root / 'EXTERNAL_BUDGET_RESULT.json').read_text())
        if (root / 'EXTERNAL_BUDGET_RESULT.json').is_file() else None,
    }
(base / 'opencode_qwen38_nvfp4_first_candidate_repair_dev16_pair_20260919_TERMINAL.json').write_text(
    json.dumps(receipt, indent=2) + '\n'
)
print(json.dumps(receipt, indent=2))
PY
