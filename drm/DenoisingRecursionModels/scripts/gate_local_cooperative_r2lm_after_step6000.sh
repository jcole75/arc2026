#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_capacity_tournament_only6k_20260721}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
SUMMARY="$GROUP_ROOT/ema_step_6000/policy_diagnostic/summary.json"
SELECTED="$GROUP_ROOT/ema_step_6000/selected_adapter_scale_airv32/selection.json"
DECISION="$GROUP_ROOT/ema_step_6000/promotion_decision.json"

[[ -s "$SUMMARY" && -s "$SELECTED" ]] || {
  echo "missing final policy summary or selected-scale result" >&2
  exit 1
}

choice="$($PYTHON_BIN - "$SUMMARY" "$SELECTED" "$DECISION" <<'PY'
import json, os, sys
from pathlib import Path

summary_path, selected_path, output = map(Path, sys.argv[1:4])
summary = json.loads(summary_path.read_text(encoding="utf-8"))
selected = json.loads(selected_path.read_text(encoding="utf-8"))
fixed_rows = summary["fixed_pair_routes"]
deployable_rows = [
    summary["learned_step_router"],
    summary.get("capacity_learned_step_router"),
    summary.get("centered_learned_step_router"),
    summary.get("standardized_learned_step_router"),
    summary.get("group_learned_step_router"),
    summary.get("group_capacity_step_router"),
    summary.get("group_centered_step_router"),
    summary.get("group_standardized_step_router"),
    summary.get("supervised_window_standardized_step_router"),
    summary.get("supervised_window_sticky_standardized_step_router"),
    summary.get("supervised_window_group_warmup_standardized_step_router"),
    summary.get("supervised_window_soft_standardized_step_router"),
    summary.get("coherent_fixed_route_ensemble"),
    summary["balanced_random_step_router"],
]
deployable_rows = [row for row in deployable_rows if row is not None]
best_fixed = max(row["pass@32"] for row in fixed_rows)
best_base_deployable = max(row["pass@32"] for row in deployable_rows)
oracle = summary["diagnostic_oracle_fixed_pair_per_task"]["pass@32"]
selected_pass32 = float(selected["airv32_metrics"]["ARC/pass@32"])
selected_seconds = float(selected["airv32_benchmark"]["evaluation_seconds"])
best_deployable = max(best_base_deployable, selected_pass32)

# Scaling is earned only when a one-pass deployable policy captures more task
# coverage than every single fixed pair and remains within the 75-second proxy
# budget.  An oracle-only gap is scientifically interesting but not deployable.
promote = best_deployable > best_fixed and selected_seconds <= 75.0
payload = {
    "format_version": 1,
    "best_fixed_pair_pass32": best_fixed,
    "fixed_pair_oracle_pass32": oracle,
    "best_base_deployable_pass32": best_base_deployable,
    "selected_scale_label": selected["label"],
    "selected_scale_pass32": selected_pass32,
    "selected_scale_seconds": selected_seconds,
    "promotion_rule": "deployable pass@32 > best fixed-pair pass@32 and selected runtime <= 75 seconds",
    "decision": "scale_pretrained_w512" if promote else "reject_cooperative_route_bank",
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
print("scale" if promote else "reject")
PY
)"

echo "[promotion-gate] $(date -Is) decision=$choice details=$DECISION"
if [[ "$choice" == "scale" ]]; then
  exec "$ROOT_DIR/scripts/run_local_pretrained_w512_c2_cooperative_r2lm_capacity_tournament_only12k.sh"
fi
echo "[promotion-gate] cooperative route bank rejected; no larger run launched"
