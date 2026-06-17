#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
WAIT_SESSION="${WAIT_SESSION:-codet5_nextlat_ce_budget_055633}"
STAMP="${NEXTLAT_LOW_QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOW_STAMP="${STAMP}_low_hard10"
HARD11_STAMP="${STAMP}_hard11"

cd "$ROOT_DIR"

echo "[$(date -Is)] Queue: wait_session=${WAIT_SESSION}"
while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep "${QUEUE_POLL_SECONDS:-300}"
done
echo "[$(date -Is)] Wait session finished or not present: ${WAIT_SESSION}"

echo "[$(date -Is)] Running low-lambda hard10 sweep: stamp=${LOW_STAMP}"
NEXTLAT_CE_LOW_HARD10_GRID_STAMP="$LOW_STAMP" \
  bash scripts/run_codet5_small_nextlat_ce_low_hard10_grid.sh

LOW_REPORT="$(
  ls -t "test_reports/codet5_small_nextlat_ce_low_hard10_grid_${LOW_STAMP}"_*.json 2>/dev/null | head -n 1
)"
if [[ -z "$LOW_REPORT" || ! -f "$LOW_REPORT" ]]; then
  echo "Missing low-lambda report for stamp ${LOW_STAMP}" >&2
  exit 1
fi

read -r BEST_TTT BEST_LAMBDA BEST_TOP1 BEST_TOP2 BEST_TOPMAX < <(
  "$PYTHON_BIN" - "$LOW_REPORT" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path) as f:
    data = json.load(f)

rows = []
for row in data.get("combinations", []):
    if row.get("status") != "success":
        continue
    params = row.get("parameters_used") or {}
    if not params.get("training.nextlat.enabled"):
        continue
    score = row.get("score") or {}
    top1 = score.get("top1_solved_tasks", score.get("top1_score", 0))
    top2 = score.get("top2_solved_tasks", score.get("top2_score", 0))
    topmax = score.get("top_max_solved_tasks", score.get("top_max_score", 0))
    pix2 = float(score.get("pixel_acc_top2", 0.0) or 0.0)
    duration = float(row.get("duration_sec", 0.0) or 0.0)
    ttt = int(params.get("training.target_total_ttt_items", 20000))
    lam = float(params.get("training.nextlat.lambda_h", 0.01))
    rows.append((top2, top1, topmax, pix2, -duration, -lam, ttt, lam))

if not rows:
    raise SystemExit("No successful NextLat rows in low-lambda report")

rows.sort(reverse=True)
top2, top1, topmax, _pix2, _neg_duration, _neg_lam, ttt, lam = rows[0]
print(ttt, lam, top1, top2, topmax)
PY
)

echo "[$(date -Is)] Selected hard11 condition from ${LOW_REPORT}: ttt=${BEST_TTT} lambda_h=${BEST_LAMBDA} top1=${BEST_TOP1} top2=${BEST_TOP2} topmax=${BEST_TOPMAX}"

echo "[$(date -Is)] Running hard11 CE vs CE+NextLat: stamp=${HARD11_STAMP}"
CODET5_NEXTLAT_HARD11_TTT_ITEMS="$BEST_TTT" \
CODET5_NEXTLAT_HARD11_LAMBDA_H="$BEST_LAMBDA" \
NEXTLAT_CE_HARD11_COMPARE_STAMP="$HARD11_STAMP" \
  bash scripts/run_codet5_small_nextlat_ce_hard11_compare.sh

echo "[$(date -Is)] Queue complete"
