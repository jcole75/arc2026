#!/usr/bin/env bash
set -euo pipefail

HOST=${HOST:-ubuntu@192.222.56.189}
UNIT=${UNIT:-arc-gh200b-qwen38-opencode-stateful-reveal-balanced4-retry1-20260901.service}
REMOTE=${REMOTE:-/home/ubuntu/arc2026/eval_out/qwen38_opencode_stateful_reveal_balanced4_gh200b_20260901_retry1}
DEST=${DEST:-/media/jcole75/8T/arc2026-runs/qwen38_opencode_stateful_reveal_balanced4_gh200b_20260901_retry1}
PLAN_FILE=${PLAN_FILE:-/home/jcole75/arc2026/docs/experiments/qwen38_opencode_stateful_reveal_balanced4_gh200b_retry1_plan_20260901.json}
LAUNCH_FILE=${LAUNCH_FILE:-/home/jcole75/arc2026/scripts/launch_gh200b_qwen38_opencode_stateful_reveal_balanced4_20260901.sh}
PARTIAL="${DEST}.partial"
SOLUTIONS=/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

terminal=timeout
for _ in $(seq 1 125); do
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" "test -f '$REMOTE/COMPLETE'"; then
    terminal=complete
    break
  fi
  active=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" \
    "systemctl is-active '$UNIT' 2>/dev/null || true")
  if [[ "$active" != active ]]; then
    terminal=failed
    break
  fi
  sleep 30
done

if [[ "$terminal" != complete ]]; then
  FAILURE_DEST="${DEST}.infrastructure-invalid"
  FAILURE_PARTIAL="${FAILURE_DEST}.partial"
  test ! -e "$FAILURE_DEST"
  test ! -e "$FAILURE_PARTIAL"
  mkdir -p "$FAILURE_PARTIAL"
  rsync -a \
    --exclude='*/workspace/.home/' \
    --exclude='*/workspace/.cache/' \
    --exclude='*/workspace/.local/' \
    --exclude='*/workspace/.config/' \
    --exclude='*/host_full_seed/' \
    --exclude='*/host_training_*/' \
    --exclude='*/host_final/' \
    "$HOST:$REMOTE/" "$FAILURE_PARTIAL/"
  mkdir -p "$FAILURE_PARTIAL/provenance"
  install -m 0444 \
    /home/jcole75/arc2026/scripts/run_arc2_opencode_stateful_reveal_gate_v1.py \
    /home/jcole75/arc2026/scripts/audit_qwen38_opencode_stateful_reveal_gate_v1.py \
    "$LAUNCH_FILE" \
    "$PLAN_FILE" \
    "$FAILURE_PARTIAL/provenance/"
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" \
    "systemctl show '$UNIT' -p ActiveState -p SubState -p Result -p ExecMainStatus -p MainPID" \
    > "$FAILURE_PARTIAL/REMOTE_UNIT_STATE.txt" || true
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" \
    "sudo journalctl -u '$UNIT' --no-pager -n 300" \
    > "$FAILURE_PARTIAL/REMOTE_JOURNAL.txt" 2>&1 || true
  /usr/bin/python3 - "$FAILURE_PARTIAL" "$terminal" <<'PY'
from __future__ import annotations
import json
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
(root / "INFRASTRUCTURE_INVALID.json").write_text(
    json.dumps(
        {
            "status": "infrastructure_invalid",
            "collector_terminal_state": sys.argv[2],
            "remote_complete_marker_present": False,
            "collected_unix": time.time(),
            "quality_evidence": False,
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
PY
  /usr/bin/python3 - "$FAILURE_PARTIAL" <<'PY'
from __future__ import annotations
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
rows = []
for path in sorted(root.rglob("*")):
    if not path.is_file() or path.is_symlink() or path.name == "SHA256SUMS":
        continue
    rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n")
PY
  (cd "$FAILURE_PARTIAL" && sha256sum -c --quiet SHA256SUMS)
  mv "$FAILURE_PARTIAL" "$FAILURE_DEST"
  chmod -R a-w "$FAILURE_DEST"
  echo "remote evaluator ended without COMPLETE; archived $FAILURE_DEST" >&2
  exit 1
fi

ssh -o BatchMode=yes -o ConnectTimeout=5 "$HOST" "test -f '$REMOTE/COMPLETE'"
test ! -e "$DEST"
test ! -e "$PARTIAL"
mkdir -p "$PARTIAL"
rsync -a \
  --exclude='*/workspace/.home/' \
  --exclude='*/workspace/.cache/' \
  --exclude='*/workspace/.local/' \
  --exclude='*/workspace/.config/' \
  --exclude='*/host_full_seed/' \
  --exclude='*/host_training_*/' \
  --exclude='*/host_final/' \
  "$HOST:$REMOTE/" "$PARTIAL/"

mkdir -p "$PARTIAL/provenance"
install -m 0444 \
  /home/jcole75/arc2026/scripts/run_arc2_opencode_stateful_reveal_gate_v1.py \
  /home/jcole75/arc2026/scripts/audit_qwen38_opencode_stateful_reveal_gate_v1.py \
  "$LAUNCH_FILE" \
  "$PLAN_FILE" \
  "$PARTIAL/provenance/"

/usr/bin/python3 /home/jcole75/arc2026/scripts/audit_qwen38_opencode_stateful_reveal_gate_v1.py \
  --root "$PARTIAL" \
  --solutions "$SOLUTIONS" \
  --output "$PARTIAL/INDEPENDENT_AUDIT.json"
touch "$PARTIAL/AUDIT_COMPLETE"

/usr/bin/python3 - "$PARTIAL" <<'PY'
from __future__ import annotations
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
rows = []
for path in sorted(root.rglob("*")):
    if not path.is_file() or path.is_symlink() or path.name == "SHA256SUMS":
        continue
    rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n")
PY

(cd "$PARTIAL" && sha256sum -c --quiet SHA256SUMS)
mv "$PARTIAL" "$DEST"
chmod -R a-w "$DEST"
echo "archived $DEST"
