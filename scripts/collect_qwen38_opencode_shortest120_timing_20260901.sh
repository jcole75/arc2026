#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.56.189
unit=arc-gh200b-qwen38-opencode-shortest120-timing-after-reveal-long-20260901.service
remote=/home/ubuntu/arc2026/eval_out/qwen38_opencode_shortest120_timing_c8_gh200b_20260901
dest=/media/jcole75/8T/arc2026-runs/qwen38_opencode_shortest120_timing_c8_gh200b_20260901
partial=${dest}.partial
repo=/home/jcole75/arc2026
manifest=$repo/docs/experiments/qwen38_opencode_shortest120_panels_20260901.json
solutions=$repo/data/arc-agi-2_evaluation_solutions.json

terminal=timeout
for _ in $(seq 1 900); do
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" "test -f '$remote/COMPLETE'"; then
    terminal=complete
    break
  fi
  active=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" \
    "systemctl is-active '$unit' 2>/dev/null || true")
  if [[ "$active" != active && "$active" != activating ]]; then
    terminal=failed
    break
  fi
  sleep 30
done

[[ ! -e "$dest" && ! -e "$partial" ]]
mkdir -p "$partial"
rsync -a \
  --exclude='*/scratch/*/.home/' \
  --exclude='*/scratch/*/.cache/' \
  --exclude='*/scratch/*/.local/' \
  --exclude='*/scratch/*/.config/' \
  --exclude='*/host_full_seed/' \
  --exclude='*/host_training_*/' \
  --exclude='*/host_final/' \
  "$host:$remote/" "$partial/"

mkdir -p "$partial/provenance"
install -m 0444 \
  "$repo/scripts/prepare_qwen38_opencode_shortest120_panels.py" \
  "$repo/scripts/audit_qwen38_opencode_shortest120_timing.py" \
  "$repo/scripts/launch_gh200b_qwen38_opencode_shortest120_timing_20260901.sh" \
  "$repo/scripts/collect_qwen38_opencode_shortest120_timing_20260901.sh" \
  "$repo/docs/experiments/qwen38_opencode_shortest120_timing_plan_20260901.json" \
  "$repo/docs/experiments/qwen38_opencode_shortest120_panels_20260901.json" \
  "$repo/eval_out/qwen38_opencode_shortest120_prepared_20260901/analysis.json" \
  "$partial/provenance/"

if [[ "$terminal" == complete ]]; then
  python3 "$repo/scripts/audit_qwen38_opencode_shortest120_timing.py" \
    --root "$partial" \
    --manifest "$manifest" \
    --solutions "$solutions" \
    --output "$partial/INDEPENDENT_AUDIT.json"
  touch "$partial/AUDIT_COMPLETE"
else
  python3 - "$partial/INFRASTRUCTURE_INVALID.json" "$terminal" <<'PY'
import json
from pathlib import Path
import sys

Path(sys.argv[1]).write_text(
    json.dumps(
        {
            "collector_terminal_state": sys.argv[2],
            "quality_evidence": False,
            "status": "infrastructure_invalid",
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
)
PY
  ssh "$host" "systemctl show '$unit' -p ActiveState -p SubState -p Result -p ExecMainStatus" \
    >"$partial/REMOTE_UNIT_STATE.txt" || true
  ssh "$host" "sudo journalctl -u '$unit' --no-pager -n 400" \
    >"$partial/REMOTE_JOURNAL.txt" 2>&1 || true
fi

python3 - "$partial" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
rows = []
for path in sorted(root.rglob("*")):
    if path.is_file() and not path.is_symlink() and path.name != "SHA256SUMS":
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n")
PY
(cd "$partial" && sha256sum -c --quiet SHA256SUMS)
mv "$partial" "$dest"
chmod -R a-w "$dest"
[[ "$terminal" == complete ]]
