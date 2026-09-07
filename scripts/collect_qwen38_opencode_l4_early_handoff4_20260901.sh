#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.56.189
remote=/home/ubuntu/arc2026/eval_out/qwen38_opencode_l4_early_handoff4_c4_gh200b_20260901
dest=/media/jcole75/8T/arc2026-runs/qwen38_opencode_l4_early_handoff4_c4_gh200b_20260901
partial=${dest}.partial
repo=/home/jcole75/arc2026

[[ ! -e "$dest" && ! -e "$partial" ]]
deadline=$((SECONDS + 10800))
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote/COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote/FAILED'"; then
    echo "remote run failed before collection: $remote" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "timed out waiting for remote completion: $remote" >&2
    exit 1
  fi
  sleep 15
done
mkdir -p "$partial"
rsync -a --exclude='scratch/*/.home/' --exclude='scratch/*/.cache/' \
  "$host:$remote/" "$partial/"
python3 "$repo/scripts/audit_qwen38_opencode_l4_early_handoff4.py" \
  --candidate-records "$partial/final.records.json" \
  --control-records /media/jcole75/8T/arc2026-runs/qwen38_opencode_shortest120_timing_c8_gh200b_20260901/shortest30_overall/final.records.json \
  --panel "$repo/docs/experiments/qwen38_opencode_l4_early_handoff4_panel_20260901.json" \
  --solutions "$repo/data/arc-agi-2_evaluation_solutions.json" \
  --output "$partial/INDEPENDENT_AUDIT.json"
mkdir -p "$partial/provenance"
install -m 0444 \
  "$repo/scripts/audit_qwen38_opencode_l4_early_handoff4.py" \
  "$repo/scripts/collect_qwen38_opencode_l4_early_handoff4_20260901.sh" \
  "$repo/docs/experiments/qwen38_opencode_l4_early_handoff4_panel_20260901.json" \
  "$repo/docs/experiments/qwen38_opencode_l4_early_handoff4_plan_20260901.json" \
  "$partial/provenance/"
touch "$partial/AUDIT_COMPLETE"
(
  cd "$partial"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
mv "$partial" "$dest"
chmod -R a-w "$dest"
