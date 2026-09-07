#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_opencode_arc15_occurrence2_confirm8_c8_gh200b_20260901
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_arc15_occurrence2_confirm8_c8_gh200b_20260901
stage=${archive}.collecting-$$
nvarc=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard81_100_local3090_20260901
panel=$repo/docs/experiments/qwen38_opencode_arc15_occurrence2_confirm8_panel_20260901.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json

[[ ! -e "$archive" ]]
[[ ! -e "$stage" ]]
for _ in $(seq 1 600); do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -f '$remote_root/COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -f '$remote_root/FAILED'"; then
    echo "remote confirmation run failed" >&2
    exit 11
  fi
  sleep 15
done
ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -f '$remote_root/COMPLETE'"

mkdir -p "$stage"
rsync -a "$host:$remote_root/" "$stage/"
[[ -f "$stage/final.records.json" ]]
[[ -f "$stage/submission.json" ]]
[[ -f "$stage/ARM_TIMING.json" ]]

python3 "$repo/scripts/audit_nvarc_occurrence_opencode_merge.py" \
  --nvarc-root "$nvarc" \
  --opencode-root "$stage" \
  --panel "$panel" \
  --panel-name confirm \
  --solutions "$solutions" \
  --threshold 2 \
  --opencode-candidate attempt_1 \
  --output "$stage/OCCURRENCE_MERGE_AUDIT.json"

mkdir -p "$stage/provenance"
cp "$repo/scripts/audit_nvarc_occurrence_opencode_merge.py" "$stage/provenance/"
cp "$repo/scripts/prepare_qwen38_opencode_occurrence_confirm_panel.py" "$stage/provenance/"
cp "$repo/scripts/launch_gh200b_qwen38_opencode_arc15_occurrence2_confirm8_20260901.sh" "$stage/provenance/"
cp "$repo/scripts/wait_launch_gh200b_qwen38_opencode_arc15_occurrence2_confirm8_20260901.sh" "$stage/provenance/"
cp "$repo/scripts/collect_qwen38_opencode_arc15_occurrence2_confirm8_20260901.sh" "$stage/provenance/"
cp "$repo/docs/experiments/qwen38_opencode_arc15_occurrence2_confirm8_panel_20260901.json" "$stage/provenance/"
cp "$repo/docs/experiments/qwen38_opencode_arc15_occurrence2_confirm8_plan_20260901.json" "$stage/provenance/"
cp "$repo/eval_out/qwen38_opencode_arc15_occurrence2_confirm8_prepared_20260901/preparation_receipt.json" "$stage/provenance/"

date -Is >"$stage/AUDIT_COMPLETE"
(
  cd "$stage"
  find . -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c SHA256SUMS
)
mv "$stage" "$archive"
chmod -R a-w "$archive"
echo "$archive"
