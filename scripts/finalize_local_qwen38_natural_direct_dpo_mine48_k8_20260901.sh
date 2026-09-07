#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
unit=arc-qwen38-natural-direct-dpo-mine48-k8-20260901.service
screen=$repo/eval_out/qwen38_natural_direct_dpo_mine48_k8_20260901
pairs=$repo/eval_out/qwen38_natural_direct_dpo_pairs48_k8_20260901
archive=/media/jcole75/8T/arc2026-runs/qwen38_natural_direct_dpo_mine48_k8_20260901
staging=${archive}.staging
holdout=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json

say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

if test -e "$archive/AUDIT_COMPLETE"; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
test ! -e "$archive"
test ! -e "$staging"

while systemctl --user is-active --quiet "$unit"; do
  sleep 20
done
status=$(systemctl --user show "$unit" -p ExecMainStatus --value 2>/dev/null || true)
if test -z "$status" && test -s "$screen/COMPLETE"; then
  status=0
fi
test "$status" = 0
test -s "$screen/COMPLETE"
test -s "$screen/summary.json"
test -s "$screen/scored_attempts.jsonl"
test "$(sha256sum "$holdout" | awk '{print $1}')" = 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c

if test ! -e "$pairs"; then
  say 'building natural same-task DPO pairs'
  /usr/bin/python3 "$repo/scripts/build_qwen38_natural_direct_dpo_pairs.py" \
    --screen-root "$screen" \
    --challenges "$repo/data/arc-agi-2_training_challenges.json" \
    --solutions "$repo/data/arc-agi-2_training_solutions.json" \
    --forbidden-holdout-challenges "$holdout" \
    --output-dir "$pairs" \
    --plan "$repo/docs/experiments/qwen38_natural_direct_dpo_mine48_k8_plan_20260901.json" \
    --max-pairs-per-task 2 \
    --minimum-mixed-tasks 24 \
    --validation-fraction 0.25 \
    --split-seed 20260901 \
    >"$screen/pair_builder_stdout.json"
fi
(cd "$pairs" && sha256sum -c --quiet SHA256SUMS)

mkdir -p "$staging/screen" "$staging/natural_pairs" "$staging/frozen"
rsync -a "$screen/" "$staging/screen/"
rsync -a "$pairs/" "$staging/natural_pairs/"
install -m 0444 "$repo/docs/experiments/qwen38_natural_direct_dpo_mine48_k8_plan_20260901.json" "$staging/frozen/"
install -m 0444 "$repo/docs/experiments/qwen38_natural_rollout_dpo_design_sweep_plan_20260901.json" "$staging/frozen/"
install -m 0444 "$repo/scripts/launch_local_qwen38_natural_direct_dpo_mine48_k8_20260901.sh" "$staging/frozen/"
install -m 0444 "$repo/scripts/build_qwen38_natural_direct_dpo_pairs.py" "$staging/frozen/"
install -m 0444 "$repo/scripts/run_arc2_direct_code_screen_v1.py" "$staging/frozen/"
install -m 0444 "$repo/scripts/verify_arc2_direct_candidate_v1.py" "$staging/frozen/"
jq -n \
  --arg status "$(jq -r .status "$pairs/receipt.json")" \
  --argjson counts "$(jq -c .counts "$pairs/receipt.json")" \
  --arg summary_sha "$(sha256sum "$screen/summary.json" | awk '{print $1}')" \
  --arg pairs_sha "$(sha256sum "$pairs/dpo_pairs.jsonl" | awk '{print $1}')" \
  --arg completed_at "$(date -u +%FT%TZ)" \
  '{status:$status,counts:$counts,screen_summary_sha256:$summary_sha,dpo_pairs_sha256:$pairs_sha,completed_at:$completed_at}' \
  >"$staging/RESULT.json"
printf 'status=complete\nfinished_at=%s\n' "$(date -u +%FT%TZ)" >"$staging/AUDIT_COMPLETE"
(cd "$staging" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
mv "$staging" "$archive"
chmod -R a-w "$archive"
say "immutable archive complete: $archive"
