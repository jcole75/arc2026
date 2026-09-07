#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
generation=$repo/eval_out/qwen38_natural_direct_dpo_short96_k4_20260901
score=$repo/eval_out/qwen38_natural_direct_dpo_short96_k4_persistent_score_20260901
pairs=$repo/eval_out/qwen38_natural_direct_dpo_pairs_short96_k4_20260901
first_pairs=$repo/eval_out/qwen38_natural_direct_dpo_pairs48_k8_persistent_20260901
combined=$repo/eval_out/qwen38_natural_direct_dpo_combined144_20260901
archive=/media/jcole75/8T/arc2026-runs/qwen38_natural_direct_dpo_combined144_20260901
staging=${archive}.staging
runtime=/tmp/arc-transformer-code-executor-runtime-copy-v1-test3
data_scripts=/media/jcole75/8T/1aaa-2026-arc-data/scripts
holdout=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json

say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
if test -e "$archive/AUDIT_COMPLETE"; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
test ! -e "$archive"
test ! -e "$staging"

while test ! -s "$generation/GENERATION_COMPLETE"; do
  if test -e "$generation/FAILED"; then exit 1; fi
  sleep 10
done
test "$(wc -l <"$generation/generation_attempts.jsonl")" = 384

if test ! -e "$score"; then
  say 'running persistent pinned score for short96 K4'
  PYTHONPATH="$data_scripts" "$runtime/venv/bin/python" \
    "$repo/scripts/score_arc2_direct_generation_persistent_v1.py" \
    --generation-root "$generation" \
    --challenges "$repo/data/arc-agi-2_training_challenges.json" \
    --solutions "$repo/data/arc-agi-2_training_solutions.json" \
    --output-dir "$score" \
    --executor-runtime-manifest "$runtime/manifest.json" \
    --expected-runtime-manifest-sha256 06bc55a7e21ff85e46740381e92216feaa4c44e0208dc095180ebbbfd5c95075 \
    --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
    --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
    --candidate-timeout 2 --candidate-memory-mb 2048 \
    >"$generation/persistent_score_stdout.json"
fi
test -s "$score/COMPLETE"

if test ! -e "$pairs"; then
  say 'building short96 natural pairs'
  /usr/bin/python3 "$repo/scripts/build_qwen38_natural_direct_dpo_pairs.py" \
    --screen-root "$score" \
    --challenges "$repo/data/arc-agi-2_training_challenges.json" \
    --solutions "$repo/data/arc-agi-2_training_solutions.json" \
    --forbidden-holdout-challenges "$holdout" \
    --output-dir "$pairs" \
    --plan "$repo/docs/experiments/qwen38_natural_direct_dpo_short96_k4_plan_20260901.json" \
    --max-pairs-per-task 2 --minimum-mixed-tasks 24 \
    --validation-fraction 0.25 --split-seed 20260901 \
    >"$generation/pair_builder_stdout.json"
fi
(cd "$pairs" && sha256sum -c --quiet SHA256SUMS)
(cd "$first_pairs" && sha256sum -c --quiet SHA256SUMS)

if test ! -e "$combined"; then
  say 'combining disjoint natural pair corpora'
  /usr/bin/python3 "$repo/scripts/combine_qwen38_natural_direct_dpo_pair_corpora.py" \
    --corpus "$first_pairs" --corpus "$pairs" \
    --output-dir "$combined" --minimum-mixed-tasks 24 \
    >"$generation/combine_stdout.json"
fi
(cd "$combined" && sha256sum -c --quiet SHA256SUMS)

mkdir -p "$staging/first_generation" "$staging/first_score" "$staging/first_pairs" \
  "$staging/second_generation" "$staging/second_score" "$staging/second_pairs" \
  "$staging/combined" "$staging/frozen"
for name in generation_plan.json generation_attempts.jsonl GENERATION_COMPLETE; do
  install -m 0444 "$repo/eval_out/qwen38_natural_direct_dpo_mine48_k8_20260901/$name" "$staging/first_generation/"
  install -m 0444 "$generation/$name" "$staging/second_generation/"
done
rsync -a "$repo/eval_out/qwen38_natural_direct_dpo_mine48_k8_persistent_score_20260901/" "$staging/first_score/"
rsync -a "$first_pairs/" "$staging/first_pairs/"
rsync -a "$score/" "$staging/second_score/"
rsync -a "$pairs/" "$staging/second_pairs/"
rsync -a "$combined/" "$staging/combined/"
for path in \
  docs/experiments/qwen38_natural_direct_dpo_mine48_k8_plan_20260901.json \
  docs/experiments/qwen38_natural_direct_dpo_short96_k4_plan_20260901.json \
  docs/experiments/qwen38_natural_rollout_dpo_design_sweep_plan_20260901.json \
  scripts/run_arc2_direct_code_screen_v1.py \
  scripts/verify_arc2_direct_candidate_v1.py \
  scripts/score_arc2_direct_generation_persistent_v1.py \
  scripts/build_qwen38_natural_direct_dpo_pairs.py \
  scripts/combine_qwen38_natural_direct_dpo_pair_corpora.py; do
  install -m 0444 "$repo/$path" "$staging/frozen/"
done
jq -n \
  --arg status "$(jq -r .status "$combined/receipt.json")" \
  --argjson counts "$(jq -c .counts "$combined/receipt.json")" \
  --arg completed_at "$(date -u +%FT%TZ)" \
  '{status:$status,counts:$counts,completed_at:$completed_at}' >"$staging/RESULT.json"
printf 'status=complete\nfinished_at=%s\n' "$(date -u +%FT%TZ)" >"$staging/AUDIT_COMPLETE"
(cd "$staging" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
mv "$staging" "$archive"
chmod -R a-w "$archive"
say "immutable combined archive complete: $archive"
