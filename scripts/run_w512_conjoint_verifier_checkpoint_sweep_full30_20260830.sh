#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
plan=$repo/docs/experiments/w512_conjoint_verifier_checkpoint_sweep_full30_plan_20260830.json
split=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
bank=$repo/docs/experiments/w512_candidate_verifier_full30_candidate_bank_20260830.json
panel=$repo/docs/experiments/w512_candidate_verifier_full30_panel_20260830.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
waiter=$repo/scripts/wait_launch_collect_gh200a_w512_candidate_verifier_eval8_20260830.sh
summarizer=$repo/scripts/summarize_w512_conjoint_verifier_checkpoint_sweep.py
archive_base=/media/jcole75/8T/arc2026-runs
sweep_archive=$archive_base/w512_conjoint_verifier_checkpoint_sweep_full30_v1_20260830
dashboard_root=$archive_base/arc-sandbox-c30-dashboard

declare -A checkpoint_sha=(
  [1000]=91cc75f2feedf714bb68ba3f43124dba41e23d494a25141c2c80ad996fb82d50
  [2000]=4443f51984bdc69036c8fb3ce5433e71bb9a72773c1b9497f0337684bdb358f3
  [3000]=ccc18a9e565327b7b77daf5476d27eaa2b1c380719b856d0f4bb27b5592441c9
  [4000]=225100adfcee89fb52ec451369e8e4dc1703526d9bb0ae84319557b35997b933
  [5000]=606dedd4bb8c7b19e1679045c657ecab61e2cc4749cb24a07bfdca9e0c3158e1
)

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

echo '8608760abb4d21e144cf13c8ce2ec8a2c16239d60f54c42b3bd48f9662712464'"  $plan" | sha256sum -c --quiet
echo '7adb6cdecc1b71ddf8fe97d4d6c62edc910c3743f3cacb1c1026e2e2273e5bad'"  $split" | sha256sum -c --quiet
echo '2a23bd3734f3798a928177b9c0bbeea2406f5d5d2656912a3a3213b9aeead655'"  $bank" | sha256sum -c --quiet
echo 'f67a6c9928cb136cfd739c21215de40fac8533b2d0a79fdca88c1fdb2583e704'"  $panel" | sha256sum -c --quiet
[[ -s "$solutions" && ! -e "$sweep_archive" ]]

for step in 1000 2000 3000 4000; do
  archive=$archive_base/w512_conjoint_verifier_full30_step${step}_eval_v1_gh200a_20260830
  if [[ -f "$archive/COLLECTION_COMPLETE.json" ]]; then
    say "step $step already collected; retaining exact archive"
    continue
  fi
  say "launching label-free full30 ranking for checkpoint step $step"
  env \
    VERIFIER_EVAL_BUNDLE_REMOTE=/home/ubuntu/arc2026-staged/w512-conjoint-verifier-full30-step${step}-v1-20260830 \
    VERIFIER_EVAL_ROOT=/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier_full30_step${step}_eval_v1_gh200a_20260830 \
    VERIFIER_EVAL_UNIT=arc-gh200a-w512-conjoint-verifier-full30-step${step}-eval-v1-20260830.service \
    VERIFIER_BANK="$bank" \
    VERIFIER_PANEL="$panel" \
    VERIFIER_PANEL_KEY=dev_task_ids \
    VERIFIER_BANK_SHA=2a23bd3734f3798a928177b9c0bbeea2406f5d5d2656912a3a3213b9aeead655 \
    VERIFIER_PANEL_SHA=f67a6c9928cb136cfd739c21215de40fac8533b2d0a79fdca88c1fdb2583e704 \
    VERIFIER_CHECKPOINT_STEP="$step" \
    VERIFIER_CHECKPOINT_SHA="${checkpoint_sha[$step]}" \
    VERIFIER_ARCHIVE="$archive" \
    VERIFIER_DASHBOARD_HTML="$dashboard_root/grouped-gh200a-w512-conjoint-verifier-full30-step${step}-v1-20260830.html" \
    VERIFIER_DASHBOARD_JSON="$dashboard_root/grouped-gh200a-w512-conjoint-verifier-full30-step${step}-v1-20260830.json" \
    bash "$waiter"
done

temp=$(mktemp -d "$archive_base/.w512-conjoint-verifier-checkpoint-sweep.XXXXXX")
cleanup() { rm -rf -- "$temp"; }
trap cleanup EXIT

python3 "$summarizer" \
  --plan "$plan" \
  --split "$split" \
  --solutions "$solutions" \
  --archive "1000=$archive_base/w512_conjoint_verifier_full30_step1000_eval_v1_gh200a_20260830" \
  --archive "2000=$archive_base/w512_conjoint_verifier_full30_step2000_eval_v1_gh200a_20260830" \
  --archive "3000=$archive_base/w512_conjoint_verifier_full30_step3000_eval_v1_gh200a_20260830" \
  --archive "4000=$archive_base/w512_conjoint_verifier_full30_step4000_eval_v1_gh200a_20260830" \
  --archive "5000=$archive_base/w512_conjoint_verifier_full30_eval_v1_gh200a_20260830" \
  --output-json "$temp/checkpoint_sweep_score.json" \
  --output-markdown "$temp/README.md"
cp "$plan" "$temp/plan.json"
cp "$split" "$temp/paired_split.json"
cp "$summarizer" "$temp/summarizer.py"
touch "$temp/SWEEP_AUDIT_COMPLETE"
(
  cd "$temp"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
find "$temp" -type f -exec chmod 0444 {} +
find "$temp" -type d -exec chmod 0555 {} +
mv "$temp" "$sweep_archive"
trap - EXIT
say "checkpoint sweep collected at $sweep_archive"
