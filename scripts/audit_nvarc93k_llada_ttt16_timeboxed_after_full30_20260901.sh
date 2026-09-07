#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
nvarc=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_combined_local3090_20260901
llada=/media/jcole75/8T/arc2026-runs/architects_llada_step8_ttt16_batch2_global20264831_full30_gh200b_20260901
output=/media/jcole75/8T/arc2026-runs/nvarc93k_plus_llada_global20264831_step16_fixed_second_timeboxed_full30_gate_20260901
audit=$repo/scripts/audit_nvarc_llada_fixed_second_timeboxed.py
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

while [[ ! -e "$llada/AUDIT_COMPLETE" ]]; do
  if systemctl --user is-failed --quiet arc-finalize-gh200b-architects-llada-step8-ttt16-full30-20260901.service; then
    say 'LLaDA TTT16 finalizer failed before archive completion'
    exit 13
  fi
  sleep 20
done

[[ "$(sha256sum "$audit" | awk '{print $1}')" == 00523defec3c4af21755b7ce65bf19ea5bbd4ed6fb65f17247a1e3d371287a56 ]]
[[ "$(sha256sum "$nvarc/SHA256SUMS" | awk '{print $1}')" == ee7d19480b81c8f08168428e17029c46f6aee097d055a060030167bdcb02f6e8 ]]
(cd "$nvarc" && sha256sum -c --quiet SHA256SUMS)
(cd "$llada" && sha256sum -c --quiet SHA256SUMS)
[[ ! -e "$output" ]]

python3 "$audit" \
  --nvarc "$nvarc" \
  --llada "$llada" \
  --llada-run-subdir run/run \
  --llada-step 16 \
  --llada-attempt attempt_2 \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --output "$output"

(cd "$output" && sha256sum -c --quiet SHA256SUMS)
jq '{baseline:.baseline.official_top2_points,llada:.llada_standalone.official_top2_points,merged:.merged.official_top2_points,delta:.delta_official_top2_points,gained:.gained_query_keys,lost:.lost_query_keys,promotion:.promotion_gate}' "$output/report.json"
say "immutable NVARC plus LLaDA TTT16 time-boxed gate complete: $output"
