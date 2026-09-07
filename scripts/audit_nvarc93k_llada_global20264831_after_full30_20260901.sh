#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
predecessor=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_local3090_20260901
combined=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_combined_local3090_20260901
llada=/media/jcole75/8T/arc2026-runs/architects_llada_step8_zero_ttt_batch2_global20264831_full30_gh200b_20260901
output=/media/jcole75/8T/arc2026-runs/nvarc93k_plus_llada_global20264831_full30_gate_20260901
audit=$repo/scripts/audit_nvarc93k_llada_positive3_gate.py
continuation=$repo/scripts/continue_and_combine_local3090_nvarc93k_full30_20260901.sh
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
successor_unit=arc-local3090-nvarc93k-full30-continue-combine-20260901.service
tasks=16b78196,16de56c4,221dfab4,247ef758,2d0172a1,332f06d7,36a08778,3dc255db,409aa875,446ef5d2,4a21e3da,4c416de3,53fb4810,581f7754,62593bfd,7666fa5d,78332cb0,7b0280bc,7b3084d4,88bcf3b4,8f215267,9385bd28,9bbf930d,abc82100,b6f77b65,c7f57c3e,d35bdbdc,dd6b8c4b,e12f9a14,f560132c

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

while systemctl --user is-active --quiet "$successor_unit"; do sleep 30; done

[[ "$(sha256sum "$audit" | cut -d' ' -f1)" == 4527cb098fddb68cb1169c4316e5097fe2b813d8bb4a8928d96ba51f43e1e3f4 ]]
[[ "$(sha256sum "$continuation" | cut -d' ' -f1)" == 69da8a57e12f8c72ecbea6dd5e20cb0c2ebf67462019969d9253061b7a18bc9e ]]
[[ "$(sha256sum "$challenge" | cut -d' ' -f1)" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ "$(sha256sum "$llada/SHA256SUMS" | cut -d' ' -f1)" == 39d7a02c5151ad43ae341639dd4033f39ab2f75c8787cdadfe791fd6acd50172 ]]
(cd "$llada" && sha256sum -c --quiet SHA256SUMS)
[[ -e "$llada/AUDIT_COMPLETE" ]]
[[ ! -e "$output" ]]

if [[ -e "$predecessor/COMPLETE" ]]; then
  nvarc=$predecessor
elif [[ -e "$combined/COMPLETE" ]]; then
  nvarc=$combined
else
  say 'no terminal exact full30 NVARC source is available'
  exit 1
fi

(cd "$nvarc" && sha256sum -c --quiet SHA256SUMS)
[[ -s "$nvarc/SOURCE_AUDIT.json" ]]
say "auditing global-fixed LLaDA merge against $nvarc"
python3 "$audit" \
  --nvarc-run "$nvarc" \
  --llada-archive "$llada" \
  --llada-run-subdir run/run \
  --challenges "$challenge" \
  --solutions "$solutions" \
  --task-ids "$tasks" \
  --llada-step 0 \
  --merge-policy fixed-second-llada2 \
  --output-dir "$output"

(cd "$output" && sha256sum -c --quiet SHA256SUMS)
jq '{baseline:.baseline.official_top2_points,merged:.merged.official_top2_points,delta:.delta_official_top2_points,gained:.gained_query_keys,lost:.lost_query_keys,promotion:.promotion_gate}' "$output/report.json"
say "immutable merger gate complete: $output"
