#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
unit=arc-local3090-nvarc93k-arc15-hard81-100-exact-retry1-20260901.service
dev=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard51_80_local3090_20260901
confirm=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard81_100_local3090_20260901
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
analyzer=$repo/scripts/analyze_nvarc_occurrence_router_confirm_20260901.py
output=$repo/eval_out/nvarc_occurrence_router_confirm_20260901

while systemctl --user is-active --quiet "$unit"; do sleep 20; done
[[ -f "$confirm/COMPLETE" && ! -f "$confirm/FAILED" ]]
[[ -f "$dev/QUALITY_EVIDENCE_COMPLETE" ]]
[[ -f "$dev/SHA256SUMS" && -f "$confirm/SHA256SUMS" ]]
[[ ! -e "$output" ]]
[[ "$(sha256sum "$analyzer" | cut -d' ' -f1)" == aee8c9a56a1abec7616551f3839e5a785aaef098f57d1ee8d9cf9a91d935ef4b ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4 ]]
(cd "$dev" && sha256sum -c --quiet SHA256SUMS)
(cd "$confirm" && sha256sum -c --quiet SHA256SUMS)

python3 "$analyzer" \
  --dev-root "$dev" \
  --confirm-root "$confirm" \
  --solutions "$solutions" \
  --output "$output/report.json"
install -d "$output/provenance"
install -m 0444 "$analyzer" "$0" "$output/provenance/"
(
  cd "$output"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
touch "$output/AUDIT_COMPLETE"
chmod -R a-w "$output"
jq '{policy,dev:.dev.selected,confirm:.confirm.selected,decision}' "$output/report.json"
