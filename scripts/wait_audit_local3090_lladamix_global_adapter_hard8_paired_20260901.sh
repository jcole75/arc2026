#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
owner=arc-local3090-lladamix-global-adapter-hard8-paired-retry2-20260901.service
root=/media/jcole75/8T/arc2026-runs/architects_lladamix_nvarc_v2_global_adapter_hard8_paired_local3090_20260901_retry2
output=/media/jcole75/8T/arc2026-runs/architects_lladamix_nvarc_v2_global_adapter_hard8_paired_local3090_20260901_retry2-independent-audit
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
auditor=$repo/scripts/audit_lladamix_global_adapter_hard8_paired.py

[[ ! -e "$output" ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ "$(sha256sum "$auditor" | cut -d' ' -f1)" == 0bce9f0adc717b30daf53ab6d44dc107bd1d8a97b8c756b3275c441627de6944 ]]

while [[ ! -e "$root/COMPLETE" ]]; do
  if ! systemctl --user is-active --quiet "$owner"; then
    printf 'owner exited without COMPLETE: %s\n' "$owner" >&2
    exit 1
  fi
  sleep 20
done
[[ -s "$root/SHA256SUMS" && -s "$root/DECISION.json" ]]
(cd "$root" && sha256sum -c --quiet SHA256SUMS)

"$repo/.venv/bin/python" "$auditor" \
  --root "$root" \
  --solutions "$solutions" \
  --output "$output"
(cd "$output" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$output"
