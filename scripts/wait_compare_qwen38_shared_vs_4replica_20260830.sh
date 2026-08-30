#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
shared=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_c4_dev15_gh200a_20260830
replicas=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_4replica_c4_dev15_gh200b_20260830
output=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_shared_vs_4replica_comparison_20260830
stage=
cleanup() { [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT

while [[ ! -e "$shared/AUDIT_COMPLETE" || ! -e "$replicas/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$shared" && sha256sum -c --quiet SHA256SUMS)
(cd "$replicas" && sha256sum -c --quiet SHA256SUMS)
[[ ! -e "$output" ]]
stage=$(mktemp -d "${output}.staging.XXXXXX")
python3 "$repo/scripts/compare_qwen38_shared_vs_replicas.py" \
  --shared-score "$shared/independent_score.json" \
  --shared-metrics "$shared/server_metrics_terminal.txt" \
  --replica-score "$replicas/independent_score.json" \
  --replica-metrics \
    "$replicas/server_props_terminal/8001.metrics.txt" \
    "$replicas/server_props_terminal/8002.metrics.txt" \
    "$replicas/server_props_terminal/8003.metrics.txt" \
    "$replicas/server_props_terminal/8004.metrics.txt" \
  --output-json "$stage/comparison.json" --output-md "$stage/REPORT.md"
cp "$repo/scripts/compare_qwen38_shared_vs_replicas.py" "$stage/"
manifest=$(mktemp /tmp/qwen38-shared-replica-comparison-manifest.XXXXXX)
(cd "$stage" && find . -type f -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$stage/SHA256SUMS"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$output"
stage=
printf '[%s] immutable topology comparison complete: %s\n' "$(date -Is)" "$output"
