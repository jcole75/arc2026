#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft_matched_opencode_gate8_c8_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_matched_opencode_gate8_c8_gh200b_20260902
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=$repo/docs/experiments/qwen38_canonical_sft_matched_opencode_gate8_plan_20260902.json
panel=$repo/docs/experiments/qwen38_canonical_sft_matched_opencode_gate8_panel_20260902.json
empty=$repo/docs/experiments/qwen38_canonical_sft_matched_opencode_gate8_empty_baseline_20260902.json
solutions=$repo/data/arc-agi-2_training_solutions.json
auditor=$repo/scripts/audit_qwen38_canonical_sft_matched_opencode_gate8.py
launcher=$repo/scripts/launch_gh200b_qwen38_canonical_sft_matched_opencode_gate8_20260902.sh
expected_plan_sha=dec7c267588c8a257cddb71ecaf8404092ed58cf8b996ab9bb8edd7e1564d96c
expected_panel_sha=1c3e3ad4e7aeb677187fb2d1d84bcbe4bbe048474737607c56ab28cbdffc0db8
expected_empty_sha=c041440f622b557d6ef3f8ed9b83f0e412e2effbc2aa440aadd17ba7b2da70a9
expected_solutions_sha=9f07a38bd25af5e83aa5bf85c5cb1a1fefdb30f6a755256fa65429e697ca97f9
expected_auditor_sha=6effc5ddd2ad58ced9175e9d31b00291d04b20268616d27ff5319ddd0139c9e9
expected_launcher_sha=dc6af175ae8c9f965644e406f4e65b3b1ef25a8ec42476ff2127bb9eed92c0e1

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
verify_local_remote_manifest() {
  local local_root=$1 remote_root=$2 digest path relative actual
  while read -r digest path; do
    path=${path#\*}
    if [[ "$path" == /* ]]; then
      relative=${path#"$remote_root"/}
      [[ "$relative" != "$path" ]]
    else
      relative=$path
    fi
    [[ -f "$local_root/$relative" ]]
    actual=$(sha256sum "$local_root/$relative" | awk '{print $1}')
    [[ "$actual" == "$digest" ]]
  done <"$local_root/SHA256SUMS"
}
publish_remote_audit_marker() {
  local audit_utc=$1 manifest_sha=$2
  ssh -o BatchMode=yes "$host" "set -e; \
    test -s '$remote/REMOTE_GENERATION_COMPLETE'; test -s '$remote/SERVER_RESTORED'; \
    curl -fsS http://127.0.0.1:8000/v1/models | grep -Fq '\"id\":\"qwen38-nvfp4\"'; \
    metrics=\$(curl -fsS http://127.0.0.1:8000/metrics); \
    test \"\$(printf '%s\\n' \"\$metrics\" | awk '/^vllm:num_requests_running\\{/ {r+=\$NF} /^vllm:num_requests_waiting\\{/ {w+=\$NF} END {print r+0,w+0}')\" = '0 0'; \
    printf 'utc=%s\\narchive_manifest_sha256=%s\\nserver_validation=idle_qwen38-nvfp4\\n' \
      '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; \
    mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
}

if [[ -s "$receipt" ]]; then
  [[ -d "$archive" && -s "$archive/AUDIT_COMPLETE" && -s "$archive/SHA256SUMS" ]]
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  manifest_sha=$(awk -F= '$1=="manifest_sha256" {print $2}' "$receipt")
  [[ "$manifest_sha" == "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')" ]]
  publish_remote_audit_marker "$(date -u +%FT%TZ)" "$manifest_sha"
  say 'existing matched OpenCode archive verified; remote marker repaired'
  exit 0
fi

[[ ! -e "$archive" && ! -e "$staging" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == "$expected_empty_sha" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ "$(sha256sum "$auditor" | awk '{print $1}')" == "$expected_auditor_sha" ]]
[[ "$(sha256sum "$launcher" | awk '{print $1}')" == "$expected_launcher_sha" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/REMOTE_GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote matched OpenCode gate failed; preserving remote artifacts'
    exit 1
  fi
  sleep 30
done

say 'verifying and collecting label-blind matched OpenCode artifacts'
ssh -o BatchMode=yes "$host" "test -s '$remote/SERVER_RESTORED'; cd '$remote' && sha256sum -c --quiet SHA256SUMS"
mkdir -p "$staging/remote" "$staging/audit" "$staging/frozen"
rsync -a --numeric-ids "$host:$remote/" "$staging/remote/"
verify_local_remote_manifest "$staging/remote" "$remote"
install -m 0444 "$plan" "$panel" "$empty" "$auditor" "$launcher" "$staging/frozen/"

python3 "$auditor" \
  --replicate-0-control-records "$staging/remote/replicate0_control/final.records.json" \
  --replicate-0-control-timing "$staging/remote/replicate0_control/ARM_TIMING.json" \
  --replicate-0-candidate-records "$staging/remote/replicate0_candidate/final.records.json" \
  --replicate-0-candidate-timing "$staging/remote/replicate0_candidate/ARM_TIMING.json" \
  --replicate-1-control-records "$staging/remote/replicate1_control/final.records.json" \
  --replicate-1-control-timing "$staging/remote/replicate1_control/ARM_TIMING.json" \
  --replicate-1-candidate-records "$staging/remote/replicate1_candidate/final.records.json" \
  --replicate-1-candidate-timing "$staging/remote/replicate1_candidate/ARM_TIMING.json" \
  --panel "$panel" --plan "$plan" --solutions "$solutions" \
  --output "$staging/audit/report.json" >"$staging/audit/stdout.json"
python3 - "$staging/audit/report.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['protocol_clean'] is True and r['promotion'] is False
assert r['decision'] in {'ADVANCE_TO_NVARC_UNION','REJECT_COMPACT_SFT_TRANSFER'}
PY

find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do sha256sum "$staging/$path" | sed "s#  $staging/#  #"; done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
decision=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["decision"])' "$staging/audit/report.json")
printf 'utc=%s\nstatus=complete\ndecision=%s\npromotion=false\n' "$(date -u +%FT%TZ)" "$decision" >"$staging/AUDIT_COMPLETE"
chmod -R a-w "$staging"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
audit_utc=$(date -u +%FT%TZ)
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\n' "$audit_utc" "$archive" "$manifest_sha" >"$receipt"
chmod a-w "$receipt"
publish_remote_audit_marker "$audit_utc" "$manifest_sha"
say "matched compact-SFT OpenCode gate audited and sealed: $decision"
