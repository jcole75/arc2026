#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/home/ubuntu/arc2026/eval_out/qwen38_opencode_commit_rescue_gate8_c8_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_commit_rescue_gate8_c8_gh200b_20260902
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=$repo/docs/experiments/qwen38_opencode_commit_rescue_gate8_plan_20260902.json
panel=$repo/docs/experiments/qwen38_opencode_commit_rescue_gate8_panel_20260902.json
solutions=$repo/data/arc-agi-2_evaluation_solutions.json
auditor=$repo/scripts/audit_qwen38_opencode_commit_rescue_gate8.py
expected_plan_sha=192e4a4dcf97289ae5028c5a141bb4dd6aa54dd8bd2d64d2f62fa01aa7364081
expected_panel_sha=90fbbea597c530f21c915a56d14b467a9e9bb0ae7c57c19b454d8028045c1f52

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

publish_remote_audit_marker() {
  local audit_utc=$1 manifest_sha=$2
  ssh -o BatchMode=yes "$host" "set -e; \
    test -s '$remote/REMOTE_COMPLETE'; \
    curl -fsS http://127.0.0.1:8000/v1/models | grep -Fq '\"id\":\"qwen38-nvfp4\"'; \
    printf 'utc=%s\\nvalidation=live_qwen38-nvfp4\\n' \
      '$audit_utc' >'$remote/.SERVER_RESTORED.pending'; \
    mv '$remote/.SERVER_RESTORED.pending' '$remote/SERVER_RESTORED'; \
    printf 'utc=%s\\narchive_manifest_sha256=%s\\nserver_validation=live_qwen38-nvfp4\\n' \
      '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; \
    mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
}

if [[ -s "$receipt" ]]; then
  [[ -d "$archive" && -s "$archive/AUDIT_COMPLETE" && -s "$archive/SHA256SUMS" ]]
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  manifest_sha=$(awk -F= '$1 == "manifest_sha256" {print $2}' "$receipt")
  [[ -n "$manifest_sha" && "$manifest_sha" == "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')" ]]
  publish_remote_audit_marker "$(date -u +%FT%TZ)" "$manifest_sha"
  say 'existing commit-rescue archive verified; remote audit marker repaired'
  exit 0
fi
[[ ! -e "$archive" && ! -e "$staging" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/REMOTE_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote commit-rescue gate failed; preserving remote artifacts for diagnosis'
    exit 1
  fi
  sleep 30
done

say 'verifying and collecting label-blind remote commit-rescue artifacts'
ssh -o BatchMode=yes "$host" "cd '$remote' && sha256sum -c --quiet SHA256SUMS"
mkdir -p "$staging/remote" "$staging/audit" "$staging/frozen"
rsync -a --numeric-ids "$host:$remote/" "$staging/remote/"
install -m 0444 "$plan" "$panel" "$auditor" "$staging/frozen/"

python3 "$auditor" \
  --control-records "$staging/remote/control_turn6_rescue8/final.records.json" \
  --control-timing "$staging/remote/control_turn6_rescue8/ARM_TIMING.json" \
  --candidate-records "$staging/remote/candidate_turn4_rescue10/final.records.json" \
  --candidate-timing "$staging/remote/candidate_turn4_rescue10/ARM_TIMING.json" \
  --panel "$panel" --plan "$plan" --solutions "$solutions" \
  --output "$staging/audit/report.json" >"$staging/audit/stdout.json"

find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' | sort -z | while IFS= read -r -d '' path; do
  sha256sum "$staging/$path" | sed "s#  $staging/#  #"
done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\n' "$(date -u +%FT%TZ)" >"$staging/AUDIT_COMPLETE"
chmod -R a-w "$staging"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
audit_utc=$(date -u +%FT%TZ)
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\n' "$audit_utc" "$archive" "$manifest_sha" >"$receipt"
chmod a-w "$receipt"
publish_remote_audit_marker "$audit_utc" "$manifest_sha"
say 'commit-rescue gate scored, audited, and checksum-sealed'
