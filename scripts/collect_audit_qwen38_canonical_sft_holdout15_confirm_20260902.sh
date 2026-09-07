#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=${HOLDOUT_REMOTE:-/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft_holdout15_confirm_c8_gh200b_20260902}
archive=${HOLDOUT_ARCHIVE:-/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_holdout15_confirm_c8_gh200b_20260902}
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=${HOLDOUT_LOCAL_PLAN:-$repo/docs/experiments/qwen38_canonical_sft_holdout15_confirm_plan_20260902.json}
panel=$repo/docs/experiments/qwen38_canonical_sft_holdout15_confirm_panel_20260902.json
empty=$repo/docs/experiments/qwen38_canonical_sft_holdout15_confirm_empty_20260902.json
solutions=$repo/data/arc-agi-2_evaluation_solutions.json
auditor=$repo/scripts/audit_qwen38_canonical_sft_holdout15_confirm.py
launcher=$repo/scripts/launch_gh200b_qwen38_canonical_sft_holdout15_confirm_20260902.sh
service=${HOLDOUT_LOCAL_SERVICE:-}
expected_plan_sha=${HOLDOUT_EXPECTED_PLAN_SHA:-97927471b4add5366c40005a212cdac7165af30813928b23f02c88e519577160}
expected_panel_sha=5208925ad11a8499be39016611ee86cb0b4f6ef116b0c31eb445e96c782b0e48
expected_empty_sha=4f1133e57ba3254db32be13543450ebfbc961460ea7c12866b8127b028afc50c
expected_solutions_sha=84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1
expected_auditor_sha=c2cf2ec58dba116363404a2d0f013c4a6b571a4a082203fa219744115ac264a3
expected_launcher_sha=${HOLDOUT_EXPECTED_LAUNCHER_SHA:-8530cbd169b55e342014e279c80ac606c30370b3c222e370672ec2c652a2fbef}
expected_service_sha=${HOLDOUT_EXPECTED_SERVICE_SHA:-}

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
  say 'existing holdout15 confirmation archive verified; remote marker repaired'
  exit 0
fi

[[ ! -e "$archive" && ! -e "$staging" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == "$expected_empty_sha" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ "$(sha256sum "$auditor" | awk '{print $1}')" == "$expected_auditor_sha" ]]
[[ "$(sha256sum "$launcher" | awk '{print $1}')" == "$expected_launcher_sha" ]]
if [[ -n "$service" || -n "$expected_service_sha" ]]; then
  [[ -n "$service" && -n "$expected_service_sha" ]]
  [[ "$(sha256sum "$service" | awk '{print $1}')" == "$expected_service_sha" ]]
fi

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/REMOTE_GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote holdout15 confirmation failed; preserving remote artifacts'
    exit 1
  fi
  sleep 30
done

say 'verifying and collecting label-blind holdout15 confirmation artifacts'
ssh -o BatchMode=yes "$host" "test -s '$remote/SERVER_RESTORED'; cd '$remote' && sha256sum -c --quiet SHA256SUMS"
mkdir -p "$staging/remote" "$staging/audit" "$staging/frozen"
rsync -a --numeric-ids "$host:$remote/" "$staging/remote/"
verify_local_remote_manifest "$staging/remote" "$remote"
install -m 0444 "$plan" "$panel" "$empty" "$auditor" "$launcher" "$staging/frozen/"
if [[ -n "$service" ]]; then install -m 0444 "$service" "$staging/frozen/"; fi

python3 "$auditor" \
  --control-records "$staging/remote/control/final.records.json" \
  --control-timing "$staging/remote/control/ARM_TIMING.json" \
  --control-metrics-before "$staging/remote/control/SERVER_METRICS_BEFORE.prom" \
  --control-metrics-after "$staging/remote/control/SERVER_METRICS_AFTER.prom" \
  --candidate-records "$staging/remote/candidate/final.records.json" \
  --candidate-timing "$staging/remote/candidate/ARM_TIMING.json" \
  --candidate-metrics-before "$staging/remote/candidate/SERVER_METRICS_BEFORE.prom" \
  --candidate-metrics-after "$staging/remote/candidate/SERVER_METRICS_AFTER.prom" \
  --panel "$panel" --plan "$plan" --solutions "$solutions" \
  --output "$staging/audit/report.json" >"$staging/audit/stdout.json"
python3 - "$staging/audit/report.json" <<'PY'
import json,sys
report=json.load(open(sys.argv[1]))
assert report['protocol_clean'] is True and report['promotion'] is False
assert report['decision'] in {'CONFIRM_COMPACT_SFT_FOR_NVARC_UNION','DO_NOT_PROMOTE_COMPACT_SFT'}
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
say "holdout15 compact-SFT confirmation audited and sealed: $decision"
