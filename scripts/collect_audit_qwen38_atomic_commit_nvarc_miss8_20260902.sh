#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_atomic_commit_nvarc_miss8_c8_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_atomic_commit_nvarc_miss8_c8_gh200b_20260902
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
plan=$repo/docs/experiments/qwen38_atomic_commit_nvarc_miss8_plan_20260902.json
panel=$repo/docs/experiments/spark_x25_4b_nvarc93k_top2_miss8_panel_20260902.json
empty=$repo/docs/experiments/qwen38_atomic_commit_nvarc_miss8_empty_baseline_20260902.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
nvarc_a=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard51_80_local3090_20260901/submission.json
nvarc_b=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_arc15_hard81_100_local3090_20260901/submission.json
auditor=$repo/scripts/audit_qwen38_atomic_commit_nvarc_miss8.py
launcher=$repo/scripts/launch_gh200b_qwen38_atomic_commit_nvarc_miss8_20260902.sh
expected_plan_sha=06a30747abe210387bdcdaa81eaea56b6cc5afcd00f86ef60014e396657f733f
expected_panel_sha=75f766bab1d340583cd1801620b1b780b89463b6fa5b558ff3a9eba5f98bec91
expected_empty_sha=8fbd900723c7650b9c4cb4e636b88f81f82389b128276712430a98e40565b7d4
expected_solutions_sha=a6f5e5f24c874ce39644e7d4043d6d868cc419adf7313f52d1518f0e4b65ccb4
expected_nvarc_a_sha=f766532cff616d84735e264102f7a537cdd0dbbf9789df44ac4af3bfc22c01f3
expected_nvarc_b_sha=bbf1f0a8530b5f27206218be6fc14a492d30bfd1f74b49fd7f2c010704d87fc8
expected_auditor_sha=6f28a8b9b06666f5e90c9fcbba985a4c791ba32bb3375c2cce2ef065c7fa165f
expected_launcher_sha=1e163e8e0ea800a1746a52537bceff78193e7d520d9e3df9e7e7a13d6e901632
production=qwen38-nvfp4-opencode-taskgroup-c30
production_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943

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
    test -s '$remote/REMOTE_GENERATION_COMPLETE'; test -s '$remote/SERVER_PRESERVED'; \
    test \"\$(sudo docker inspect --format '{{.Id}}' '$production')\" = '$production_id'; \
    curl -fsS http://127.0.0.1:8000/v1/models | grep -Fq '\"id\":\"qwen38-nvfp4\"'; \
    metrics=\$(curl -fsS http://127.0.0.1:8000/metrics); \
    test \"\$(printf '%s\\n' \"\$metrics\" | awk '/^vllm:num_requests_running\\{/ {r+=\$NF} /^vllm:num_requests_waiting\\{/ {w+=\$NF} END {print r+0,w+0}')\" = '0 0'; \
    printf 'utc=%s\\narchive_manifest_sha256=%s\\nserver_validation=preserved_idle_qwen38-nvfp4\\n' \
      '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; \
    mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
}

if [[ -s "$receipt" ]]; then
  [[ -d "$archive" && -s "$archive/AUDIT_COMPLETE" && -s "$archive/SHA256SUMS" ]]
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  manifest_sha=$(awk -F= '$1=="manifest_sha256" {print $2}' "$receipt")
  [[ "$manifest_sha" == "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')" ]]
  publish_remote_audit_marker "$(date -u +%FT%TZ)" "$manifest_sha"
  say 'existing atomic OpenCode archive verified; remote marker repaired'
  exit 0
fi

[[ ! -e "$archive" && ! -e "$staging" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ "$(sha256sum "$empty" | awk '{print $1}')" == "$expected_empty_sha" ]]
[[ "$(sha256sum "$solutions" | awk '{print $1}')" == "$expected_solutions_sha" ]]
[[ "$(sha256sum "$nvarc_a" | awk '{print $1}')" == "$expected_nvarc_a_sha" ]]
[[ "$(sha256sum "$nvarc_b" | awk '{print $1}')" == "$expected_nvarc_b_sha" ]]
[[ "$(sha256sum "$auditor" | awk '{print $1}')" == "$expected_auditor_sha" ]]
[[ "$(sha256sum "$launcher" | awk '{print $1}')" == "$expected_launcher_sha" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/REMOTE_GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote atomic OpenCode gate failed; preserving remote artifacts'
    exit 1
  fi
  sleep 30
done

say 'verifying and collecting label-blind atomic OpenCode artifacts'
ssh -o BatchMode=yes "$host" "test -s '$remote/SERVER_PRESERVED'; cd '$remote' && sha256sum -c --quiet SHA256SUMS"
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
  --nvarc-hard51-80 "$nvarc_a" --nvarc-hard81-100 "$nvarc_b" \
  --output "$staging/audit/report.json" >"$staging/audit/stdout.json"
python3 - "$staging/audit/report.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['protocol_clean'] is True and r['promotion'] is False
assert r['decision'] in {'ADVANCE_TO_UNBIASED_NVARC_UNION','REJECT_ATOMIC_COMMIT'}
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
say "matched atomic OpenCode gate audited and sealed: $decision"
