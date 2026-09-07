#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_canonical_sft_round_b_dev6_k2_gh200b_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_round_b_dev6_k2_gh200b_20260902
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
round_a=/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_round_a_dev6_k2_gh200b_20260902
runtime=/tmp/arc-transformer-code-executor-runtime-copy-v1-test3
data_scripts=/media/jcole75/8T/1aaa-2026-arc-data/scripts
challenges=$repo/data/arc-agi-2_training_challenges.json
solutions=$repo/data/arc-agi-2_training_solutions.json
plan=$repo/docs/experiments/qwen38_canonical_sft_round_b_dev6_k2_plan_20260902.json
selection_plan=$repo/docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_v2_20260902.json
selector=$repo/scripts/select_qwen38_canonical_sft_checkpoints_v2.py
scorer=$repo/scripts/score_arc2_direct_generation_persistent_v1.py
candidate_verifier=$repo/scripts/verify_arc2_direct_candidate_v1.py
plan_sha=415dc8bdd37b2283bd59cf61f571ec719084dd225a14a7833de945c4ae37e54b
selection_plan_sha=ac5f7d4060bebcd25036d874bd87ca5800dc50d58fb66a2757d875a31a29f9fa
selector_sha=9c35e559c86b6f6f3da5228a69e9383fa71a949531671a79eec129b762a3ff33
scorer_sha=8d2bc2bb73aefbc7e4b624fd6cfa51f21cc564c9737a51136d7df58860de742a
candidate_verifier_sha=64d9f84dc1a3d505239268f4bfb416fe5c7c4ad2d7f4ec13f6813a27b3de2ca9
round_a_selection_sha=392ea015ebb4cdc0cb2521f1a1e9b0da433affe734785bd528c942691110afc1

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

[[ ! -e "$archive" && ! -e "$staging" ]]
[[ -s "$round_a/AUDIT_COMPLETE" ]]
(cd "$round_a" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$round_a/ROUND_A_SELECTION.json" | awk '{print $1}')" == "$round_a_selection_sha" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$plan_sha" ]]
[[ "$(sha256sum "$selection_plan" | awk '{print $1}')" == "$selection_plan_sha" ]]
[[ "$(sha256sum "$selector" | awk '{print $1}')" == "$selector_sha" ]]
[[ "$(sha256sum "$scorer" | awk '{print $1}')" == "$scorer_sha" ]]
[[ "$(sha256sum "$candidate_verifier" | awk '{print $1}')" == "$candidate_verifier_sha" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/REMOTE_GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote Round-B run failed; preserving artifacts for diagnosis'
    exit 1
  fi
  sleep 30
done
ssh -o BatchMode=yes "$host" "test -s '$remote/SERVER_RESTORED'; cd '$remote' && sha256sum -c --quiet SHA256SUMS"

mkdir -p "$staging/remote" "$staging/scores" "$staging/frozen"
rsync -a --numeric-ids "$host:$remote/" "$staging/remote/"
verify_local_remote_manifest "$staging/remote" "$remote"
install -m 0444 "$plan" "$selection_plan" "$selector" "$scorer" "$candidate_verifier" \
  "$repo/scripts/run_arc2_direct_code_screen_v1.py" "$staging/frozen/"

mapfile -t expected < <(/usr/bin/python3.12 - "$plan" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
print('generation_base')
for row in p['arms']['selected_candidates']:
    print(f"generation_{row['arm_id']}_step{int(row['checkpoint'])}")
PY
)
mapfile -t observed < <(find "$staging/remote" -mindepth 1 -maxdepth 1 -type d -name 'generation_*' -printf '%f\n' | sort)
[[ "$(printf '%s\n' "${expected[@]}" | sort)" == "$(printf '%s\n' "${observed[@]}" | sort)" ]]
for name in "${expected[@]}"; do
  generation=$staging/remote/$name
  score=$staging/scores/$name
  [[ "$(wc -l <"$generation/generation_attempts.jsonl")" == 12 && -s "$generation/GENERATION_COMPLETE" ]]
  PYTHONPATH="$data_scripts" "$runtime/venv/bin/python" "$scorer" \
    --generation-root "$generation" --challenges "$challenges" --solutions "$solutions" \
    --output-dir "$score" --executor-runtime-manifest "$runtime/manifest.json" \
    --expected-runtime-manifest-sha256 06bc55a7e21ff85e46740381e92216feaa4c44e0208dc095180ebbbfd5c95075 \
    --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
    --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
    --candidate-timeout 2 --candidate-memory-mb 2048 >"$staging/${name}_score_stdout.json"
done

/usr/bin/python3.12 "$selector" --plan "$selection_plan" \
  --expected-plan-sha256 "$selection_plan_sha" --stage b \
  --round-a-scores-root "$round_a/scores" --round-b-scores-root "$staging/scores" \
  --prior-selection "$round_a/ROUND_A_SELECTION.json" --output "$staging/ROUND_B_SELECTION.json" \
  >"$staging/selector_stdout.json"
/usr/bin/python3.12 - "$staging/ROUND_B_SELECTION.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['status']=='complete' and r['stage']=='b' and r['promotion'] is False
assert len(r['selected'])<=2
assert r['decision'] in {'ADVANCE_TO_MATCHED_OPENCODE','REJECT_COMPACT_SFT'}
PY

find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' | sort -z |
  while IFS= read -r -d '' path; do sha256sum "$staging/$path" | sed "s#  $staging/#  #"; done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
decision=$(/usr/bin/python3.12 -c 'import json,sys; print(json.load(open(sys.argv[1]))["decision"])' "$staging/ROUND_B_SELECTION.json")
printf 'utc=%s\nstatus=complete\nstage=round_b_replicated_confirmation\ndecision=%s\npromotion=false\n' "$(date -u +%FT%TZ)" "$decision" >"$staging/AUDIT_COMPLETE"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
manifest_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\n' "$(date -u +%FT%TZ)" "$archive" "$manifest_sha" >"$receipt"
audit_utc=$(date -u +%FT%TZ)
ssh -o BatchMode=yes "$host" "set -e; test -s '$remote/REMOTE_GENERATION_COMPLETE'; test -s '$remote/SERVER_RESTORED'; printf 'utc=%s\narchive_manifest_sha256=%s\n' '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
say "Round-B generation scored, selected, audited, and archived: $decision"
