#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_natural_dpo_generation_gate24_gh200b_20260901
archive=/media/jcole75/8T/arc2026-runs/qwen38_natural_dpo_generation_gate24_gh200b_20260901
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE
runtime=/tmp/arc-transformer-code-executor-runtime-copy-v1-test3
data_scripts=/media/jcole75/8T/1aaa-2026-arc-data/scripts
challenges=$repo/data/arc-agi-2_training_challenges.json
solutions=$repo/data/arc-agi-2_training_solutions.json
plan=$repo/docs/experiments/qwen38_natural_dpo_fixed_generation_gate24_plan_20260901.json
plan_sha=e5d04b49abdd30ee48962acea27fde44ac59044efbf4ec84acc955e2954284a7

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
if [[ -s "$receipt" ]]; then exit 0; fi
[[ ! -e "$archive" && ! -e "$staging" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == "$plan_sha" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/REMOTE_GENERATION_COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED' || test -s '$remote/DEPENDENCY_FAILED'"; then
    say 'remote generation gate failed; preserving remote artifacts for diagnosis'
    exit 1
  fi
  sleep 30
done

if ! ssh -o BatchMode=yes "$host" "test -s '$remote/SERVER_RESTORED'"; then
  ssh -o BatchMode=yes "$host" "set -e; test -s '$remote/NO_CANDIDATE'; curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null; curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | grep -q '\"id\":\"qwen38-nvfp4\"'; metrics=\$(curl -fsS --max-time 5 http://127.0.0.1:8000/metrics); test \"\$(printf '%s\\n' \"\$metrics\" | awk '/^vllm:num_requests_running\\{/ {r+=\$NF} /^vllm:num_requests_waiting\\{/ {w+=\$NF} END {print r+0,w+0}')\" = '0 0'; printf 'utc=%s\\nstate=verified_already_running_after_no_candidate\\n' '$(date -u +%FT%TZ)' >'$remote/SERVER_RESTORED'"
fi

say 'verifying and collecting label-blind remote generation artifacts'
ssh -o BatchMode=yes "$host" "cd '$remote' && sha256sum -c --quiet SHA256SUMS" 2>/dev/null || {
  if ! ssh -o BatchMode=yes "$host" "test -s '$remote/NO_CANDIDATE'"; then exit 2; fi
}
mkdir -p "$staging/remote" "$staging/scores" "$staging/frozen"
rsync -a --numeric-ids "$host:$remote/" "$staging/remote/"
install -m 0444 "$plan" "$repo/scripts/run_arc2_direct_code_generation_only_v1.py" \
  "$repo/scripts/score_arc2_direct_generation_persistent_v1.py" \
  "$repo/scripts/verify_arc2_direct_candidate_v1.py" "$staging/frozen/"

if [[ -s "$staging/remote/NO_CANDIDATE" ]]; then
  printf '{"status":"complete_no_candidate","promoted":[],"mechanism_rejected":false}\n' >"$staging/GENERATION_GATE_SUMMARY.json"
else
  verify_local_remote_manifest "$staging/remote" "$remote"
  mapfile -t generations < <(find "$staging/remote" -mindepth 1 -maxdepth 1 -type d -name 'generation_*' -printf '%f\n' | sort)
  [[ ${#generations[@]} -ge 2 && " ${generations[*]} " == *' generation_base '* ]]
  for name in "${generations[@]}"; do
    generation=$staging/remote/$name
    score=$staging/scores/$name
    [[ "$(wc -l <"$generation/generation_attempts.jsonl")" == 96 ]]
    PYTHONPATH="$data_scripts" "$runtime/venv/bin/python" \
      "$repo/scripts/score_arc2_direct_generation_persistent_v1.py" \
      --generation-root "$generation" --challenges "$challenges" --solutions "$solutions" \
      --output-dir "$score" --executor-runtime-manifest "$runtime/manifest.json" \
      --expected-runtime-manifest-sha256 06bc55a7e21ff85e46740381e92216feaa4c44e0208dc095180ebbbfd5c95075 \
      --expected-verifier-sha256 3a9f4a0074320dbafc07c05d5931301a1aebd811995b5aca272f0751876531ad \
      --expected-sandbox-sha256 f4a67a60adee0da4df13eb50d6cf94bebd25d61975bb95ef4c347758e5fac2e6 \
      --candidate-timeout 2 --candidate-memory-mb 2048 \
      >"$staging/${name}_score_stdout.json"
  done
  /usr/bin/python3 - "$staging" "$plan_sha" <<'PY'
from pathlib import Path
import hashlib,json,math,sys

root=Path(sys.argv[1]); plan_sha=sys.argv[2]
def load(name): return json.loads((root/'scores'/name/'summary.json').read_text())
base=load('generation_base')
def metrics(summary):
    one=summary['normalized']['solve_at_k']['1']
    four=summary['normalized']['solve_at_k']['4']
    wall=float(summary['generation']['wall_seconds'])
    exact4=int(four['exact_tasks'])
    return {
      'official_solve_at_1':float(one['official_task_macro_points']),
      'official_solve_at_4':float(four['official_task_macro_points']),
      'exact_tasks_at_1':int(one['exact_tasks']),
      'exact_tasks_at_4':exact4,
      'query_hits_at_4':int(four['query_hits']),
      'completion_tokens':int(summary['generation']['completion_tokens']),
      'wall_seconds':wall,
      'completion_tokens_per_second':float(summary['generation']['completion_tokens_per_second']),
      'exact_solves_per_hour_at_4':exact4*3600/wall,
      'raw_executable_rate':float(summary['raw']['rates']['contract_ok']),
      'normalized_executable_rate':float(summary['normalized']['rates']['contract_ok']),
      'request_errors':int(summary['generation']['request_errors']),
    }
base_m=metrics(base)
rows=[]
for path in sorted((root/'scores').iterdir()):
    if path.name=='generation_base': continue
    summary=load(path.name); m=metrics(summary)
    official4_nonregression=m['official_solve_at_4']>=base_m['official_solve_at_4']
    query_nonregression=m['query_hits_at_4']>=base_m['query_hits_at_4']
    better_solves=(
      m['exact_tasks_at_4']>base_m['exact_tasks_at_4']
      and official4_nonregression
      and query_nonregression
    )
    equal_faster=(
      m['exact_tasks_at_4']==base_m['exact_tasks_at_4']
      and official4_nonregression
      and query_nonregression
      and m['completion_tokens']<=.85*base_m['completion_tokens']
    )
    m.update({
      'name':path.name,
      'promotion_pass':bool((better_solves or equal_faster) and m['official_solve_at_1']>=base_m['official_solve_at_1'] and m['request_errors']==0),
      'delta_exact_tasks_at_4':m['exact_tasks_at_4']-base_m['exact_tasks_at_4'],
      'delta_official_solve_at_4':m['official_solve_at_4']-base_m['official_solve_at_4'],
      'delta_query_hits_at_4':m['query_hits_at_4']-base_m['query_hits_at_4'],
      'official_solve_at_4_nonregression':official4_nonregression,
      'query_hits_at_4_nonregression':query_nonregression,
      'completion_token_ratio':m['completion_tokens']/base_m['completion_tokens'] if base_m['completion_tokens'] else math.inf,
    })
    rows.append(m)
ranked=sorted(rows,key=lambda x:(x['promotion_pass'],x['delta_exact_tasks_at_4'],x['delta_official_solve_at_4'],x['exact_solves_per_hour_at_4']),reverse=True)
result={
 'status':'complete', 'plan_sha256':plan_sha, 'base':base_m, 'candidates':rows,
 'promoted':[r['name'] for r in ranked if r['promotion_pass']][:2],
 'decision':'PROMOTE_TO_OFFICIAL_ARC_GATE' if any(r['promotion_pass'] for r in rows) else 'NO_GENERATION_PROMOTION',
 'label_safety':{'generation_had_solution_path_argument':False,'scoring_local_after_generation':True,'evaluation_or_holdout_labels_used':False},
}
(root/'GENERATION_GATE_SUMMARY.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({'decision':result['decision'],'promoted':result['promoted']},sort_keys=True))
PY
fi

find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' | sort -z | while IFS= read -r -d '' p; do sha256sum "$staging/$p" | sed "s#  $staging/#  #"; done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\n' "$(date -u +%FT%TZ)" >"$staging/AUDIT_COMPLETE"
chmod -R a-w "$staging"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\narchive=%s\nmanifest_sha256=%s\n' "$(date -u +%FT%TZ)" "$archive" "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')" >"$receipt"
chmod a-w "$receipt"
manifest_sha=$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')
audit_utc=$(date -u +%FT%TZ)
ssh -o BatchMode=yes "$host" "set -e; test -s '$remote/REMOTE_GENERATION_COMPLETE'; test -s '$remote/SERVER_RESTORED'; printf 'utc=%s\\narchive_manifest_sha256=%s\\n' '$audit_utc' '$manifest_sha' >'$remote/.LOCAL_AUDIT_COMPLETE.pending'; mv '$remote/.LOCAL_AUDIT_COMPLETE.pending' '$remote/LOCAL_AUDIT_COMPLETE'"
say 'generation gate scored, audited, and archived locally'
