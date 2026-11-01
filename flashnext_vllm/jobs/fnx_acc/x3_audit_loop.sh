#!/bin/bash
# 10-31/11-01 (Son via Lattice): x3 holdout28 audit of the B300 async keep256 RL (gs://arc2026-fnx-cache/b300_async_20261101/runs/D0/rl/).
# Every 10 min: collect finished x3 box jobs (score -> .lattice-inbox/b300_async_x3_audit.md); every EVERY_H hours: submit the newest step.
# Same box config as x3h28-k256 / -b300K2-s2 (keep256_reap, skip-4, T 0.6, top_p 1.0, 64k, seed 20261030, h2h-A) + eos -3 (eos3 variants).
set -u
R=/home/jcole75/arc2026; W=/media/jcole75/8T/arc2026-runs/b300_async_20261101; IN=$R/.lattice-inbox/b300_async_x3_audit.md
export ARC2JOBS_URL=https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app; BJ="python3 $R/tools/arc2jobs/boxjobs.py"; J=$R/flashnext_vllm/jobs/fnx_acc/_job
KEYS=$W/keys.txt; DONE=$W/reported.txt; EVERY_H=${EVERY_H:-2}; touch $KEYS $DONE; mkdir -p $W
E="--env BUDGET_SECONDS=16200 --env FNX_ACC_ARMS=int8dense_fp8kv --env FNX_ACC_CAP=65536 --env FNX_ACC_CHALLENGES=eval120_challenges.json --env FNX_ACC_CONTEXT=98304 --env FNX_ACC_HARNESS=direct_arm_ens.py --env FNX_ACC_KEEP=256 --env FNX_ACC_LANES=48 --env FNX_ACC_MASK=keep256_reap.json --env FNX_ACC_SEED=20261030 --env FNX_ACC_SERVER_ENV={\"ARC2_FNX_SKIP_EXPERTS\":\"4\",\"ARC2_FNX_SKIP_MIN_ROWS\":\"8\"} --env FNX_ACC_STRIP=[\"--resume\"] --env FNX_ACC_TARGETS=h_targets_holdout28.json --env FNX_ACC_TP=1 --env FNX_ACC_UNEVEN=1 --env FNX_ACC_VARIANTS=h_variants_h2h_a_eos3.json --env FNX_ACC_WINDOW=14400 --env FNX_DP2_INDEXER=bf16 --env FNX_GCS_BUCKET=arc2026-fnx-cache"
ct() { TZ=America/Chicago date '+%F %H:%M'; }
[ -s $IN ] || printf '# B300 async keep256 RL: x3 holdout28 audit (box rtx6000x1, keep256_reap + skip-4, T 0.6 / top_p 1.0, 64k, seed 20261030, h2h-A, eos -3)\n\n| arm | job | submission_2att | score_x3 | first_two_grids | first_pass | 2.5M | 3M | 4M | 5M | 6M | tokens M | cap rate | finished (CT) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n' > $IN
collect() {
  while read -r key; do
    grep -qx "$key" $DONE && continue
    st=$($BJ status $key 2>/dev/null | head -1)
    case "$st" in *" done "*|*" failed "*|*" cancelled "*) ;; *) continue;; esac
    D=$W/x3/$key; mkdir -p $D; $BJ download --gunzip $key $D >/dev/null 2>&1
    f=$(ls $D/acc/*/direct/v_A/records.jsonl 2>/dev/null | head -1)
    if [ -z "$f" ]; then echo "| $key | $st | (no records) | | | | | | | | | | | $(ct) |" >> $IN; echo $key >> $DONE; continue; fi
    python3 - $f $R/data/arc-agi-2_evaluation_solutions.json $R/flashnext_vllm/jobs/fnx_acc/_job_h2h/h_targets_holdout28.json "$key" "$(ct)" >> $IN <<'PY'
import collections, json, sys
from pathlib import Path
rp, sp, tp, key, when = sys.argv[1:6]
sol, tg = json.load(open(sp)), [tuple(t) for t in json.load(open(tp))]
R = [json.loads(l) for l in open(rp) if l.strip()]
cum, slots, curve, bi, B = 0.0, collections.defaultdict(list), [], 0, [2.5, 3.0, 4.0, 5.0, 6.0]
two = lambda: sum(1 for k, g in slots.items() if sol[k[0]][k[1]] in g[:2])
for r in R:
    cum += (r.get("usage") or {}).get("completion_tokens", 0) / 1e6
    while bi < len(B) and cum > B[bi]:
        curve.append(two()); bi += 1
    k, g = (r["task"], r["test_index"]), r.get("grid")
    if g is not None and g not in slots[k]:
        slots[k].append(g)
while bi < len(B):
    curve.append(two()); bi += 1
by = collections.defaultdict(list)
for r in R:
    by[(r["task"], r["test_index"])].append(r)
first = anyc = 0
for k, rs in by.items():
    rs.sort(key=lambda r: (r["attempt"], r.get("chain_step", 0)))
    first += rs[0].get("grid") == sol[k[0]][k[1]]
    anyc += any(r.get("grid") == sol[k[0]][k[1]] for r in rs)
S = Path(rp).parent / "submission.json"; sub = None
if S.exists():
    X = json.load(open(S))
    sub = sum(1 for t, j in tg if t in X and j < len(X[t]) and sol[t][j] in (X[t][j].get("attempt_1"), X[t][j].get("attempt_2")))
cap = sum(r.get("finish") == "length" for r in R) / max(1, len(R))
arm = key.replace("x3h28-", "")
print(f"| {arm} | {key} | {sub} | {anyc} | {two()} | {first} | " + " | ".join(map(str, curve)) + f" | {cum:.2f} | {cap:.3f} | {when} |")
PY
    echo $key >> $DONE
  done < $KEYS
}
submit_newest() {   # submit_newest [STEP]: that step, or the newest in GCS
  TOK=$(gcloud auth print-access-token --impersonate-service-account=fnx-cache-rw@arc-challenge-research-409722.iam.gserviceaccount.com 2>/dev/null) || return
  s=${1:-}; [ -n "$s" ] || s=$(curl -s -H "Authorization: Bearer $TOK" "https://storage.googleapis.com/storage/v1/b/arc2026-fnx-cache/o?prefix=b300_async_20261101/runs/D0/rl/adapter_step&fields=items(name)" \
      | python3 -c "import json,sys,re; it=json.load(sys.stdin).get('items',[]); s=sorted({int(re.search(r'step(\d+)/adapter.safetensors',i['name']).group(1)) for i in it if i['name'].endswith('adapter.safetensors')}); print(s[-1] if s else '')")
  [ -n "$s" ] || return; key=x3h28-b300async-s$s-eos3; grep -qx $key $KEYS && return
  U=$W/judge_up_s$s/s$s; mkdir -p $U
  for f in adapter.json adapter.safetensors; do o=$(python3 -c "import urllib.parse;print(urllib.parse.quote('b300_async_20261101/runs/D0/rl/adapter_step$s/$f', safe=''))")
    curl -s -f -H "Authorization: Bearer $TOK" -o $U/$f "https://storage.googleapis.com/storage/v1/b/arc2026-fnx-cache/o/$o?alt=media" || return; done
  M=$($BJ upload-dir $W/judge_up_s$s 2>&1 | grep -o "upload id u[0-9a-f]*" | tail -1 | cut -d" " -f3); [ -n "$M" ] || return
  $BJ submit-box --client-key $key --dir $J --entry run.sh --hours 5.5 --network --machine rtx6000x1 --prefer-us $E \
    --env FNX_ACC_DENSE_OVERLAY=/kaggle/input/rl/s$s --mount rl=$M --note "B300 async keep256 RL D0 step $s x3h28, skip-4, eos -3" >> $W/submits.txt 2>&1 \
    && echo $key >> $KEYS && echo "$(ct) submitted $key" >> $W/loop.txt
}
last=$(date +%s)
for s_ in ${STEPS_ONCE:-}; do submit_newest $s_; done   # STEPS_ONCE="31 24" (11-01: Keith's node pre-empted at step 31); EVERY_H=0 then stops new submissions
while true; do
  collect
  [ "$EVERY_H" != 0 ] && [ $(( $(date +%s) - last )) -ge $(( EVERY_H * 3600 )) ] && { submit_newest; last=$(date +%s); }
  [ -f $W/STOP ] && break
  sleep 600
done
