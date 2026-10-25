#!/bin/bash
# ARC-2 harness variants on the GH200's fastest Flash-Next stack (10-25, Jack: "we want the highest speed settings"):
# ARC-3's Pennyroyal SGLang serve-only container (serve_only.sh: 37.5 % non-uniform prune + int3 L6-23/40-43, fp8 KV,
# NEXTN-3, FR-Spec off, exact acceptance, 18 running requests, 98,304 context, port 18090, model "flashnext").
# Absolute accuracy differs from the entry's stack; variants are compared only with the control on this same server.
# Runs every variant in variants_gh.json (plus a control first) on panel_v60 concurrently, then stops the server.
# Start (tmux, as ubuntu): bash q72_hv_sglang.sh ; stop the server alone: bash $P/serve_only.sh --stop
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; A=/lambda/nfs/east-3/arc2026-drm; R=/home/ubuntu/arc2026-staged/hv_20261025
P=/home/ubuntu/arc3-staged/pennyroyal-gh200; LOG=$P/runs/serve-only-arc2/stdout.log
NAME=flashnext_pennyroyal_harness_variants_gh200_20261025; OUT=$A/runs/$NAME; mkdir -p $OUT; PORT=18090
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
( cd $P && bash serve_only.sh ) > $OUT/serve_only.out 2>&1 &
T0=$(date +%s); until grep -q SERVE_ONLY_READY $LOG 2>/dev/null && curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null; do sleep 15
  if [ $(( $(date +%s) - T0 )) -gt 2400 ]; then echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED
    ( cd $P && bash serve_only.sh --stop ); exit 1; fi; done
HARD=$(( $(date +%s) + ${HV_HOURS:-7} * 3600 ))
python3 - "$R/variants_gh.json" > $OUT/variants.tsv <<'PY'
import json, sys
print("C0_control\t[]")
for v in json.load(open(sys.argv[1])):
    print(v["name"] + "\t" + json.dumps(v["args"]))
PY
PIDS=()
while IFS=$'\t' read -r VNAME VARGS; do
  [ -f $OUT/v_$VNAME/DONE ] && continue
  mapfile -t EXTRA < <(python3 -c "import json,sys;[print(a) for a in json.loads(sys.argv[1])]" "$VARGS")
  case "$VARGS" in *--augment*|*--color-perm*|*--two-answers*|*--joint-tests*|*--rule-transfer*|*--hint-file*|*--repair-on-eos*) RESUME=();;
    *) RESUME=(--resume);; esac
  ( python3 $R/direct_arm.py --challenges $R/arc-agi-2_evaluation_challenges.json --targets $R/panel_v60.json \
      --out $OUT/v_$VNAME --base-url http://127.0.0.1:$PORT --model flashnext --effort xhigh --max-tokens 65536 \
      --attempts 1 --concurrency 6 --chain-tests --context-tokens 98304 --seed-base 20261031 \
      --template $R/arcprize_system_prompt.txt "${RESUME[@]}" --save-traces "${EXTRA[@]}" && touch $OUT/v_$VNAME/DONE ) \
      > $OUT/v_$VNAME.log 2>&1 &
  PIDS+=($!)
done < $OUT/variants.tsv
# all variants share the 18 server slots (6 client lanes each x 4 variants = 24 requests; the server queues the rest)
while :; do
  alive=0; for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
  [ $alive = 0 ] && break
  claimed && { kill "${PIDS[@]}" 2>/dev/null; echo "stopped for ARC-3 claim" >> $OUT/stop.log; break; }
  [ $(date +%s) -ge $HARD ] && { kill "${PIDS[@]}" 2>/dev/null; echo "stopped at the wall cap" >> $OUT/stop.log; break; }
  sleep 30; done
( cd $P && bash serve_only.sh --stop ) >> $OUT/serve_only.out 2>&1
