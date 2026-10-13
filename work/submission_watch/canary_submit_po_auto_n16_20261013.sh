#!/bin/bash
# 27B-only (no NVARC) n24 fp8 tier: push canary, wait, fetch, check, submit once as the 10-13 UTC-day entry.
# One instance only (systemd unit arc2-c9canary-*). Observe-only after submit; never resubmit on error.
cd /home/jcole75/arc2026; set -a; . ./.env >/dev/null 2>&1; set +a
P=/home/jcole75/arc2026/kernels/arc2_27b_only_po_auto_n16_20261013; K=/media/jcole75/8T/arc2026-runs/kernels/arc2_27b_only_po_auto_n16_20261013
REF=jcole75/arc2-27b-only-po-auto-n16-v030; mkdir -p $K
while true; do
  out=$(timeout 300 kaggle kernels push -p $P/push 2>&1 | grep -v Warning)
  echo "$(TZ=America/Chicago date +%m-%d' '%H:%M) push: $out"
  echo "$out" | grep -q "Maximum batch GPU session" || break
  sleep 300
done
echo "$out" | grep -qi "successfully\|version" || { echo "PUSH_FAILED"; exit 1; }
sleep 120
until s=$(timeout 60 kaggle kernels status $REF 2>&1); echo "$s" | grep -q "COMPLETE\|ERROR\|CANCEL"; do sleep 240; done
echo "$(TZ=America/Chicago date +%m-%d' '%H:%M) status: $s"
rm -rf $K/out; mkdir -p $K/out; timeout 900 kaggle kernels output $REF -p $K/out >/dev/null 2>&1
VERDICT=$(python3 - <<PY
import json,glob
K="$K/out"
try:
    a=json.load(open(glob.glob(K+"/**/INLINE_ACCEPTANCE.json",recursive=True)[0])); passed=bool(a.get("passed"))
    recs=[json.loads(l) for f in glob.glob(K+"/**/direct/records.jsonl",recursive=True) for l in open(f)]
    errs=sum(bool(r.get("error")) for r in recs); sub=glob.glob(K+"/**/submission.json",recursive=True)
    checks={c.get("name",i):c.get("passed") for i,c in enumerate(a.get("checks",[]))} if isinstance(a.get("checks"),list) else a.get("checks")
    print(("GO" if passed and recs and errs==0 and sub else "NOGO")+f" passed={passed} recs={len(recs)} errs={errs} sub={len(sub)} checks={json.dumps(checks)[:600]}")
except Exception as e: print("NOGO", repr(e)[:200])
PY
)
echo "$(TZ=America/Chicago date +%m-%d' '%H:%M) canary verdict: $VERDICT"
case "$VERDICT" in GO*)
  # submit as the 10-14 UTC-day entry (opens 19:00 CT 10-13); cancel by stopping the arc2-ficanary unit before then
  until [ $(date -u +%Y%m%d) -ge 20261014 ] && [ $(date -u +%H%M) -ge 0005 ]; do sleep 300; done
  V=$(timeout 60 kaggle kernels status $REF 2>&1 | grep -o "version [0-9]*" | grep -o "[0-9]*" | head -1); V=${V:-1}
  timeout 180 kaggle competitions submit -c arc-prize-2026-arc-agi-2 -k $REF -v $V -f submission.json -m "27B only (no NVARC), serving exactly as the 37.08 entry (auto KV dtype, no attention pin) with 16 streams (the only stream count proven on the hidden set: 37.08; 24 streams preempt and lose accuracy), host tier, tasks ordered by prompt tokens, chain, follow-up in slot 2" 2>&1 | grep -v Warning
  echo "$(TZ=America/Chicago date +%m-%d' '%H:%M) SUBMITTED 27b-only (kernel version $V)"; sleep 20
  timeout 90 kaggle competitions submissions -c arc-prize-2026-arc-agi-2 --csv 2>/dev/null | grep -v "^Warning" | sed -n 2p | cut -c1-60;;
esac
echo AUTO_N16_CANARY_SUBMIT_DONE
