#!/bin/bash
# Resume the null-LoRA half-panel test after ARC-3's overnight GH200 jobs (they end by 07:30 CT 10-13 and release the
# lock). Waits until 07:30 CT 10-13 or an earlier ARC-3 FINISH line for self-play round 5, then lets the main script
# wait for a free GPU and the lock. Remaining targets = the 86 half-panel outputs minus those with a finished record.
set -u
A=/lambda/nfs/east-3/arc2026-drm; L=$A/models/null_lora_r16_from_c1f; R=$A/runs/null_lora_r16_halfpanel86_eval120_gh200_20261012
SCHED=/home/ubuntu/GH200_SCHEDULE.md; T=$(TZ=America/Chicago date -d "2026-10-13 07:30" +%s)
until [ $(date +%s) -ge $T ] || grep -qi "ARC-3: FINISH.*self-play.*round 5\|ARC-3: FINISH.*round5\|ARC-3: FINISH.*selfplay-pool-r5" $SCHED; do sleep 120; done
python3 - <<PY
import json,glob
done=set()
for f in glob.glob("$R/part_*/records.jsonl"):
    for l in open(f):
        r=json.loads(l)
        if r.get("finish") in ("stop","length") and not r.get("error"): done.add((r["task"],r["test_index"]))
tg=[t for t in json.load(open("$L/half_panel_targets.json")) if tuple(t) not in done]
json.dump(tg,open("$L/remaining_targets.json","w")); print("remaining",len(tg))
PY
exec bash /home/ubuntu/arc2026-staged/memhole/scripts/null_lora_halfpanel_gh200_20261012.sh 17:30 $L/remaining_targets.json
