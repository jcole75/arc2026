#!/usr/bin/env python3
"""Watch execution contracts, never use query correctness as a stop signal."""
import json,time,subprocess
from pathlib import Path
base=Path('/lambda/nfs/east-3/arc2026-drm/runs')
queue=base/'arc2_rlvr_harness_checkpoint_queue_holdout30_c15_fixed_20260921'
unit='arc-rlvr-holdout30-c15-fixed-20260921.service'
while True:
    rows=[]; violation=None
    for step in (12,19,34,48):
        root=base/f'arc2_rlvr_harness_checkpoint_{step}_holdout30_c15_1h_fixed_20260921'
        arm=root/f'checkpoint_{step}'
        try: records=json.loads((arm/'records.json').read_text()).get('records',[])
        except (OSError,ValueError): records=[]
        tasks={r['task_id']:r for r in records}
        # Early solver termination must lead to rescue when the source is a stub
        # and >60 seconds of the task budget remained. Timeouts and low scores
        # are not infrastructure failures.
        missing=[]
        for tid,r in tasks.items():
            if ('NotImplementedError' in str(r.get('error')) and not r.get('no_write_rescue_ran')
                and 0<float(r.get('seconds',0))<1100): missing.append(tid)
        rows.append({'step':step,'returned_tasks':len(tasks),
            'sources_written':sum(bool(r.get('source_written')) for r in tasks.values()),
            'rescue_tasks':sum(bool(r.get('no_write_rescue_ran')) for r in tasks.values()),
            'live_rescue_logs':len(list((arm/'scratch').glob('*/.sandbox/no_write_rescue.events.jsonl'))),
            'missing_rescue_contract':missing,'terminal':(root/'TERMINAL').exists()})
        if len(missing)>=2: violation=f'checkpoint {step}: rescue absent after early stub termination in {missing}'
    queue.mkdir(exist_ok=True)
    status={'updated_unix':time.time(),'arms':rows,'contract_violation':violation}
    (queue/'HEALTH.json').write_text(json.dumps(status,indent=2)+'\n')
    if violation:
        (queue/'CONTRACT_FAILURE.json').write_text(json.dumps(status,indent=2)+'\n')
        subprocess.run(['systemctl','--user','stop',unit],check=False)
        break
    active=subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0
    if not active: break
    time.sleep(30)
