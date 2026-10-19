"""Queue source-balanced full-size RLVR after the immutable initial curriculum."""
import json, random, subprocess, time
from pathlib import Path
ROOT=Path('/lambda/nfs/east-3/arc2026-drm/runs')
RUN=ROOT/'arc2_rlvr_harness_dense_r26_20260922'
PRIOR=ROOT/'arc2_rlvr_harness_dense_r25_20260922/work/campaign'
def read(p): return json.loads(p.read_text())
def write(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def prepare():
 data=ROOT/'arc2_rlvr_setup_20260917_r1/dataset_official_v1'
 tasks=read(data/'actor/train_challenges.json'); manifest=read(data/'MANIFEST.json')
 ev=set(read(RUN/'evaluation_ids.json')); forbidden=set(manifest['heldout_ids'])|set(manifest['splits']['development']['task_ids'])
 assert not set(tasks)&forbidden
 previous=read(PRIOR/'PLAN.json')
 campaigns=[Path(x) for x in previous['excluded_campaigns']]+[PRIOR]
 excluded=set(previous['excluded_task_ids'])
 # Reserve all possible remaining R25 admissions before freezing successor.
 excluded.update(previous['task_order'])
 for campaign in campaigns:
  for p in campaign.glob('group_*/GROUP.json'):
   tid=read(p).get('identity',{}).get('task_id')
   if tid: excluded.add(tid)
 def size(t):return sum(len(r) for pair in t['train']+t['test'] for k in ('input','output') for r in pair.get(k,[]))
 rng=random.Random(20260930); pools={}; bands={}
 for label,is_eval in [('evaluation',True),('training',False)]:
  ids=sorted((k for k in tasks if (k in ev)==is_eval and k not in excluded),key=lambda k:(size(tasks[k]),k))
  buckets=[ids[i*len(ids)//4:(i+1)*len(ids)//4] for i in range(4)]
  for i,b in enumerate(buckets):
   rng.shuffle(b)
   for k in b:bands[k]=i
  order=[]
  while any(buckets):
   for b in buckets:
    if b:order.append(b.pop())
  pools[label]=order
 assert min(map(len,pools.values()))>=40
 order=[k for pair in zip(pools['evaluation'][:40],pools['training'][:40]) for k in pair]
 assert len(set(order))==80 and not set(order)&forbidden
 receipt={'policy':'50 percent official evaluation, 50 percent official training; round-robin source-specific size quartiles','seed':20260930,'size_exclusions':None,'eligible_before_prior_exclusions':len(tasks),'available_by_source':{k:len(v) for k,v in pools.items()},'task_order':order,'rows':[{'task_id':k,'source':'evaluation' if k in ev else 'training','visible_cells':size(tasks[k]),'size_quartile':bands[k]} for k in order]}
 write(RUN/'CURRICULUM.json',receipt)
 return campaigns
if __name__=='__main__':
 campaigns=prepare()
 write(RUN/'STATUS.json',{'phase':'queued_after_initial_curriculum_checkpoint62','curriculum':'50:50 source balanced, all sizes','target_new_updates':12})
 while not (PRIOR/'TERMINAL').exists():
  if read(PRIOR/'STATUS.json').get('phase')=='failed':
   write(RUN/'STATUS.json',{'phase':'blocked_predecessor_failure'});raise RuntimeError('predecessor failed')
  time.sleep(15)
 checkpoint=PRIOR/'update_062'
 assert read(checkpoint/'RESULT.json')['status']=='PASS'
 (RUN/'work').mkdir(exist_ok=True)
 python=ROOT/'arc2_rlvr_setup_20260917_r1/venv-lego/bin/python'
 cmd=[str(python),'-u',str(RUN/'bundle/rlvr/run_rlvr_harness_continuation_20260920.py'),'--source',str(RUN/'bundle/harness'),'--output',str(RUN/'work/campaign'),'--updates','12','--max-groups','80','--seconds','600','--seed','20260930','--predecessor',str(PRIOR),'--initial-adapter',str(checkpoint/'policy_adapter'),'--initial-optimizer',str(checkpoint/'optimizer.pt'),'--initial-update','62','--curriculum-manifest',str(RUN/'CURRICULUM.json')]
 for p in campaigns:cmd+=['--exclude-campaign',str(p)]
 write(RUN/'COMMAND.json',cmd)
 raise SystemExit(subprocess.call(cmd))
