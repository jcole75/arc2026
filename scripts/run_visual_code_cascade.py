#!/usr/bin/env python3
"""Frozen training-verifier routing from visual induction to seeded OpenCode."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from run_arc_visual_pseudocode_pair import save
p=argparse.ArgumentParser()
for k in ('challenges','output'):p.add_argument('--'+k,type=Path,required=True)
for k in ('base-url','model-id'):p.add_argument('--'+k,required=True)
p.add_argument('--started-unix',type=float,required=True);p.add_argument('--budget',type=float,default=1380)
p.add_argument('--concurrency',type=int,default=15);p.add_argument('--seed',type=int,default=20260910);p.add_argument('--stream-stages',action='store_true')
a=p.parse_args();a.output.mkdir();scripts=Path(__file__).resolve().parent
tasks=json.loads(a.challenges.read_text());assert all(set(q)=={'input'} for t in tasks.values() for q in t['test'])
command=[sys.executable,str(scripts/'run_arc_visual_pseudocode_pair.py'),'--challenges',str(a.challenges),'--output',str(a.output/'visual'),'--base-url',a.base_url,'--model-id',a.model_id,'--started-unix',str(a.started_unix),'--budget','800','--concurrency',str(a.concurrency),'--seed',str(a.seed),'--visual','--cell-size','32','--separate-boards','--stream-stages']
save(a.output/'visual-command.json',command)
proc=subprocess.Popen(command)
while proc.poll() is None:
 path=a.output/'visual/records.json'
 if path.exists():save(a.output/'records.json',json.loads(path.read_text()))
 time.sleep(1)
if proc.returncode:raise RuntimeError(f'Visual phase exited {proc.returncode}')
original=json.loads((a.output/'visual/records.json').read_text())['records'];assert {r['task_id'] for r in original}==set(tasks)
selected=[r['task_id'] for r in original if not r.get('training_ok')]
save(a.output/'routing.json',{'selected':selected,'criterion':'training verifier only','remaining_seconds':a.started_unix+a.budget-time.time()})
merged={r['task_id']:r for r in original}
save(a.output/'records.json',{'records':list(merged.values())})
remaining=int(a.started_unix+a.budget-time.time()-10)
if selected and remaining>60:
 save(a.output/'residual-challenges.json',{t:tasks[t] for t in selected})
 save(a.output/'initial_sources.json',{r['task_id']:r['source'] for r in original if r['task_id'] in selected and r.get('source')})
 save(a.output/'empty.json',{})
 out=a.output/'executable';out.mkdir()
 command=['bash',str(scripts/'run_opencode_reserved_delivery.sh'),'--challenges',str(a.output/'residual-challenges.json'),'--nvarc-submission',str(a.output/'empty.json'),'--output',str(out/'submission.json'),'--records-output',str(out/'records.json'),'--scratch-root',str(out/'scratch'),'--base-url',a.base_url,'--model-id',a.model_id,'--concurrency',str(a.concurrency),'--stage-timeout',str(remaining-30),'--code-delivery-reserve-seconds','0','--initial-solver-sources',str(a.output/'initial_sources.json'),'--deadline-seconds',str(remaining),'--final-buffer-seconds','30','--opencode-bin','/home/ubuntu/.opencode/bin/opencode','--bwrap-bin','/usr/bin/bwrap','--opencode-sandbox','--sandbox-network-mode','isolated']
 save(a.output/'executable-command.json',command)
 env=dict(os.environ,PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'],ARC_OPENCODE_SAMPLING_SEED=str(a.seed+1))
 proc=subprocess.Popen(['timeout','--kill-after=20',str(remaining),*command],env=env)
 def merge():
  if not (out/'records.json').exists():return
  groups={}
  for r in json.loads((out/'records.json').read_text())['records']:groups.setdefault(r['task_id'],[]).append(r)
  for tid,rs in groups.items():
   old=next(r for r in original if r['task_id']==tid);candidate=dict(old)
   # Retain old candidate unless the executable program passes all training pairs.
   if rs[0].get('training_ok_final'):
    candidate.update(training_ok=True,source=rs[0].get('solver_source_final'),error=None,candidates=[next((r.get('attempt_1') for r in rs if r['test_index']==i),None) for i in range(len(tasks[tid]['test']))])
   candidate['executable_records']=rs;candidate['seconds']=old['seconds']+max(r.get('seconds',0) for r in rs)
   merged[tid]=candidate
  save(a.output/'records.json',{'records':list(merged.values())})
 while proc.poll() is None:merge();time.sleep(1)
 merge();save(a.output/'executable-exit.json',{'returncode':proc.returncode})
save(a.output/'CLOCK.json',{'startup_inclusive_seconds':time.time()-a.started_unix})
