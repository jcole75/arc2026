#!/usr/bin/env python3
"""Read-only, provenance-bound charts of accepted fresh RL and the R72 screen."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

REMOTE = r'''
import hashlib,json,time,statistics
from pathlib import Path
root=Path('/lambda/nfs/east-3/arc2026-drm/runs')
evidence={}
def read(p):
 b=p.read_bytes();evidence[str(p)]=hashlib.sha256(b).hexdigest();return json.loads(b)
def run(n):return root/f'arc2_fresh_rl_r{n}_20260924/work/acceptance'
review=root/'arc2_fresh_rl_eval_r72_20260924/POSTRUN_PAIR_REVIEW_20260924T214415Z.json'
read(review)
assert evidence[str(review)]=='ff2266e5bf9eeb98266fc3c2d5927e37bbae433abc1012e0ba82a6006dbd7bdc'
ledgers={n:read(run(n)/'UPDATES.json') for n in (70,71)}
one=read(run(63)/'RESULT.json');two=read(run(66)/'RESULT.json')
assert one['status']==two['status']=='PASS'
update_specs=[(1,63),(2,64),(3,70),(4,70),(5,71),(6,71),(7,71),(8,71)]
updates=[];used={}
for step,n in update_specs:
 p=run(n)/f'update_{step:03d}/RESULT.json';d=read(p)
 expected=(one['update_result_sha256'] if step==1 else two['plan']['update_result_sha256'] if step==2 else next(x['result_sha256'] for x in ledgers[n] if x['optimizer_updates']==step))
 assert evidence[str(p)]==expected and d['status']=='PASS' and d['optimizer_updates']==step and d['full_gradient_coverage'] is True
 g=Path(d['source_group']);used[str(g)]=step
 selected=d['backend_audit']['gradient_selection']
 assert selected['selected_tokens']==selected['rollout_tokens'] and selected['skipped_requests']==0
 updates.append(dict(step=step,run=n,source_group=str(g),group_sha256=d['group_sha256'],result_sha256=evidence[str(p)],gradient_norm=d['gradient_norm'],update_seconds=d['elapsed_seconds'],action_tokens=selected['selected_tokens'],mean_abs_logprob_drift=d['backend_audit']['mean_abs']))
groups=[]
for n in (63,64,66,67,70,71):
 paths=list(run(n).glob('group_*/GROUP.json'))
 if n in (63,66):paths.append(run(n)/'next_policy_group/GROUP.json')
 for p in paths:
  d=read(p);ep=d['episodes'];idx=(2 if n==63 else 4) if p.parent.name=='next_policy_group' else int(p.parent.name.split('_')[1])
  if str(p) in used:assert evidence[str(p)]==updates[used[str(p)]-1]['group_sha256']
  summaries=[dict(valid=x.get('valid',False),tokens=x.get('generated_tokens'),seconds=x.get('elapsed_seconds'),query_exact_fraction=x.get('query_exact_fraction'),training_perfect=(x.get('training_metrics') or {}).get('training_perfect',False),written=(x.get('training_metrics') or {}).get('source_written',False),reward=x.get('reward')) for x in ep]
  groups.append(dict(index=idx,run=n,label=f'{idx}'+('F' if n==64 and idx==4 else 'R' if n==66 else ''),task_id=d['identity']['task_id'],valid=d['valid'],valid_siblings=d['valid_siblings'],episodes=summaries,optimizer_step=used.get(str(p)),path=str(p),sha256=evidence[str(p)]))
groups.sort(key=lambda x:(x['index'],x['run']))
assert len(groups)==17 and len(updates)==8 and len(used)==8
compare=root/'arc2_fresh_rl_eval_r72_20260924/work/compare';arms={}
for name in ('base','trained'):
 folder=compare/name;score=read(folder/'SCORE.json');records=read(folder/'eval/records.json');command=read(folder/'eval/COMMAND.json')
 assert score['total_outputs']==50 and score['pending_outputs']==0
 bytask={x['task_id']:x for x in records['records']}
 assert len(bytask)==30 and len(records['records'])==50
 deadline=float(command[command.index('--deadline-seconds')+1]);buffer=float(command[command.index('--final-buffer-seconds')+1])
 # Frozen scheduler subtracts its final buffer and a 10s publication allowance
 # before recording the per-task remaining budget. This reconstructs dispatch
 # time, not first-correct discovery or exact host-score publication time.
 task_deadline=deadline-buffer-10
 rows=[]
 for task,rec in bytask.items():
  budget=rec['settings']['task_budget_seconds'];seconds=rec['seconds']
  matching=[r for r in score['rows'] if r['task_id']==task]
  rows.append(dict(task_id=task,seconds=seconds,budget_seconds=budget,dispatch_seconds=task_deadline-budget,finish_seconds=task_deadline-budget+seconds,top2=sum(r['top2'] for r in matching),query_count=len(matching),written=rec['source_written'],verified=rec['training_verified']))
 order=list(dict.fromkeys(r['task_id'] for r in score['rows']))
 rows.sort(key=lambda x:order.index(x['task_id']))
 assert all(x['dispatch_seconds']>=-0.01 and x['finish_seconds']<=records['metadata']['elapsed_seconds']+2 for x in rows)
 assert sum(x['top2'] for x in rows)==score['correct_top2']
 arms[name]=dict(rows=rows,score={k:score[k] for k in ('correct_top1','correct_top2','total_outputs','charged_seconds','correct_outputs_per_hour')},elapsed_seconds=records['metadata']['elapsed_seconds'],source=str(folder))
# Bind the timing reconstruction to the actual frozen scheduler implementation.
bundle=root/'arc2_fresh_rl_eval_r72_20260924/bundle'
schedulers=list(bundle.rglob('run_nvarc_opencode_fallback.py'));assert len(schedulers)==1
src=schedulers[0].read_bytes();evidence[str(schedulers[0])]=hashlib.sha256(src).hexdigest()
assert b'publication_allowance = 10.0' in src and b'started + args.deadline_seconds - max(0.0, args.final_buffer_seconds)' in src
print(json.dumps(dict(observed_unix=time.time(),updates=updates,groups=groups,arms=arms,evidence=evidence,review_sha256=evidence[str(review)],generation_requests=0,optimizer_operations=0)))
'''


def render(data, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
                         'axes.titleweight':'bold','axes.spines.top':False,
                         'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,
                         'figure.facecolor':'#f5f7fa','axes.facecolor':'white'})
    blue='#2466b1';green='#087f5b';orange='#ce6b18';red='#be3549'
    groups=data['groups'];updates=data['updates'];xs=np.arange(len(groups))
    def valid_values(g,key):
        return [e[key] for e in g['episodes'] if e['valid'] and e[key] is not None]
    def group_axis(ax):
        ax.set_xticks(xs,[g['label'] for g in groups]);ax.set_xlabel('Curriculum group (4F failed; 4R recovered)')
        for x,g in zip(xs,groups):
            if not g['valid']:ax.axvspan(x-.4,x+.4,color=red,alpha=.12)
    fig,axs=plt.subplots(2,3,figsize=(17,10))
    fig.suptitle('Fresh RL: all 17 generated groups and 8 accepted updates',x=.05,ha='left',fontsize=20,fontweight='bold')
    fig.text(.05,.93,'R63 → R64/R66 recovery → R67 bounded stop → R70 → R71  |  24 September 2026',fontsize=11)
    ax=axs[0,0]
    for key,label,c in [('query_exact_fraction','All query outputs exact',green),('training_perfect','Training pairs all exact',blue)]:
        vals=[100*sum(v==1 for v in valid_values(g,key))/len(valid_values(g,key)) if valid_values(g,key) else np.nan for g in groups]
        ax.plot(xs,vals,'o-' if c==green else 'x--',color=c,label=label,linewidth=2,alpha=.9)
    ax.set(title='Sibling success across every group',ylabel='% of valid siblings',ylim=(-4,106));ax.legend(fontsize=8,loc='upper right');group_axis(ax)
    ax=axs[0,1]
    for key,scale,title,ylabel in [('tokens',1000,'Captured action length','Thousands of action tokens / sibling')]:
        vals=[valid_values(g,key) for g in groups];lo=[min(v)/scale for v in vals];hi=[max(v)/scale for v in vals];med=[np.median(v)/scale for v in vals]
        ax.fill_between(xs,lo,hi,color=blue,alpha=.16,label='Min–max');ax.plot(xs,med,'o-',color=blue,label='Median');ax.set(title=title,ylabel=ylabel);ax.legend(fontsize=8);group_axis(ax)
    ax=axs[0,2];vals=[valid_values(g,'seconds') for g in groups]
    ax.fill_between(xs,[min(v)/60 for v in vals],[max(v)/60 for v in vals],color=orange,alpha=.16,label='Min–max')
    ax.plot(xs,[np.median(v)/60 for v in vals],'o-',color=orange,label='Median');ax.axhline(10,color='#555',ls=':',label='600s group allowance')
    ax.set(title='Sibling wall time',ylabel='Minutes / sibling');ax.legend(fontsize=8);group_axis(ax)
    ax=axs[1,0];vals=[valid_values(g,'reward') for g in groups];means=[np.mean(v) for v in vals]
    ax.vlines(xs,[min(v) for v in vals],[max(v) for v in vals],color=orange,lw=3);ax.scatter(xs,means,color=orange,s=28,label='Mean; whisker = min–max')
    for x,g in zip(xs,groups):
        if g['optimizer_step']:ax.annotate('u'+str(g['optimizer_step']),(x,max(vals[x])),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8,color=blue)
    ax.set(title='Host-verified reward, including skips',ylabel='Reward',ylim=(-.2,3.5));ax.legend(fontsize=8,loc='upper left');group_axis(ax)
    steps=[u['step'] for u in updates];ax=axs[1,1]
    ax.plot(steps,[u['gradient_norm'] for u in updates],'o-',color='#7a43aa',lw=2);ax.set(title='Optimizer gradient norm',xlabel='Accepted cumulative update',ylabel='Gradient norm',xticks=steps,ylim=(0,None))
    ax=axs[1,2]
    ax.bar(steps,[u['action_tokens']/1000 for u in updates],color=blue,alpha=.7,label='All captured actions differentiated')
    ax.set(title='Full-action update cost',xlabel='Accepted cumulative update',ylabel='Thousands of action tokens',xticks=steps)
    right=ax.twinx();right.plot(steps,[u['update_seconds']/60 for u in updates],'o-',color=orange,lw=2,label='Updater wall time');right.set_ylabel('Updater minutes',color=orange);right.grid(False)
    ax.yaxis.label.set_color(blue)
    fig.subplots_adjust(left=.06,right=.95,bottom=.12,top=.875,wspace=.34,hspace=.47)
    fig.text(.05,.046,'Training-pool diagnostics, not a fixed-task learning curve: task identity and difficulty change. All skips and the failed group are shown.\nUpdate-input groups are selected for usable reward contrast. 4F has only 3 valid siblings; other groups have 4. Action counts are captured policy actions, not total prompt tokens.',fontsize=9,color='#414b57')
    fig.savefig(output/'training.png',dpi=170)

    evalfig,axes=plt.subplots(2,2,figsize=(15,10))
    evalfig.suptitle('R72: eight-update RL versus fresh base',x=.065,ha='left',fontsize=20,fontweight='bold')
    evalfig.text(.065,.93,'One sequential seed · public development holdout30 · 30 tasks / 50 outputs · rolling queue with 15 concurrent tasks',fontsize=11)
    for name,label,c in [('base','Fresh base',blue),('trained','RL after 8 updates',orange)]:
        arm=data['arms'][name];rows=arm['rows'];ordered=sorted(rows,key=lambda r:r['finish_seconds'])
        times=[0]+[r['finish_seconds']/60 for r in ordered]+[arm['elapsed_seconds']/60]
        hits=[0]+list(np.cumsum([r['top2'] for r in ordered]));hits.append(hits[-1])
        axes[0,0].step(times,hits,where='post',color=c,lw=2.5,label=f'{label}: {hits[-1]}/50')
        count=[0]+list(np.cumsum([r['query_count'] for r in ordered]));count.append(count[-1])
        axes[0,1].step(times,count,where='post',color=c,lw=2.3,label=label)
        axes[1,0].plot(range(1,31),[r['budget_seconds']/60 for r in rows],'o-',color=c,label=label,ms=4)
    axes[0,0].set(title='Exact outputs when tasks finish',xlabel='Minutes after holdout dispatch (reconstructed)',ylabel='Exact top-2 outputs / 50',ylim=(0,14),xlim=(0,60));axes[0,0].legend()
    axes[0,1].set(title='Returned outputs over the same clock',xlabel='Minutes after holdout dispatch (reconstructed)',ylabel='Returned outputs / 50',ylim=(0,53),xlim=(0,60));axes[0,1].legend()
    axes[1,0].set(title='Time allowance at task dispatch',xlabel='Task position in the frozen queue',ylabel='Available minutes',xticks=[1,5,10,15,20,25,30],ylim=(0,60));axes[1,0].legend()
    axes[1,0].annotate('Last 4 tasks: only ~8s each\nin both arms',xy=(28,0.14),xytext=(15,22),arrowprops={'arrowstyle':'->','color':red},color=red,fontsize=10)
    base=data['arms']['base']['rows'];trained=data['arms']['trained']['rows'];assert [r['task_id'] for r in base]==[r['task_id'] for r in trained]
    ax=axes[1,1];ax.plot([0,60],[0,60],ls='--',color='#7e8793',lw=1,label='Same duration')
    for b,t in zip(base,trained):
        gain=t['top2']-b['top2'];c=green if gain>0 else red if gain<0 else '#7a8798'
        ax.scatter(b['seconds']/60,t['seconds']/60,c=c,s=35,alpha=.8)
        if b['task_id']=='dd6b8c4b':ax.annotate('dd6b8c4b: both 2/2',(b['seconds']/60,t['seconds']/60),xytext=(5,6),textcoords='offset points',fontsize=8)
    ax.scatter([],[],c=green,label='RL gained outputs');ax.scatter([],[],c=red,label='RL lost outputs');ax.scatter([],[],c='#7a8798',label='Same score')
    ax.set(title='Per-task duration and score difference',xlabel='Base task minutes',ylabel='Trained task minutes',xlim=(0,60),ylim=(0,60));ax.legend(fontsize=8,loc='lower right')
    evalfig.subplots_adjust(left=.075,right=.96,bottom=.14,top=.875,wspace=.24,hspace=.39)
    evalfig.text(.065,.045,'Timing is reconstructed from the frozen scheduler’s recorded remaining budgets and task durations; it is final-result arrival, not first-correct discovery.\nThese x-axes exclude startup, acceptance canaries and cleanup. Fully charged endpoints: base 12/50 in 59.64 min; RL 8/50 in 59.70 min.\nUnequal per-item time and changing queue occupancy confound a capability comparison. Token accounting for interrupted evaluation requests remains incomplete.',fontsize=9,color='#414b57')
    evalfig.savefig(output/'evaluation.png',dpi=170)
    with PdfPages(output/'fresh_rl_charts.pdf') as pdf:
        pdf.savefig(fig);pdf.savefig(evalfig)
    plt.close('all')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--collect',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    data_path=args.output/'chart_data.json'
    if args.collect:
        if data_path.exists():raise SystemExit('Use a new output directory for a new evidence snapshot.')
        result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','ubuntu@192.222.56.189','python3','-'],input=REMOTE,text=True,capture_output=True,check=True)
        data=json.loads(result.stdout);data_path.write_text(json.dumps(data,indent=2)+'\n')
    else:data=json.loads(data_path.read_text())
    render(data,args.output)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.iterdir() if p.is_file() and p.name!='SHA256SUMS.json'}
    (args.output/'SHA256SUMS.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'groups':len(data['groups']),'accepted_updates':len(data['updates']),'evaluation_tasks_per_arm':30,'generation_requests':0,'optimizer_operations':0}))


if __name__=='__main__':main()
