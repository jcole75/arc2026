#!/usr/bin/env python3
"""Host-only C14 grader: capped exact match, paired task bootstrap and telemetry.

This script is never transferred to the rented host. Missing/unfinished outputs
count as misses in full-panel scores; covered-output diagnostics are separate.
Reference predictions above 102400 completion tokens are excluded. No grading
result changes the frozen workload or B's backend/seed.
"""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
from zoneinfo import ZoneInfo

BASE=Path(__file__).resolve().parents[1]
REFERENCE=Path('/media/jcole75/8T/arc2026-runs/opsd_c1f_h100_20261012/h100_run/reference_arm_e')
CAP=102400
COUNTERS=('vllm:generation_tokens_total','vllm:num_preemptions_total',
          'vllm:spec_decode_num_draft_tokens_total','vllm:spec_decode_num_accepted_tokens_total')


def read_rows(path):
    if not path.exists():return []
    result=[]
    for line in path.read_text().splitlines():
        try:result.append(json.loads(line))
        except ValueError:pass
    return result


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    temporary.replace(path)


def quantile(values,q):
    if not values:return None
    values=sorted(values);i=(len(values)-1)*q;lower=int(i);fraction=i-lower
    return values[lower]*(1-fraction)+values[min(lower+1,len(values)-1)]*fraction


def distribution(values):
    if not values:return {'count':0}
    return {'count':len(values),'min':min(values),'mean':statistics.mean(values),
            'p25':quantile(values,.25),'median':quantile(values,.5),
            'p75':quantile(values,.75),'p90':quantile(values,.9),'p95':quantile(values,.95),'max':max(values)}


def outcome(records,submission,solutions):
    indexed={}
    duplicates=[]
    for r in records:
        if not isinstance(r.get('test_index'),int) or r.get('skipped'):continue
        identity=(r.get('task'),r['test_index'],r.get('attempt'))
        if identity in indexed:duplicates.append(identity)
        indexed[identity]=r
    result=[]
    for task,truths in solutions.items():
        for j,truth in enumerate(truths):
            flags=[];valid=[]
            for attempt in (1,2):
                record=indexed.get((task,j,attempt))
                usage=(record or {}).get('usage') or {}
                tokens=usage.get('completion_tokens')
                eligible=(record is not None and record.get('parsed') is True and not record.get('error')
                          and isinstance(tokens,(int,float)) and tokens<=CAP)
                grid=(record or {}).get('grid')
                if grid is None:
                    subrows=submission.get(task,[])
                    grid=subrows[j].get(f'attempt_{attempt}') if j<len(subrows) else None
                flags.append(eligible and grid==truth)
                valid.append(eligible)
            r=indexed.get((task,j,1))
            result.append({'task':task,'test_index':j,'top1':flags[0],'top2':any(flags),
                           'first_record':r is not None,'first_valid':valid[0],
                           'first_completion_tokens':((r or {}).get('usage') or {}).get('completion_tokens')})
    lengths=[(r.get('usage') or {}).get('completion_tokens') for r in records]
    lengths=[x for x in lengths if isinstance(x,(int,float))]
    first_lengths=[(r.get('usage') or {}).get('completion_tokens') for r in records if r.get('attempt')==1]
    first_lengths=[x for x in first_lengths if isinstance(x,(int,float))]
    summary={'records':len(records),'expected_outputs':len(result),
             'first_records':sum(r['first_record'] for r in result),
             'uncompleted_outputs':sum(not r['first_record'] for r in result),
             'first_valid_grids_within_cap':sum(r['first_valid'] for r in result),
             'top1':sum(r['top1'] for r in result),'top2':sum(r['top2'] for r in result),
             'all_usage_completion_tokens':sum(lengths),'first_usage_completion_tokens':sum(first_lengths),
             'lengths_all':distribution(lengths),'lengths_first':distribution(first_lengths),
             'length_bins_first':{label:sum(lo<=x<hi for x in first_lengths)
                                 for label,lo,hi in (('<32k',0,32768),('32k-64k',32768,65536),('64k-80k',65536,81920),('80k-100k',81920,CAP),('>=100k',CAP,math.inf))},
             'finish_counts':dict(Counter(str(r.get('finish')) for r in records)),
             'errors':sum(bool(r.get('error')) for r in records),
             'parse_failures_first':sum(not r.get('parsed') and not r.get('error') and not r.get('skipped') for r in records if r.get('attempt')==1),
             'over_cap_records':sum(x>CAP for x in lengths),
             'unknown_token_usage_records':sum(not isinstance((r.get('usage') or {}).get('completion_tokens'),(int,float)) for r in records),
             'duplicate_record_identities':duplicates}
    return result,summary


def paired(a,b,column='top1',covered=False):
    base={(r['task'],r['test_index']):r for r in b}
    groups={}
    for r in a:
        if covered and not r['first_record']:continue
        other=base[(r['task'],r['test_index'])]
        groups.setdefault(r['task'],[]).append(int(r[column])-int(other[column]))
    clusters=[(sum(v),len(v)) for v in groups.values()]
    if not clusters:return {'outputs':0,'tasks':0}
    total=sum(x[1] for x in clusters);delta=sum(x[0] for x in clusters)
    rng=random.Random(20261013);boot=[]
    n=len(clusters)
    for _ in range(20000):
        sample=[clusters[rng.randrange(n)] for _ in range(n)]
        boot.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
    wins=sum(r[column] and not base[(r['task'],r['test_index'])][column] for r in a if not covered or r['first_record'])
    losses=sum(not r[column] and base[(r['task'],r['test_index'])][column] for r in a if not covered or r['first_record'])
    return {'tasks':n,'outputs':total,'wins':wins,'losses':losses,'delta_solves':delta,
            'delta_percentage_points':100*delta/total,
            'task_bootstrap_95_ci_percentage_points':[100*quantile(boot,.025),100*quantile(boot,.975)],
            'bootstrap_samples':20000,'bootstrap_seed':20261013,'covered_outputs_only':covered}


def telemetry(directory):
    all_rows=read_rows(directory/'metrics.jsonl')
    samples=[r for r in all_rows if 'counters_and_counts' in r]
    result={'samples':len(samples),'metric_errors':len(all_rows)-len(samples),
            'counter_resets':[],'zero_acceptance_spans':[],'half_hour_windows':[]}
    if len(samples)<2:return result
    first,last=samples[0],samples[-1]
    def counter(r,k):return r['counters_and_counts'].get(k,0)
    duration=last['unix']-first['unix']
    result['sampled_seconds']=duration
    result['generation_tokens']=counter(last,COUNTERS[0])-counter(first,COUNTERS[0])
    result['aggregate_tok_s']=result['generation_tokens']/duration if duration else None
    result['preemptions']=counter(last,COUNTERS[1])-counter(first,COUNTERS[1])
    draft=counter(last,COUNTERS[2])-counter(first,COUNTERS[2])
    accept=counter(last,COUNTERS[3])-counter(first,COUNTERS[3])
    result['draft_tokens']=draft;result['accepted_tokens']=accept
    result['acceptance']=accept/draft if draft>0 else None
    positions={}
    for label,value in last.get('accepted_per_position',{}).items():
        match=re.search(r'position="([^"]+)"',label)
        position=match.group(1) if match else label
        positions[position]=positions.get(position,0)+value-first.get('accepted_per_position',{}).get(label,0)
    # Each K=2 proposal contributes two draft tokens; per-position rates
    # divide the number of proposals, not total draft tokens.
    proposals=counter(last,'vllm:spec_decode_num_drafts_total')-counter(first,'vllm:spec_decode_num_drafts_total')
    result['acceptance_per_position']={k:v/proposals if proposals>0 else None for k,v in positions.items()}
    current=None
    for a,b in zip(samples,samples[1:]):
        for key in COUNTERS:
            if counter(b,key)<counter(a,key):result['counter_resets'].append({'key':key,'elapsed_seconds':b['elapsed_seconds']})
        d=counter(b,COUNTERS[2])-counter(a,COUNTERS[2]);ac=counter(b,COUNTERS[3])-counter(a,COUNTERS[3])
        if d>0 and ac==0:
            if current is None:current={'start_seconds':a['elapsed_seconds'],'draft_tokens':0}
            current.update(end_seconds=b['elapsed_seconds'],draft_tokens=current['draft_tokens']+d)
        elif current is not None:
            result['zero_acceptance_spans'].append(current);current=None
    if current:result['zero_acceptance_spans'].append(current)
    horizon=last['elapsed_seconds']
    for lo in range(0,int(horizon)+1,1800):
        hi=min(lo+1800,horizon)
        a=min(samples,key=lambda r:abs(r['elapsed_seconds']-lo))
        b=min(samples,key=lambda r:abs(r['elapsed_seconds']-hi))
        seconds=b['unix']-a['unix']
        if seconds<=0:continue
        selected=[r for r in samples if a['unix']<=r['unix']<=b['unix']]
        gen=counter(b,COUNTERS[0])-counter(a,COUNTERS[0])
        d=counter(b,COUNTERS[2])-counter(a,COUNTERS[2]);ac=counter(b,COUNTERS[3])-counter(a,COUNTERS[3])
        running=[counter(r,'vllm:num_requests_running') for r in selected]
        waiting=[counter(r,'vllm:num_requests_waiting') for r in selected]
        kv=[g['value'] for r in selected for values in r.get('kv_per_engine',{}).values() for g in values]
        result['half_hour_windows'].append({'nominal_minutes':[lo/60,hi/60],
            'sample_minutes':[a['elapsed_seconds']/60,b['elapsed_seconds']/60],
            'seconds':seconds,'generated_tokens':gen,'tok_s':gen/seconds,
            'preemptions':counter(b,COUNTERS[1])-counter(a,COUNTERS[1]),
            'acceptance':ac/d if d>0 else None,'running_mean':statistics.mean(running),
            'running_min':min(running),'running_max':max(running),'waiting_mean':statistics.mean(waiting),
            'kv_mean_percent':100*statistics.mean(kv) if kv else None,
            'kv_max_percent':100*max(kv) if kv else None})
    # Screen large sustained drops only while at least 12 requests are running.
    active=[w for w in result['half_hour_windows'] if w['running_mean']>=12 and w['seconds']>=1200]
    baseline=statistics.median(w['tok_s'] for w in active[:3]) if active else None
    result['initial_active_tok_s']=baseline
    result['collapse_windows']=[w for w in active[3:] if baseline and w['tok_s']<.5*baseline]
    return result


def repetitions(directory):
    # Lexical screens are diagnostics, not proof of a token/kernel defect.
    flagged=[];count=0
    for path in directory.glob('pass_*/traces/*.json.gz'):
        try:
            with gzip.open(path,'rt') as f:r=json.load(f)
            text=(r.get('reasoning') or '')+'\n'+(r.get('content') or '')
            tokens=re.findall(r'\w+|[^\w\s]',text[-60000:])[-8192:]
            count+=1
            if len(tokens)<2048:continue
            grams=Counter(tuple(tokens[i:i+8]) for i in range(len(tokens)-7))
            best=max(grams.values(),default=0)
            same=maximum=1
            for a,b in zip(tokens,tokens[1:]):
                same=same+1 if a==b else 1;maximum=max(maximum,same)
            fraction=best*8/len(tokens)
            if maximum>=64 or fraction>=.25:
                flagged.append({'trace':str(path.relative_to(directory)),'tail_lexical_units':len(tokens),
                                'longest_same_unit_run':maximum,'most_common_8gram_fraction':fraction,
                                'finish':r.get('finish')})
        except (OSError,ValueError) as e:flagged.append({'trace':str(path),'error':type(e).__name__})
    return {'traces_scanned':count,'method':'tail lexical 8gram/run screen; does not claim tokenizer-level repetition',
            'flags':flagged}


def ct(unix):
    return datetime.fromtimestamp(unix,ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M:%S CT') if unix else 'unavailable'


def analyze(root):
    solutions=json.loads((BASE/'data/arc-agi-2_evaluation_solutions.json').read_text())
    refrecords=read_rows(REFERENCE/'records.jsonl')
    refsub=json.loads((REFERENCE/'submission.json').read_text())
    refrows,refstats=outcome(refrecords,refsub,solutions)
    result={'graded_at_ct':ct(datetime.now().timestamp()),'grader_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reference':refstats,
            'reference_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in REFERENCE.iterdir() if p.is_file()},
            'solutions_sha256':hashlib.sha256((BASE/'data/arc-agi-2_evaluation_solutions.json').read_bytes()).hexdigest(),
            'arms':{},'verdict_policy':'A requires full 11.3h or both passes, no engine/metric/active acceptance failure, no sustained active throughput collapse, and covered first-answer paired CI lower bound >= -10pp. B cannot clear the requested 11.3h full-length gate within its 9h budget; remains DO NOT SHIP even if no reproduction.'}
    for directory in sorted((root/'evidence/runs').glob('*')):
        if not directory.is_dir() or not (directory/'status.json').exists():continue
        status=json.loads((directory/'status.json').read_text())
        passes={}
        for p in sorted(directory.glob('pass_*')):
            records=read_rows(p/'records.jsonl')
            sub=json.loads((p/'submission.json').read_text()) if (p/'submission.json').exists() else {}
            outs,stats=outcome(records,sub,solutions)
            stats['paired_vs_reference_top1']=paired(outs,refrows)
            stats['paired_vs_reference_top2']=paired(outs,refrows,'top2')
            stats['paired_vs_reference_covered_top1']=paired(outs,refrows,covered=True)
            save(root/'scores'/f'{directory.name}_{p.name}_output_scores.json',outs)
            passes[p.name]=stats
        tm=telemetry(directory);rep=repetitions(directory)
        failures=[]
        if status['status'] in ('failed','externally_stopped','starting','running'):failures.append(f"terminal status {status['status']}")
        active_fatal=[x for x in status.get('fatal_events',[]) if x.get('unix',0)<=status.get('finished_unix',math.inf)]
        if active_fatal:failures.append('fatal server signature during generation')
        if tm['counter_resets']:failures.append('metrics counter resets')
        if tm['zero_acceptance_spans']:failures.append('active zero-acceptance span')
        if len(tm.get('collapse_windows',[]))>=2:failures.append('at least two active half-hour windows below half initial rate')
        first=passes.get('pass_20261013')
        if not first or first['first_records']<60:failures.append('insufficient completed first-answer accuracy sample')
        if first:
            ci=first['paired_vs_reference_covered_top1'].get('task_bootstrap_95_ci_percentage_points')
            if ci and ci[0]<-10:failures.append('covered first-answer accuracy CI does not exclude a loss exceeding 10pp')
        elapsed=status.get('generation_seconds',0)
        if directory.name=='A_flashinfer' and elapsed<40680-30 and status['status']!='completed_both_passes':
            failures.append('full-length or both-pass validation not achieved')
        if directory.name=='B_triton_fp8':failures.append('9h reproduction arm does not clear 11.3h shipment gate')
        result['arms'][directory.name]={'status':status,'passes':passes,'telemetry':tm,'repetition_screen':rep,
                                      'verdict':'DO NOT SHIP' if failures else 'SHIP','verdict_reasons':failures}
    if 'B_triton_fp8' not in result['arms']:
        result['arms']['B_triton_fp8']={'verdict':'DO NOT SHIP','verdict_reasons':['not run; no C14 validation'],
                                      'passes':{},'telemetry':{'half_hour_windows':[]}}
    for name,arm in result['arms'].items():
        if 'A_flashinfer' in result['arms'] and name=='B_triton_fp8':
            a_path=root/'scores/A_flashinfer_pass_20261013_output_scores.json'
            b_path=root/'scores/B_triton_fp8_pass_20261013_output_scores.json'
            if a_path.exists() and b_path.exists():
                arm['paired_vs_A_top1']=paired(json.loads(b_path.read_text()),json.loads(a_path.read_text()))
    if (root/'ALARM_STOP.json').exists():
        result['alarm_stop']=json.loads((root/'ALARM_STOP.json').read_text())
    if 'B_triton_fp8' in result['arms']:
        b=result['arms']['B_triton_fp8'];bs=b.get('status',{})
        if not bs:
            b['reproduction_status']='not run'
        elif len(b.get('telemetry',{}).get('collapse_windows',[]))>=2:
            b['reproduction_status']='local sustained active throughput loss observed; connection to hidden failure remains unverified'
        elif result.get('alarm_stop'):
            b['reproduction_status']='inconclusive: external stop for A gate or remaining budget'
        elif bs.get('status')=='failed':
            b['reproduction_status']='local serving/client failure observed; connection to hidden failure remains unverified'
        else:
            first_b=b.get('passes',{}).get('pass_20261013',{})
            ci=first_b.get('paired_vs_reference_covered_top1',{}).get('task_bootstrap_95_ci_percentage_points')
            if ci and ci[1]<-10:
                b['reproduction_status']='local accuracy loss exceeding 10pp supported by task-bootstrap CI; connection to hidden failure remains unverified'
            else:
                b['reproduction_status']='failure not reproduced within completed workload/clock'
    if (root/'STOP_QUESTION.json').exists():result['stop_question']=json.loads((root/'STOP_QUESTION.json').read_text())
    if (root/'state/billing_settlement_status.json').exists():
        result['billing_settlement_status']=json.loads((root/'state/billing_settlement_status.json').read_text())
    account=root/'state/closeout.json'
    if account.exists():result['cost_closeout']=json.loads(account.read_text())
    finished=root/'state/finished.json'
    if finished.exists():result['destruction']=json.loads(finished.read_text())
    return result


def plot_throughput(root,result):
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
    except ImportError:
        return {'status':'matplotlib unavailable; raw JSON and report tables retained'}
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
    plotted=False
    for name,arm in result['arms'].items():
        windows=arm['telemetry'].get('half_hour_windows',[])
        if not windows:continue
        x=[sum(w['sample_minutes'])/120 for w in windows]
        y=[w['tok_s'] for w in windows]
        ax.plot(x,y,marker='o',markersize=3,label=name)
        plotted=True
    ax.set(xlabel='Hours since each server became ready',ylabel='Generated tokens / second',
           title='C14: throughput in approximately 30-minute counter windows')
    ax.set_ylim(bottom=0);ax.grid(alpha=.25)
    if plotted:ax.legend()
    paths=[]
    for suffix in ('png','svg'):
        path=root/'scores'/f'throughput_30min.{suffix}'
        fig.savefig(path,dpi=180);paths.append(str(path))
    plt.close(fig)
    return {'status':'saved','paths':paths}


def render_report(report,result):
    s=report.read_text();marker='\n## C14 terminal results\n'
    s=s.split(marker)[0]
    s=s.replace('Status: **prepared; rental pending**. Neither configuration has a shipping verdict yet.',
                'Status: **terminal evidence graded locally; contract cleanup recorded below**.')
    s=s.replace('Status: **Run A is running; long-run verdicts are pending**.',
                'Status: **terminal evidence graded locally; contract cleanup recorded below**.')
    text=[marker,f"Host grading: **{result['graded_at_ct']}**. All exact scores exclude predictions requiring more than **102400 completion tokens**. Missing/unfinished outputs count as misses in full-panel scores.\n",
          f"Frozen arm-(e) reference: **{result['reference']['top1']}/172** capped top-1; **{result['reference']['over_cap_records']}** over-cap records excluded; **{result['reference']['unknown_token_usage_records']}** records have unknown usage. Reference and solutions hashes are in `scores/summary.json`.\n",
          '| Config | Verdict | Generation hours | Seed | Completed first answers | Exact top-1 / top-2 | Reported tokens | Paired delta vs (e), 95% task-bootstrap CI (pp) |',
          '|---|---|---:|---:|---:|---:|---:|---|']
    for name,arm in result['arms'].items():
        for seed,p in arm['passes'].items():
            paired_stats=p['paired_vs_reference_top1'];ci=paired_stats['task_bootstrap_95_ci_percentage_points']
            hours=arm.get('status',{}).get('generation_seconds',0)/3600
            text.append(f"| {name} | **{arm['verdict']}** | {hours:.4f} | {seed[5:]} | {p['first_records']}/172 | {p['top1']}/172 / {p['top2']}/172 | {p['all_usage_completion_tokens']} | {paired_stats['delta_solves']:+d} solves; {paired_stats['delta_percentage_points']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
        if not arm['passes']:text.append(f"| {name} | **{arm['verdict']}** | — | — | — | — | — | — |")
    for name,arm in result['arms'].items():
        text.append(f"\n### {name}: {arm['verdict']}\n")
        text.append('Reasons: '+('; '.join(arm['verdict_reasons']) if arm['verdict_reasons'] else 'full-length stability and accuracy gates cleared')+'.\n')
        status=arm.get('status',{});tm=arm.get('telemetry',{})
        if status:
            text.append(f"Generation: **{ct(status.get('ready_unix'))}–{ct(status.get('finished_unix'))}**; terminal `{status['status']}`. Server PID **{status.get('server_pid')}**, no controller restart is attempted. Error: `{status.get('error','none')}`.\n")
        if 'aggregate_tok_s' in tm:
            acceptance_text=f"{100*tm['acceptance']:.3f}%" if tm['acceptance'] is not None else 'unobserved'
            text.append(f"Counter evidence: **{tm['generation_tokens']}** generated tokens over **{tm['sampled_seconds']:.3f} s**, **{tm['aggregate_tok_s']:.3f} tok/s**; **{tm['preemptions']} preemptions**; MTP accepted **{tm['accepted_tokens']}/{tm['draft_tokens']}** (**{acceptance_text}**). **{tm['samples']}** valid samples / **{tm['metric_errors']}** errors; **{len(tm['counter_resets'])}** resets; **{len(tm['zero_acceptance_spans'])}** active zero-acceptance spans.\n")
            reported=sum(p['all_usage_completion_tokens'] for p in arm['passes'].values())
            text.append(f"Completed-record tokens **{reported}**; counter difference **{tm['generation_tokens']-reported}** includes in-flight/aborted generation and counter bookkeeping. Only completed records are graded.\n")
        for seed,p in arm['passes'].items():
            lens=p['lengths_first'];cover=p['paired_vs_reference_covered_top1']
            text.append(f"Seed {seed[5:]}: **{p['uncompleted_outputs']}** missing first answers, **{p['parse_failures_first']}** first-answer parse failures, **{p['errors']}** request errors, **{p['over_cap_records']}** over-cap records. First-answer token lengths: `{json.dumps(lens,sort_keys=True)}`; bins `{json.dumps(p['length_bins_first'],sort_keys=True)}`. Finish counts `{json.dumps(p['finish_counts'],sort_keys=True)}`. Covered-output comparison: `{json.dumps(cover,sort_keys=True)}`.\n")
        rep=arm.get('repetition_screen')
        if rep:text.append(f"Trace degradation screen: **{rep['traces_scanned']}** traces scanned, **{len(rep['flags'])}** lexical repetition flags. This screen requires manual interpretation and does not prove a kernel or tokenizer fault. Full flags are saved in `scores/summary.json`.\n")
        if arm.get('reproduction_status'):text.append('Reproduction assessment: **'+arm['reproduction_status']+'**.\n')
        if arm.get('paired_vs_A_top1'):text.append(f"B vs A seed-20261013 paired comparison: `{json.dumps(arm['paired_vs_A_top1'],sort_keys=True)}`.\n")
        windows=tm.get('half_hour_windows',[])
        if windows:
            text += ['| Nominal min | Actual sampled min | Tok/s | Running mean | Waiting mean | Preemptions | Acceptance % | KV mean/max % |',
                     '|---|---|---:|---:|---:|---:|---:|---|']
            for w in windows:
                lo,hi=w['nominal_minutes'];a,b=w['sample_minutes']
                accept=f"{100*w['acceptance']:.2f}" if w['acceptance'] is not None else '—'
                kv=f"{w['kv_mean_percent']:.2f}/{w['kv_max_percent']:.2f}" if w['kv_mean_percent'] is not None else '—'
                text.append(f"| {lo:.1f}–{hi:.1f} | {a:.2f}–{b:.2f} | {w['tok_s']:.3f} | {w['running_mean']:.2f} | {w['waiting_mean']:.2f} | {w['preemptions']} | {accept} | {kv} |")
    if result.get('throughput_plot',{}).get('status')=='saved':
        plotpath=result['throughput_plot']['paths'][0]
        text.append(f'\n[30-minute throughput figure]({plotpath}) (PNG and SVG are saved with the score receipts).\n')
    text.append('\n### Cleanup, cost and evidence bounds\n')
    if result.get('destruction'):text.append('Verified cleanup receipt: `'+json.dumps(result['destruction'],sort_keys=True)+'`.\n')
    if result.get('stop_question'):
        text.append('Question recorded under the >1 GPU-hour uncertainty rule: **'+result['stop_question']['question']+'** '+result['stop_question']['cost_decision']+'\n')
    if result.get('billing_settlement_status'):
        text.append('Billing settlement observation: `'+json.dumps(result['billing_settlement_status'],sort_keys=True)+'`. This is an observed stability receipt, not a guarantee against later provider adjustments.\n')
    if result.get('cost_closeout'):text.append('Provider/account cost receipt: `'+json.dumps(result['cost_closeout'],sort_keys=True)+'`. Parent billing rows are counted once; account debit includes delayed settlement. No credit was added.\n')
    text += ['The rented host is a controlled L4 reproduction environment. Its results do not establish Kaggle hidden-run progress, crash signatures or accuracy. An unforced B failure is local failure evidence; its connection to the hidden run remains unverified. A stable bounded B is a failure not reproduced within that clock; an external alarm stop is inconclusive. The auto-KV entry was not run by C14.\n',
             'Raw metrics, commands, timestamps, server logs, all completed traces, transfer hashes, cap-accounted scores and bootstrap results are under `/media/jcole75/8T/arc2026-runs/task_c14_20261013/`. Exact server/client argv are in the per-arm `server_command.json` and `pass_*/workload_command.json`; budget/SSH journal and billing receipts are under `state/`.\n',
             'Host grading command:\n\n```sh\npython3 scripts/task_c14_score_20261013.py \\\n  --root /media/jcole75/8T/arc2026-runs/task_c14_20261013 \\\n  --report docs/experiments/task_c14_20261013.md\n```\n']
    report.write_text(s+'\n'.join(text))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--report',type=Path);args=p.parse_args()
    result=analyze(args.root)
    (args.root/'scores').mkdir(exist_ok=True)
    result['throughput_plot']=plot_throughput(args.root,result)
    save(args.root/'scores/summary.json',result)
    if args.report:render_report(args.report,result)
    print(json.dumps({'reference':result['reference'],'verdicts':{k:{'verdict':v['verdict'],'reasons':v['verdict_reasons']} for k,v in result['arms'].items()},'cost':result.get('cost_closeout')},indent=2))


if __name__=='__main__':main()
