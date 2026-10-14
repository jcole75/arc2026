#!/usr/bin/env python3
"""Summarize real-time SGLang decode counters; never score predictions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import statistics
from zoneinfo import ZoneInfo


def metrics(raw):
    result = {}
    for line in raw.splitlines():
        m = re.fullmatch(r'(sglang:[\w:]+)(\{[^}]*\})?\s+([\d.eE+\-]+)',line)
        if not m:
            continue
        key, labels, value = m.group(1), m.group(2) or '', float(m.group(3))
        if key == 'sglang:realtime_tokens_total':
            if 'mode="decode"' not in labels:
                continue
            key = 'decode_tokens'
        result[key] = result.get(key,0)+value
    running=result.get('sglang:num_running_reqs',0)
    depth=result.get('sglang:decode_sum_seq_lens',0)
    if running>0 and depth>0:
        result['sglang:mean_running_seq_len']=depth/running
    return result


def retractions(metric):
    key='sglang:num_retracted_requests_total'
    if key in metric:
        return metric[key]
    # Stock SGLang creates the labelled counter only on the first retraction.
    return 0 if 'sglang:num_retracted_reqs' in metric else None


def summarize(rows, start=None, end=None):
    valid = [(r['unix'],metrics(r.get('metrics',''))) for r in rows
             if 'error' not in r and (start is None or r['unix']>=start)
             and (end is None or r['unix']<=end)]
    valid = [(t,m) for t,m in valid if 'decode_tokens' in m]
    if len(valid)<2:
        return dict(status='insufficient_real_time_decode_samples',samples=len(valid))
    resets = sum(b[1]['decode_tokens']<a[1]['decode_tokens'] for a,b in zip(valid,valid[1:]))
    seconds = valid[-1][0]-valid[0][0]
    tokens = valid[-1][1]['decode_tokens']-valid[0][1]['decode_tokens']
    names = ['gen_throughput','num_running_reqs','num_queue_reqs','token_usage','full_token_usage',
             'mamba_usage','spec_accept_length','spec_accept_rate','decode_sum_seq_lens',
             'mean_running_seq_len','kv_available_tokens','kv_used_tokens','kv_evictable_tokens']
    gauges = {}
    for name in names:
        pairs = [(t,m['sglang:'+name]) for t,m in valid if 'sglang:'+name in m]
        if pairs:
            weight = sum(b[0]-a[0] for a,b in zip(pairs,pairs[1:]))
            gauges[name] = dict(mean=statistics.mean(v for _,v in pairs),min=min(v for _,v in pairs),
                                max=max(v for _,v in pairs),
                                time_weighted_mean=sum((b[0]-a[0])*a[1] for a,b in zip(pairs,pairs[1:]))/weight if weight else None)
    before,after=retractions(valid[0][1]),retractions(valid[-1][1])
    return dict(status='valid' if resets==0 and seconds>0 else 'invalid_counter_reset',samples=len(valid),
                seconds=seconds,generated_tokens=tokens,tokens_per_second=tokens/seconds if not resets and seconds>0 else None,
                counter_resets=resets,retractions=after-before if before is not None and after is not None else None,gauges=gauges)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--remote-dir',type=Path,help='Use a fresh final extraction instead of periodic exports.')
    p.add_argument('--status',action='store_true',help='Print the latest local observer/counter status only.')
    args=p.parse_args()
    if args.status:
        path=args.root/'evidence/progress.jsonl'
        frames=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        row=frames[-1]
        servers=sorted(row['servers'].items(),key=lambda x:x[1].get('command.json',{}).get('started_unix',0))
        name,server=servers[-1] if servers else ('',{})
        boot=server.get('command.json',{}).get('started_unix',0)
        runs=sorted(row['runs'].items(),key=lambda x:x[1].get('command.json',{}).get('started_unix',0))
        active=[(n,r) for n,r in runs if r.get('command.json',{}).get('started_unix',0)>=boot]
        result=dict(at_ct=datetime.fromtimestamp(row['unix'],ZoneInfo('America/Chicago')).isoformat(),
                    server=name,ready=server.get('ready.json'),failed=server.get('failed.json'),
                    terminal={k:row[k] for k in ('failure.json','finished.json') if k in row})
        if active:
            n,run=active[-1];sample=run.get('last_metrics',{});m=metrics(sample.get('metrics',''))
            result.update(run=n,elapsed_s=round(sample.get('unix',boot)-run['command.json']['started_unix']),
                          finish=run.get('finished.json'),sample_error=sample.get('error'))
            for key in ('gen_throughput','num_running_reqs','num_queue_reqs','full_token_usage','mamba_usage',
                        'spec_accept_length','mean_running_seq_len'):
                result[key]=m.get('sglang:'+key)
            result['retractions']=retractions(m)
            result['decode_tokens']=m.get('decode_tokens')
            for previous in reversed(frames[:-1]):
                old=previous.get('runs',{}).get(n,{}).get('last_metrics',{})
                dt=sample.get('unix',0)-old.get('unix',0)
                old_m=metrics(old.get('metrics',''))
                if dt>0 and 'decode_tokens' in m and 'decode_tokens' in old_m:
                    delta=m['decode_tokens']-old_m['decode_tokens']
                    result['interval_tps']=delta/dt if delta>=0 else None
                    break
        budget=json.loads((args.root/'state/attempt1/budget_status.json').read_text())
        result.update(credit=budget['account_credit'],debit=budget['observed_debit'],
                      guard_minutes=budget['remaining_seconds']/60,guard_reason=budget['reason'])
        print(json.dumps(result))
        return
    result={}
    remote=args.remote_dir or args.root/'evidence/remote'
    for path in sorted((remote/'runs').glob('*/metrics.jsonl')):
        rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        command=json.loads((path.parent/'command.json').read_text())
        started=command['started_unix']
        result[path.parent.name]=dict(command=command,full=summarize(rows),
            minutes_0_to_10=summarize(rows,started,started+600),
            minutes_5_to_10=summarize(rows,started+300,started+600),
            minutes_15_to_30=summarize(rows,started+900,started+1800),
            last_5_minutes=summarize(rows,started+command['planned_seconds']-300,started+command['planned_seconds']),
            five_minute_windows=[summarize(rows,started+i*300,started+(i+1)*300) for i in range(6)])
        finish=path.parent/'finished.json'
        if finish.exists(): result[path.parent.name]['finish']=json.loads(finish.read_text())
        closed=result[path.parent.name].get('finish',{})
        if closed.get('complete_duration'):
            state='completed_requested_window'
        elif (command['planned_seconds']<command['requested_seconds'] and
              closed.get('elapsed_seconds',0)>=command['planned_seconds']):
            state='completed_budget_bounded_partial_window'
        else:
            state='incomplete_or_interrupted'
        result[path.parent.name]['window_status']=state
    out=args.root/'scores/c21_timing_summary.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
