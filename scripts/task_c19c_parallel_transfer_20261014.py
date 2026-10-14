#!/usr/bin/env python3
"""Eight disjoint rsync pulls after the bounded >=300 Mbps aggregate gate."""
import json
from pathlib import Path
import shlex
import subprocess
import time

import task_c19_remote_20261014 as base
import task_c19c_remote_20261014 as remote


def partition(rows, streams=8):
    bins=[[] for _ in range(streams)];sizes=[0]*streams
    for row in sorted(rows,key=lambda r:(-r['size'],r['name'])):
        index=min(range(streams),key=lambda i:(sizes[i],i))
        bins[index].append(row);sizes[index]+=row['size']
    return bins


def main():
    from huggingface_hub._local_folder import get_local_download_paths
    probe=json.loads((base.ROOT/'parallel_probe_receipt.json').read_text())
    if probe['retained_mbps']<300:
        raise RuntimeError('parallel transfer has not passed the bounded aggregate rate gate')
    source=json.loads((base.ROOT/'gh200_model_manifest.json').read_text())
    expected=json.loads((base.ROOT/'expected_model_manifest.json').read_text())
    metadata={r['name']:r for r in expected['files']}
    restored=[]
    for row in source['files']:
        p=base.ROOT/'model'/row['name']
        sha=metadata[row['name']].get('sha256')
        if p.exists() or not sha: continue
        incomplete=get_local_download_paths(base.ROOT/'model',row['name']).incomplete_path(sha)
        if incomplete.exists():
            incomplete.replace(p);restored.append(dict(name=row['name'],bytes=p.stat().st_size))
    pending=[row for row in source['files'] if not (base.ROOT/'model'/row['name']).is_file()
             or (base.ROOT/'model'/row['name']).stat().st_size!=row['size']
             or row['name'] in {r['name'] for r in restored}]
    bins=partition(pending)
    ssh=['ssh','-i',str(remote.KEY),'-o','IdentityAgent=none','-o','IdentitiesOnly=yes',
        '-o','BatchMode=yes','-o','ForwardAgent=no','-o','Compression=no',
        '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(base.ROOT/'gh200_known_hosts'),
        '-o','ConnectTimeout=10','-o','ServerAliveInterval=60','-o','ServerAliveCountMax=10']
    initial=remote.progress(source)
    receipt=dict(started_unix=time.time(),streams=8,initial=initial,restored=restored,
        pending_files=len(pending),pending_bytes=sum(r['size'] for r in pending),commands=[])
    processes=[];logs=[]
    path=base.ROOT/'parallel_transfer_receipt.json'
    try:
        for index,rows in enumerate(bins):
            names=base.ROOT/f'parallel_transfer_files_{index}.txt'
            names.write_text(''.join(r['name']+'\n' for r in rows))
            if not rows: continue
            argv=['rsync','-a','--partial','--inplace','--no-compress','--timeout=120',
                '--info=progress2,stats2','--files-from='+str(names),'-e',shlex.join(ssh),
                'ubuntu@192.222.56.189:./',str(base.ROOT/'model')+'/']
            receipt['commands'].append(argv)
            log=(base.ROOT/f'parallel_transfer_{index}.log').open('w');logs.append(log)
            processes.append(subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        base.save(path,receipt)
        while any(p.poll() is None for p in processes):
            if (base.ROOT/'STOP').exists(): raise RuntimeError('explicit transfer stop')
            if time.time()-receipt['started_unix']>7200: raise RuntimeError('parallel transfer exceeds two-hour bounded allowance')
            if any(p.poll() not in (None,0) for p in processes): raise RuntimeError('parallel rsync stream failed')
            time.sleep(15)
            row=remote.progress(source);seconds=row['unix']-receipt['started_unix']
            row.update(seconds=seconds,retained_mbps=8*(row['destination_bytes']-initial['destination_bytes'])/seconds/1e6)
            base.save(base.ROOT/'parallel_transfer_live.json',row)
            with (base.ROOT/'parallel_transfer_progress.jsonl').open('a') as out: out.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        if any(p.returncode!=0 for p in processes): raise RuntimeError('parallel transfer did not finish cleanly')
        receipt.update(verification=remote.verify(),verified_unix=time.time(),method='eight disjoint read-only GH200 rsync pulls')
    except Exception as error:
        receipt.update(failure_unix=time.time(),error_type=type(error).__name__,error=str(error))
        raise
    finally:
        for p in processes: base.stop(p)
        for log in logs: log.close()
        receipt.update(finished_unix=time.time(),end=remote.progress(source),returncodes=[p.poll() for p in processes])
        receipt['seconds']=receipt['finished_unix']-receipt['started_unix']
        receipt['retained_mbps']=8*(receipt['end']['destination_bytes']-initial['destination_bytes'])/receipt['seconds']/1e6
        base.save(path,receipt)


if __name__=='__main__': main()
