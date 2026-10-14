#!/usr/bin/env python3
"""Three-minute, eight-connection read-only GH200 transfer probe; no GPU work."""
import json
from pathlib import Path
import shlex
import subprocess
import time

import task_c19_remote_20261014 as base
from task_c19c_remote_20261014 import KEY


def main():
    root=base.ROOT/'transfer_probe'
    root.mkdir(exist_ok=True)
    ssh=['ssh','-i',str(KEY),'-o','IdentityAgent=none','-o','IdentitiesOnly=yes',
        '-o','BatchMode=yes','-o','ForwardAgent=no','-o','Compression=no',
        '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(base.ROOT/'gh200_known_hosts'),
        '-o','ConnectTimeout=10','-o','ServerAliveInterval=15']
    processes=[];logs=[];commands=[]
    start=time.time()
    try:
        for index in range(8):
            name=f'experts-layer{index:02d}.safetensors'
            argv=['rsync','-a','--partial','--inplace','--no-compress','--timeout=60',
                '--info=progress2,stats2','-e',shlex.join(ssh),
                'ubuntu@192.222.56.189:'+name,str(root)+'/'+name]
            log=(base.ROOT/f'parallel_probe_{index}.log').open('w');logs.append(log)
            processes.append(subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            commands.append(argv)
        base.save(base.ROOT/'parallel_probe_command.json',dict(started_unix=start,argv=commands,seconds_cap=180))
        while time.time()-start<180 and any(p.poll() is None for p in processes):
            if (base.ROOT/'STOP').exists(): raise RuntimeError('explicit probe stop')
            time.sleep(15)
            elapsed=time.time()-start
            retained=sum(p.stat().st_size for p in root.glob('*.safetensors'))
            row=dict(unix=time.time(),seconds=elapsed,retained_bytes=retained,retained_mbps=8*retained/elapsed/1e6)
            base.save(base.ROOT/'parallel_probe_live.json',row)
            print(json.dumps(row),flush=True)
    finally:
        for p in processes: base.stop(p)
        for log in logs: log.close()
        end=time.time()
        retained=sum(p.stat().st_size for p in root.glob('*.safetensors'))
        base.save(base.ROOT/'parallel_probe_receipt.json',dict(started_unix=start,finished_unix=end,
            seconds=end-start,retained_bytes=retained,retained_mbps=8*retained/(end-start)/1e6,
            returncodes=[p.poll() for p in processes],files=[dict(name=p.name,size=p.stat().st_size) for p in root.glob('*.safetensors')]))


if __name__=='__main__': main()
