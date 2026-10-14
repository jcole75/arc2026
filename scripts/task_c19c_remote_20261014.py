#!/usr/bin/env python3
"""C19c GH200 read-only rsync, anonymous resumable fallback, native serving."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import task_c19_remote_20261014 as base
import task_c19b_remote_20261014 as prior

KEY=Path('/root/.ssh/c19c_vast_ed25519')
ORIGINAL_ENV=base.clean_env


def clean_env(offline=True):
    env=ORIGINAL_ENV(offline)
    env.pop('VLLM_PLE_OFFLOAD_READY_TIMEOUT',None)
    return env


def verify():
    source=json.loads((base.ROOT/'gh200_model_manifest.json').read_text())
    target=base.ROOT/'model'
    mismatch=[]
    for row in source['files']:
        path=target/row['name']
        actual=path.stat().st_size if path.is_file() and not path.is_symlink() else None
        if actual!=row['size']: mismatch.append(dict(name=row['name'],expected=row['size'],actual=actual))
    if mismatch: raise RuntimeError('GH200 per-file size mismatch: '+json.dumps(mismatch[:12]))
    actual=sum(p.stat().st_size for p in target.glob('*.safetensors'))
    if actual!=source['safetensors_bytes'] or actual!=prior.EXPECTED_SAFETENSORS_BYTES:
        raise RuntimeError('safetensors total differs from GH200 listing')
    receipt=prior.verify_download(target,json.loads((base.ROOT/'expected_model_manifest.json').read_text()))
    receipt.update(source='GH200 read-only model listing',source_all_bytes=source['all_bytes'],source_files=len(source['files']))
    base.save(base.ROOT/'verified_download_receipt.json',receipt)
    return receipt


def progress(source):
    rows=source['files']
    actual=[]
    for row in rows:
        path=base.ROOT/'model'/row['name']
        actual.append(path.stat().st_size if path.is_file() else 0)
    return dict(unix=time.time(),destination_bytes=sum(actual),
        completed_files=sum(value==row['size'] for value,row in zip(actual,rows)),
        completed_bytes=sum(value for value,row in zip(actual,rows) if value==row['size']),
        expected_files=len(rows),expected_bytes=source['all_bytes'])


def fallback():
    """Adopt rsync's partial file into HF's native resume cache, then use its CLI."""
    from huggingface_hub._local_folder import get_local_download_paths
    manifest=json.loads((base.ROOT/'expected_model_manifest.json').read_text())
    missing=[]
    adopted=[]
    for row in manifest['files']:
        import fnmatch
        if not any(fnmatch.fnmatch(row['name'],pattern) for pattern in prior.PATTERNS): continue
        p=base.ROOT/'model'/row['name']
        size=p.stat().st_size if p.exists() else 0
        if size==row['size']: continue
        missing.append(row['name'])
        if size and size<row['size'] and row.get('sha256'):
            paths=get_local_download_paths(base.ROOT/'model',row['name'])
            incomplete=paths.incomplete_path(row['sha256'])
            incomplete.parent.mkdir(parents=True,exist_ok=True)
            if incomplete.exists(): raise RuntimeError('resume cache already contains a different partial file')
            p.replace(incomplete)
            adopted.append(dict(name=row['name'],bytes=size))
    # Hub 1.32 still ships a deprecated huggingface-cli stub that always exits 1.
    cli=shutil.which('hf') or shutil.which('huggingface-cli')
    if not cli: raise RuntimeError('no installed anonymous Hugging Face download CLI')
    help_result=subprocess.run([cli,'download','--help'],capture_output=True,text=True,timeout=20)
    if help_result.returncode:
        raise RuntimeError('installed HF download CLI is not functional')
    argv=[cli,'download',base.MODEL,*missing,'--revision',base.REVISION,'--local-dir',str(base.ROOT/'model')]
    resume_flag='--resume-download' in help_result.stdout
    if resume_flag: argv+=['--resume-download']
    env=clean_env(False)
    env.pop('HF_HUB_OFFLINE',None);env.pop('TRANSFORMERS_OFFLINE',None)
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DOWNLOAD_TIMEOUT='30',HF_HUB_ETAG_TIMEOUT='15')
    receipt=dict(started_unix=time.time(),argv=argv,adopted=adopted,resume_download_flag=resume_flag,
        note='Installed HF CLI automatically resumes .incomplete files when the legacy flag is absent',attempts=[])
    base.save(base.ROOT/'hf_fallback_receipt.json',receipt)
    for attempt in range(1,4):
        with (base.ROOT/'hf_fallback.log').open('a') as log:
            process=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        begin=time.time()
        try:
            while process.poll() is None:
                if (base.ROOT/'STOP').exists(): raise RuntimeError('explicit stop during HF fallback')
                if time.time()-receipt['started_unix']>2700:
                    raise RuntimeError('HF fallback exceeds the bounded 45-minute recovery')
                time.sleep(15)
            receipt['attempts'].append(dict(attempt=attempt,returncode=process.returncode,seconds=time.time()-begin))
            base.save(base.ROOT/'hf_fallback_receipt.json',receipt)
            if process.returncode==0:
                verification=verify()
                receipt.update(finished_unix=time.time(),verification=verification)
                base.save(base.ROOT/'hf_fallback_receipt.json',receipt)
                return verification
        finally: base.stop(process)
        if attempt<3: time.sleep(10)
    raise RuntimeError('anonymous HF resume retries exhausted')


def transfer():
    source=json.loads((base.ROOT/'gh200_model_manifest.json').read_text())
    if any(row.get('symlink') for row in source['files']):
        raise RuntimeError('restricted source transfer requires regular files')
    (base.ROOT/'model').mkdir(exist_ok=True)
    ssh=['ssh','-i',str(KEY),'-o','IdentityAgent=none','-o','IdentitiesOnly=yes',
        '-o','BatchMode=yes','-o','ForwardAgent=no','-o','Compression=no',
        '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(base.ROOT/'gh200_known_hosts'),
        '-o','ConnectTimeout=10','-o','ServerAliveInterval=15']
    argv=['rsync','-a','--partial','--inplace','--no-compress','--timeout=120',
        '--info=progress2,stats2','--files-from='+str(base.ROOT/'transfer_files.txt'),
        '-e',shlex.join(ssh),'ubuntu@192.222.56.189:./',str(base.ROOT/'model')+'/']
    initial=progress(source)
    receipt=dict(started_unix=time.time(),method='GH200 rsync pull with newly generated Vast key',
        argv=argv,initial=initial,compression=False,fallback_threshold_mbps=300)
    base.save(base.ROOT/'transfer_receipt.json',receipt)
    with (base.ROOT/'transfer.log').open('a') as log:
        process=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    slow=False
    try:
        while process.poll() is None:
            if (base.ROOT/'STOP').exists(): raise RuntimeError('explicit stop during transfer')
            row=progress(source)
            seconds=row['unix']-receipt['started_unix']
            row.update(seconds=seconds,retained_mbps=8*(row['destination_bytes']-initial['destination_bytes'])/seconds/1e6)
            with (base.ROOT/'transfer_progress.jsonl').open('a') as out: out.write(json.dumps(row)+'\n')
            base.save(base.ROOT/'transfer_live.json',row)
            if seconds>=180 and row['retained_mbps']<300:
                slow=True;break
            time.sleep(15)
        if slow: base.stop(process)
        end=progress(source)
        elapsed=end['unix']-receipt['started_unix']
        receipt.update(finished_unix=end['unix'],seconds=elapsed,returncode=process.poll(),end=end,
            retained_mbps=8*(end['destination_bytes']-initial['destination_bytes'])/elapsed/1e6,
            fallback=slow or process.returncode!=0)
        base.save(base.ROOT/'transfer_receipt.json',receipt)
        if receipt['fallback']:
            receipt['verification']=fallback()
            receipt['final_method']='rsync then anonymous HF CLI resume'
        else:
            receipt['verification']=verify()
            receipt['final_method']='GH200 rsync only'
        receipt['verified_unix']=time.time()
        base.save(base.ROOT/'transfer_receipt.json',receipt)
        print(json.dumps(receipt),flush=True)
    except Exception as error:
        receipt.update(failure_unix=time.time(),error_type=type(error).__name__,error=str(error))
        base.save(base.ROOT/'transfer_receipt.json',receipt)
        raise
    finally: base.stop(process)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('transfer','resume','verify','preflight','sweep','serve','status','archive'))
    parser.add_argument('--name',default='C19c_native_bf16_mtp0_off0')
    parser.add_argument('--streams',type=int,default=8)
    parser.add_argument('--context',type=int,default=139264)
    parser.add_argument('--cpu-offload',type=float,default=0)
    parser.add_argument('--mtp',type=int,choices=(0,3),default=0)
    parser.add_argument('--kv-dtype',choices=('auto','bfloat16'),default='auto')
    parser.add_argument('--eager',action='store_true')
    parser.add_argument('--minutes',type=int,default=0)
    parser.add_argument('--max-tokens',type=int,default=65536)
    parser.add_argument('--dev40',action='store_true')
    parser.add_argument('--ple-dtype',choices=('bfloat16',),help='native override for this checkpoint BF16 PLE payload')
    parser.add_argument('--moe-backend',choices=('marlin','auto'),default='marlin',
                        help='auto permits a supported unquantized MTP backend alongside native NVFP4 selection')
    args=parser.parse_args();base.clean_env=clean_env;base.sample=prior.sample
    args.hf_overrides={'text_config':{'ple_embedding_dtype':args.ple_dtype}} if args.ple_dtype else None
    args.small_graphs=True
    if args.action=='transfer': transfer()
    elif args.action=='resume':
        path=base.ROOT/'transfer_receipt.json'
        receipt=json.loads(path.read_text())
        if not receipt.get('fallback') or receipt['retained_mbps']>=300:
            raise RuntimeError('HF resume requires the observed slow-transfer gate')
        try:
            receipt.update(verification=fallback(),verified_unix=time.time(),
                final_method='GH200 rsync then anonymous HF CLI resume')
        except Exception as error:
            receipt.update(resume_failure_unix=time.time(),resume_error=str(error))
            raise
        finally: base.save(path,receipt)
    elif args.action=='verify': print(json.dumps(verify()))
    elif args.action=='sweep': verify();prior.sweep(args)
    elif args.action=='serve': verify();prior.serve(args)
    elif args.action=='preflight': base.preflight()
    else:
        # The existing allowlisted archiver never includes /root/.ssh, model or cache.
        sys.argv=[sys.argv[0],args.action]
        prior.main()


if __name__=='__main__': main()
