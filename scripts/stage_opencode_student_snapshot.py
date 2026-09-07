#!/usr/bin/env python3
"""Download a pinned public student snapshot directly to mounted GH200 NFS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib import parse, request


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    nfs=Path('/lambda/nfs/east-3')
    if not nfs.is_mount() or not args.output.resolve().is_relative_to(nfs):raise ValueError('student staging requires mounted NFS')
    source=json.loads(args.source.read_text())
    if source['id']!='Qwen/Qwen3.5-4B' or source['sha']!='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a':raise ValueError('unplanned student snapshot')
    total=sum(r['size'] for r in source['siblings'])
    if total>12_000_000_000 or shutil.disk_usage(nfs).free<total*2:raise ValueError('staging size/capacity failed')
    if args.output.exists():raise ValueError('refusing overwrite')
    args.output.mkdir(parents=True)
    shutil.copy2(args.source,args.output/'PINNED_SOURCE_MANIFEST.json')
    started=time.time();files=[]
    for row in source['siblings']:
        relative=Path(row['rfilename'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('unsafe source path')
        target=args.output/relative;target.parent.mkdir(parents=True,exist_ok=True)
        url=f"https://huggingface.co/{source['id']}/resolve/{source['sha']}/{parse.quote(relative.as_posix())}?download=true"
        size=0;sha256=hashlib.sha256();blob=hashlib.sha1(f"blob {row['size']}\0".encode())
        partial=target.with_name(target.name+'.partial')
        with request.urlopen(url,timeout=120) as remote,partial.open('xb') as local:
            while chunk:=remote.read(1024*1024):
                size+=len(chunk)
                if size>row['size']:raise ValueError('download exceeded declared size')
                sha256.update(chunk);blob.update(chunk);local.write(chunk)
            local.flush();os.fsync(local.fileno())
        digest=sha256.hexdigest()
        if size!=row['size']:raise ValueError('download size mismatch')
        if row.get('lfs'):
            if digest!=row['lfs']['sha256']:raise ValueError('weight/content SHA256 mismatch')
        elif blob.hexdigest()!=row['blobId']:raise ValueError('source git-blob identity mismatch')
        os.replace(partial,target)
        files.append({'path':relative.as_posix(),'size':size,'sha256':digest})
        print(json.dumps({'file':relative.as_posix(),'verified_bytes':size}),flush=True)
    receipt={'status':'COMPLETE','model':source['id'],'revision':source['sha'],'files':files,
             'total_bytes':sum(r['size'] for r in files),'elapsed_seconds':time.time()-started,
             'source_manifest_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),
             'gpu_used':False,'student_training_started':False}
    (args.output/'SNAPSHOT_COMPLETE.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'}),flush=True)


if __name__=='__main__':main()
