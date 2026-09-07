#!/usr/bin/env python3
"""Preserve raw captures and make an audited view excluding response-empty orphans.

This view is only admissible when the corpus builder independently matches
every executed solver mutation to a complete captured response.
"""
import argparse
import hashlib
import json
from pathlib import Path


def classify(path):
    request=json.loads((path/'request.json').read_text())
    raw=(path/'request.body').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=request['body_sha256'] or len(raw)!=request['body_bytes']:
        raise ValueError('request evidence mismatch')
    result=path/'result.json'
    if result.exists():
        status=json.loads(result.read_text())
        if not (status.get('complete') is False and status.get('response_body_bytes')==0):
            return 'include'
    responses=[p for p in path.iterdir() if p.name.startswith('response')]
    if any(p.stat().st_size for p in responses):
        raise ValueError('orphan contains response bytes; cannot exclude automatically')
    return 'exclude_no_response_captured'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise SystemExit('refusing overwrite')
    entries=[]
    for source in sorted(p for p in args.source.iterdir() if p.is_dir()):
        classification=classify(source)
        entries.append({'directory':source.name,'classification':classification,
                        'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()}})
    args.output.mkdir(parents=True)
    (args.output/'proxy_identity.json').symlink_to((args.source/'proxy_identity.json').resolve())
    for entry in entries:
        if entry['classification']=='include':
            (args.output/entry['directory']).symlink_to((args.source/entry['directory']).resolve(),target_is_directory=True)
    report={'schema':'opencode-response-empty-orphan-view-v1','source':str(args.source.resolve()),
            'raw_source_changed':False,'entries':entries,
            'exclusion_is_not_a_successful_response':True,
            'required_downstream_gate':'every journal mutation must match a complete captured response; failure rejects corpus'}
    (args.output/'view_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'included':sum(e['classification']=='include' for e in entries),
                      'excluded':[e['directory'] for e in entries if e['classification']!='include']}))


if __name__=='__main__':main()
