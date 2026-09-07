"""Visible-demo overlap only: D4 plus consistent pairwise color renaming."""
import hashlib
import json
from pathlib import Path
import numpy as np


def canonical_pair(pair):
    candidates=[]
    for flip in (False,True):
        for rotations in range(4):
            colors={}
            grids=[]
            for key in ('input','output'):
                a=np.asarray(pair[key])
                if flip:
                    a=np.fliplr(a)
                a=np.rot90(a,rotations)
                encoded=[]
                for row in a.tolist():
                    encoded.append([colors.setdefault(v,len(colors)) for v in row])
                grids.append(encoded)
            candidates.append(json.dumps(grids,separators=(',',':')))
    return hashlib.sha256(min(candidates).encode()).hexdigest()


def main():
    root=Path('/media/jcole75/8T/arc2026-runs/drm_memory_definitive48_seed3_20260905')
    manifest=json.loads((root/'panel_manifest.json').read_text())
    panel=json.loads((root/'challenges.json').read_text())
    source=Path(manifest['source'])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['source_sha256']
    challenges=json.loads(source.read_text())
    previous={}
    for task in manifest['selection']['excluded_ids']:
        if task in challenges:
            for i,pair in enumerate(challenges[task]['train']):
                previous.setdefault(canonical_pair(pair),[]).append([task,i])
    collisions=[]
    for task in panel:
        for i,pair in enumerate(panel[task]['train']):
            matches=previous.get(canonical_pair(pair),[])
            if matches:
                collisions.append(dict(task=task,demo=i,previous=matches))
    output=root/'VISIBLE_DEMO_OVERLAP_AUDIT.json'
    assert not output.exists()
    report=dict(panel_content_sha256=manifest['panel_content_sha256'],
        method='Joint input/output D4 transform and consistent color renaming; compare visible demonstration pairs only',
        collisions=collisions,passed=not collisions,query_solutions_opened=False,
        caveat='Does not establish absence from pretraining or generator-family independence')
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
