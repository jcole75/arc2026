"""Recompute the terminal report, snapshot sources, and hash-seal the study.

No GPU use. Solutions are accessed only through the terminal-gated scorer.
Hash sealing detects changes; it does not set filesystem immutable flags.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from score_drm_memory_definitive_study import score


def file_hash(path):
    before=path.stat()
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(block)
    after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns), path
    return h.hexdigest()


def inventory(root):
    files=[];links={}
    for folder,dirs,names in os.walk(root,followlinks=False):
        for name in sorted(dirs+names):
            p=Path(folder)/name
            if p.is_symlink():
                assert p.resolve().is_relative_to(root.resolve()), f'External symlink: {p}'
                links[str(p.relative_to(root))]=os.readlink(p)
        files.extend(Path(folder)/name for name in names if (Path(folder)/name).is_file())
    return sorted(files),links


def seal(root,report,solutions):
    assert (root/'ALL_GENERATION_COMPLETE').is_file(), 'All generation must finish first'
    assert report.resolve().is_relative_to(root.resolve())
    for name in ('FINAL_SEAL.json','SHA256SUMS','final_source','SYMLINKS.json'):
        assert not (root/name).exists(), f'Refuse overwrite or partial sealing recovery: {name}'
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        if int(p.parent.name)==os.getpid():
            continue
        try:
            command=p.read_bytes().replace(b'\0',b' ')
        except OSError:
            continue
        assert not any(n in command for n in (b'run_drm_memory_definitive_study.py',
            b'run_drm_memory_native_job.py',b'drm_memory_definitive_group.py')), 'Study still running'
    expected=json.loads(report.read_text())
    assert score(root,solutions)==expected, 'Independent terminal recomputation differs'
    source=Path(__file__).resolve().parent
    scripts=set(json.loads((root/'execution_scripts.json').read_text()))
    scripts.update(('score_drm_memory_definitive_study.py','drm_memory_paired_statistics.py',
                    'seal_drm_memory_definitive_study.py'))
    snapshot=root/'final_source';snapshot.mkdir()
    for name in sorted(scripts):
        assert Path(name).name==name
        shutil.copy2(source/name,snapshot/name)
    shutil.copy2(source.parent/'docs/experiments/drm_memory_definitive48_20260905.md',snapshot/'protocol.md')
    _,links=inventory(root)
    (root/'SYMLINKS.json').write_text(json.dumps(links,indent=2)+'\n')
    files,_=inventory(root)
    hashes={str(p.relative_to(root)):file_hash(p) for p in files}
    assert inventory(root)[0]==files, 'Files changed during sealing'
    with (root/'SHA256SUMS').open('x') as stream:
        for name,h in hashes.items():
            assert '\n' not in name and '\\' not in name
            stream.write(f'{h}  {name}\n')
    result=dict(status='HASH_SEALED',report_sha256=file_hash(report),
        manifest_sha256=file_hash(root/'SHA256SUMS'),file_count=len(hashes),
        total_bytes=sum(p.stat().st_size for p in files),recomputed_report_equal=True,
        filesystem_immutable=False,promotion=False)
    (root/'FINAL_SEAL.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--solutions',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(seal(args.root,args.report,args.solutions),indent=2))
