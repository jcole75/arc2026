"""Sequential, bounded, fail-closed study orchestration. Never scores queries."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from audit_drm_memory_native_stage import audit, sha
from audit_drm_memory_definitive_group import audit as audit_group

ROOT=Path('/media/jcole75/8T/arc2026-runs/drm_memory_definitive48_seed3_20260905')
SCRIPTS=Path(__file__).resolve().parent
BASE=Path('/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000')


def write(path,value):
    assert not path.exists(), f'Refuse overwrite: {path}'
    path.write_text(json.dumps(value,indent=2)+'\n')


def verify_generation(root):
    seal=json.loads((root/'GENERATION_COMPLETE').read_text())
    expected={f'{s}_{t}_standard' for s in ('base','ttt') for t in ('frozen','reset','memory')}
    assert set(seal['prediction_hashes'])==expected
    job=json.loads((root/'job.json').read_text())
    tasks=set(job['cohort']['task_ids'])
    for name,h in seal['prediction_hashes'].items():
        assert sha(root/f'submission_{name}.json')==h
        assert set(json.loads((root/f'submission_{name}.json').read_text()))==tasks
    return seal


def main(max_jobs,wall_hours):
    lock=open('/tmp/arc3090-memory-study-controller.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=time.monotonic()+wall_hours*3600
    manifest=json.loads((ROOT/'panel_manifest.json').read_text())
    overlap=json.loads((ROOT/'VISIBLE_DEMO_OVERLAP_AUDIT.json').read_text())
    assert overlap['passed'] and not overlap['collisions']
    assert overlap['panel_content_sha256']==manifest['panel_content_sha256']
    files=['run_drm_memory_native_job.py','drm_memory_definitive_group.py',
           'drm_memory_stablemax_confirmation.py','prepare_drm_memory_definitive_panel.py',
           'audit_drm_memory_native_stage.py','run_drm_memory_definitive_study.py']
    files.append('audit_drm_memory_definitive_group.py')
    hashes={n:sha(SCRIPTS/n) for n in files}
    frozen=ROOT/'execution_scripts.json'
    if frozen.exists():
        assert json.loads(frozen.read_text())==hashes, 'Execution code changed; review before resuming'
    else:
        write(frozen,hashes)
    runtime_hashes={str(p.relative_to(ROOT/'runtime')):sha(p) for p in (ROOT/'runtime').rglob('*')
                    if p.is_file() and p.suffix in ('.py','.yaml')}

    def run(command,log,bound):
        assert all(sha(SCRIPTS/n)==h for n,h in hashes.items())
        remaining=min(bound,deadline-time.monotonic())
        assert remaining>60, 'Study wall bound reached'
        with log.open('x') as out:
            child=subprocess.Popen(command,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                assert child.wait(timeout=remaining)==0, f'Failed stage; inspect {log}'
            finally:
                if child.poll() is None:
                    signal_fn=lambda sig: __import__('os').killpg(child.pid,sig)
                    signal_fn(signal.SIGTERM)
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        signal_fn(signal.SIGKILL)
                        child.wait()
    jobs=0
    for seed in manifest['paired_seeds']:
        for group,tasks in enumerate(manifest['groups']):
            native=ROOT/f'native_seed{seed}_group{group:02d}'
            result=ROOT/f'comparison_seed{seed}_group{group:02d}'
            if (result/'GENERATION_COMPLETE').exists():
                verify_generation(result)
                checked=audit_group(result)
                assert json.loads((result/'STRUCTURAL_AUDIT.json').read_text())==checked
                continue
            assert not result.exists(), 'Partial comparison requires explicit new-root recovery'
            if not native.exists():
                run([sys.executable,str(SCRIPTS/'run_drm_memory_native_job.py'),
                     '--seed',str(seed),'--group',str(group)],
                    ROOT/f'native_seed{seed}_group{group:02d}.log',5400)
            # A live or partial native stage fails audit; never duplicate it.
            native_audit=audit(native)
            audit_path=ROOT/f'native_seed{seed}_group{group:02d}_audit.json'
            if audit_path.exists():
                assert json.loads(audit_path.read_text())==native_audit
            else:
                write(audit_path,native_audit)
            result.mkdir()
            (result/'runtime').symlink_to(ROOT/'runtime',target_is_directory=True)
            data=native/'airv'
            job=dict(seed=seed,order_rotation=(group+manifest['paired_seeds'].index(seed))%6,
                cohort=dict(name=f'group{group:02d}',task_ids=tasks,original_airv_data=str(data)),
                starting_points=dict(base=dict(checkpoint=str(BASE),sha256=sha(BASE)),
                    ttt=dict(checkpoint=native_audit['checkpoint'],sha256=native_audit['checkpoint_sha256'])),
                runtime_hashes=runtime_hashes,
                data_hashes={str(p):sha(p) for p in data.rglob('*') if p.is_file()},
                panel_content_sha256=manifest['panel_content_sha256'])
            write(result/'job.json',job)
            run([sys.executable,str(SCRIPTS/'drm_memory_definitive_group.py'),'--root',str(result)],
                result/'driver.log',7200)
            verify_generation(result)
            write(result/'STRUCTURAL_AUDIT.json',audit_group(result))
            jobs+=1
            print(f'COMPLETE seed={seed} group={group} newly_completed={jobs}',flush=True)
            if jobs>=max_jobs and not (seed==manifest['paired_seeds'][-1] and group==len(manifest['groups'])-1):
                return
    terminal=dict(groups=16,seeds=3,arms=6,query_scoring=False)
    marker=ROOT/'ALL_GENERATION_COMPLETE'
    if marker.exists():
        assert json.loads(marker.read_text())==terminal
    else:
        write(marker,terminal)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-jobs',type=int,default=1)
    parser.add_argument('--wall-hours',type=float,default=4)
    args=parser.parse_args()
    assert 1<=args.max_jobs<=48 and 0<args.wall_hours<=48
    main(args.max_jobs,args.wall_hours)
