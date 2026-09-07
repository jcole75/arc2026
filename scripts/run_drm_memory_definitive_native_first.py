"""First full native TTT stage: timing/checkpoint validation, no query scoring."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from drm_memory_stablemax_confirmation import check_gpu, sha, write

ROOT=Path('/media/jcole75/8T/arc2026-runs/drm_memory_definitive48_seed3_20260905')
STAGE=ROOT/'native_seed20260905_group00'


def main():
    lock=open('/tmp/arc3090-memory-curriculum.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not STAGE.exists(), 'Never overwrite a stage'
    check_gpu()
    time.sleep(15)
    check_gpu()
    manifest=json.loads((ROOT/'panel_manifest.json').read_text())
    panel=json.loads((ROOT/'challenges.json').read_text())
    from prepare_drm_memory_definitive_panel import digest
    assert digest(panel)==manifest['panel_content_sha256']
    checkpoint=Path('/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000')
    assert sha(checkpoint)=='d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00'
    STAGE.mkdir()
    runtime=ROOT/'runtime'
    sys.path.insert(0,str(runtime))
    from dataset.build_arc_submission_dataset import build_submission_dataset
    tasks=manifest['groups'][0]
    for name,views in [('ttt',0),('airv',128)]:
        build_submission_dataset(challenges_path=ROOT/'challenges.json',output_dir=STAGE/name,
                                 task_ids=tasks,num_aug=views,seed=20260905)
        assert not json.loads((STAGE/name/'submission_dataset_manifest.json').read_text())['query_labels_available']
    cmd=[sys.executable,'-u','finetune_checkpoint.py','--config-name',
         'cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval',
         '--checkpoint',str(checkpoint),'--data-path',str(STAGE/'ttt'),
         '--output-dir',str(STAGE/'adapt'),'--adapt-epochs','3500','--max-steps','1750',
         '--log-every','50','--checkpoint-every','1750','--recovery-keep','1',
         '--wandb-mode','disabled','--ema-rate','0.999','global_batch_size=12',
         'lr_warmup_steps=250','seed=20260905','eval_interval=null',
         'checkpoint_every_eval=false','save_optimizer_state=false','eval_trajectory_mode=off',
         'support_aux_loss=none','support_aux_weight=0.0',
         'augment_train=true','augment_dihedral=true','augment_color=true','augment_translate=true']
    write(STAGE/'plan.json',dict(command=cmd,task_ids=tasks,panel_hash=manifest['panel_content_sha256'],
          runtime_hashes={str(p.relative_to(runtime)):sha(p) for p in runtime.rglob('*')
                          if p.is_file() and p.suffix in ('.py','.yaml')},
          checkpoint_sha256=sha(checkpoint),query_scoring=False,wall_bound_seconds=5400))
    env=os.environ.copy()
    env.update(DISABLE_COMPILE='1',WANDB_MODE='disabled',PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(runtime),CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4')
    started=time.monotonic()
    with (STAGE/'driver.log').open('w') as log:
        child=subprocess.Popen(cmd,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(STAGE/'STARTED',dict(pid=child.pid,time=time.time()))
        try:
            code=child.wait(timeout=5200)
            assert code==0, f'Native TTT exit {code}'
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
    report=STAGE/'adapt/finetune_report.json'
    assert report.is_file()
    write(STAGE/'NATIVE_FINISHED',dict(wall_seconds=time.monotonic()-started,
          report_sha256=sha(report),status='PENDING_INDEPENDENT_CHECKPOINT_AUDIT',query_scoring=False))


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        if STAGE.exists():
            write(STAGE/'FAILED',dict(error=repr(exc)))
        raise
