"""Offline notebook entry point. The notebook supervises this whole process group."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .grids import atomic_json, fallback, validate_submission
from .run import run
from .serving import start, stop, one


def probe_inference(cfg, tasks, url, work):
    """Exercise multimodal prefill and decode before admitting the task queue."""
    from .agent import SYSTEM, TOOLS
    from .client import ChatClient
    from .grids import prompt
    from .vision import image_part

    tid=next(iter(tasks))
    task={'train':tasks[tid]['train'],
          'test':[{'input':p['input']} for p in tasks[tid]['test']]}
    content=prompt(task,cfg.get('compact_grid',False))
    if cfg.get('vision'):
        content=[{'type':'text','text':content},image_part(task)]
    client=ChatClient(url,'arc-model',temperature=0,engine=cfg.get('engine','sglang'))
    t0=time.time()
    result=client.chat([{'role':'system','content':SYSTEM},{'role':'user','content':content}],
                      max_tokens=16,seed=1701,tools=TOOLS,thinking=False,
                      timeout=max(1,min(600,cfg['deadline_epoch']-t0-5)))
    if result.get('usage',{}).get('completion_tokens',0)<=0:
        raise RuntimeError('Setup inference probe generated no tokens')
    report={'task_id':tid,'vision':bool(cfg.get('vision')),'usage':result['usage'],
            'seconds':time.time()-t0,'status':'passed'}
    atomic_json(work/'inference-probe.json',report)
    print('Native inference probe passed: '+json.dumps(report),flush=True)
    # A short generation alone cannot detect broken function-call formatting.
    # Exercise the actual submit/parser/sandbox path with a synthetic problem.
    from .sandbox import Sandbox
    probe_task={'train':[{'input':[[1,2],[3,4]],'output':[[2,1],[4,3]]}],
                'test':[{'input':[[5,6,7]]}]}
    result=client.chat([{'role':'user','content':
        'Call submit with a complete standalone Python function named transform(grid) '
        'that reverses every row of its input. Do not add any other transformations.'}],
        max_tokens=256,seed=1702,tools=[t for t in TOOLS if t['function']['name']=='submit'],
        force='submit',thinking=False,timeout=max(1,min(300,cfg['deadline_epoch']-time.time()-5)))
    atomic_json(work/'tool-probe.json',result)
    print('Native tool probe response: '+json.dumps(result)[:6000],flush=True)
    directory=work/'probe-sandbox';directory.mkdir(exist_ok=True)
    sandbox=Sandbox(probe_task,str(directory))
    passed=False
    try:
        for call in result['calls']:
            function=call.get('function',{})
            args=function.get('arguments',{})
            if isinstance(args,str):
                try:args=json.loads(args)
                except ValueError:continue
            if not isinstance(args,dict):continue
            if function.get('name')=='submit' and isinstance(args.get('code'),str):
                candidate,_=sandbox.verify(args['code'])
                passed=candidate['n_ok']==1 and candidate['test']==[[[7,6,5]]]
                if passed:break
    finally:sandbox.close()
    if not passed:
        print('Native tool probe failed: '+json.dumps(result)[:6000],flush=True)
        raise RuntimeError('Native submit/tool/sandbox protocol probe failed; see tool-probe.json')
    print('Native submit/tool/sandbox protocol probe passed.',flush=True)


def main(cfg, installed=None):
    work=Path(cfg['work']);work.mkdir(parents=True,exist_ok=True)
    tasks=json.loads(Path(cfg['challenges']).read_text())
    path=work/'submission.json'
    atomic_json(path,fallback(tasks))
    procs=[];t0=time.time();status={'status':'starting','start_epoch':t0,
        'offline_guard_active':os.environ.get('ARC_OFFLINE_GUARD_ACTIVE')=='1'}
    try:
        procs,urls=start(cfg,work,cfg['deadline_epoch'],installed=installed)
        probe_inference(cfg,tasks,urls[0],work)
        status.update(status='running',setup_seconds=time.time()-t0)
        atomic_json(work/'runtime-status.json',status)
        solver=dict(cfg,output=str(work),base_urls=urls,model='arc-model')
        tokenizer=one(cfg['model_glob']).parent/'tokenizer.json'
        if tokenizer.is_file():solver['tokenizer_json']=str(tokenizer)
        # Inference entry never reads evaluation solutions. Score separately.
        solver.pop('solutions',None)
        summary=run(solver,recovery=getattr(procs,'recover',None))
        status['server_restarts']=getattr(procs,'restarts',[])
        if cfg.get('program_symmetries'):
            from .equivariance import postprocess
            post_deadline=min(time.time()+180,cfg['deadline_epoch']+600)
            status['postprocess']=postprocess(tasks,work,post_deadline)
        status.update(status='complete',elapsed_seconds=time.time()-t0,summary=summary)
    except BaseException:
        status.update(status='failed',elapsed_seconds=time.time()-t0,error=traceback.format_exc())
        print(status['error'],flush=True)
    finally:
        stop(procs)
        status['server_restarts']=getattr(procs,'restarts',[])
        atomic_json(work/'runtime-status.json',status)
        # A task-id subset run (holdout measurements) writes only its own tasks;
        # validate those instead of replacing the predictions with the fallback.
        selected={t:tasks[t] for t in cfg['task_ids']} if cfg.get('task_ids') else tasks
        try:
            sub=json.loads(path.read_text());validate_submission(selected,sub)
        except Exception:
            atomic_json(path,fallback(selected))
            status.update(submission_repaired=True)
            atomic_json(work/'runtime-status.json',status)
    return status


if __name__=='__main__':
    main(json.loads(Path(sys.argv[1]).read_text()))
