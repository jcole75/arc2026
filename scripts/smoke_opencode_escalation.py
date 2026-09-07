"""CPU-only real student verifier plus synthetic teacher publication smoke."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import time


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','runtime','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--panel',choices=('development','confirmation'),default='development')
    args=p.parse_args();root=args.output
    if root.exists():raise ValueError('refusing overwrite')
    root.mkdir(parents=True)
    tasks={f'synthetic-{i}':{'train':[{'input':[[1,2]],'output':[[1,2]]}],'test':[{'input':[[3,4]]}]} for i in range(16)}
    write(root/'challenges.json',tasks);write(root/'split.json',{'development_ids':list(tasks) if args.panel=='development' else [],'confirmation_ids':list(tasks) if args.panel=='confirmation' else []})
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            context=json.loads(body['messages'][1]['content'])
            assert set(context)=={'demonstrations','previous_program','training_feedback'}
            value={'rule':'Copy cells.','evidence':'All cells match.','rejected_alternative':'None supported.',
                'repair_reason':'First proposal.','program':'def transform(grid): return [row[:] for row in grid]'}
            raw=json.dumps({'model':'synthetic','choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}]}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    started=time.time()
    subprocess.run([sys.executable,str(args.bundle/'run_opencode_compact_policy.py'),'--challenges',str(root/'challenges.json'),
        '--split',str(root/'split.json'),'--runtime-bundle',str(args.runtime),'--output',str(root/'student/evaluation'),
        '--model','synthetic','--base-url',f'http://127.0.0.1:{server.server_port}',
        '--started-unix',str(started),'--replicate','0','--panel',args.panel,'--budget-seconds','1200'],check=True)
    server.shutdown()
    subprocess.run([sys.executable,str(args.bundle/'prepare_opencode_escalation.py'),'--student',str(root/'student/evaluation'),
        '--challenges',str(root/'challenges.json'),'--split',str(root/'split.json'),'--started-unix',str(started),
        '--output',str(root/'routing'),'--panel',args.panel],check=True,stdout=subprocess.DEVNULL)
    routing=json.loads((root/'routing/routing.json').read_text())
    assert len(routing['unresolved_slots'])==16
    observer=subprocess.Popen([sys.executable,str(args.bundle/'observe_opencode_escalation.py'),
        '--root',str(root),'--challenges',str(root/'challenges.json'),'--started-unix',str(started)])
    try:
        limit=time.monotonic()+15
        while not (root/'publication_observations/checkpoint_000000.receipt.json').exists():
            if observer.poll() is not None:raise RuntimeError('observer exited before initial receipt')
            if time.monotonic()>limit:raise TimeoutError('observer initial receipt')
            time.sleep(.1)
        publication={t:[{'attempt_1':[[0]],'attempt_2':[[0]]}] for t in tasks}
        records=[]
        for task in list(tasks)[:8]:
            publication[task][0]['attempt_1']=[[7,8]]
            records.append({'task_id':task,'test_index':0,'attempt_1':[[7,8]],'attempt_1_source':'synthetic_test_record','attempt_2':None})
        digest=hashlib.sha256(json.dumps(publication,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        write(root/'teacher/pilot/submission.json',publication)
        write(root/'teacher/pilot/records.json',{'records':records,'metadata':{'checkpoint_sequence':1,'last_checkpoint_submission_sha256':digest}})
        (root/'teacher/GENERATION_FROZEN').write_text('synthetic teacher publication frozen\n')
        assert observer.wait(timeout=15)==0
    finally:
        if observer.poll() is None:observer.terminate();observer.wait(timeout=10)
    result=json.loads((root/'submission.json').read_text())
    assert all(rows[0]['attempt_1']==[[3,4]] for rows in result.values())
    assert all(result[t][0]['attempt_2']==([[7,8]] if i<8 else []) for i,t in enumerate(tasks))
    receipts=[json.loads(p.read_text()) for p in (root/'publication_observations').glob('*.receipt.json')]
    assert len(receipts)==2 and all(r['observed_unix']<=started+3600 for r in receipts)
    write(root/'SMOKE_PASS.json',{'status':'PASS','student_real_sandbox_tasks':16,'teacher_synthetic_records':8,
        'preserved_student_first_slots':16,'filled_second_slots':8,'placeholder_slots_ignored':True,
        'scoreable_snapshots':2,'gpu_used':False,'real_teacher_inference_verified':False})
    print((root/'SMOKE_PASS.json').read_text())


if __name__=='__main__':main()
