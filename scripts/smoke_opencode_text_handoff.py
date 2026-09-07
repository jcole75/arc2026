"""CPU-only two-phase handoff test using the real sandbox verifier."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','runtime','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--panel',choices=('development','confirmation'),default='development')
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    args.output.mkdir(parents=True)
    tasks={f'synthetic-{i}':{'train':[{'input':[[1,2]],'output':[[1,2]]}], 'test':[{'input':[[3,4]]}]} for i in range(16)}
    for name,value in [('challenges.json',tasks),('split.json',{'development_ids':list(tasks) if args.panel=='development' else [],'confirmation_ids':list(tasks) if args.panel=='confirmation' else []})]:
        (args.output/name).write_text(json.dumps(value))
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            context=json.loads(body['messages'][1]['content']);seen.append(context)
            value={'rule':'Copy every cell.','evidence':'Demonstrations match cell by cell.',
                   'rejected_alternative':'No change is demonstrated.','repair_reason':'First proposal.',
                   'program':'def transform(grid): return [row[:] for row in grid]'}
            payload=json.dumps({'model':'synthetic','choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}]}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    started=time.time()
    common=[sys.executable,str(args.bundle/'run_opencode_compact_policy.py'),
        '--challenges',str(args.output/'challenges.json'),'--split',str(args.output/'split.json'),
        '--runtime-bundle',str(args.runtime),'--model','synthetic','--base-url',f'http://127.0.0.1:{server.server_port}',
        '--started-unix',str(started),'--replicate','0','--panel',args.panel]
    subprocess.run(common+['--output',str(args.output/'teacher'),'--budget-seconds','900','--generation-only'],check=True)
    assert not list((args.output/'teacher').rglob('host_query_result.json'))
    assert not list((args.output/'teacher').rglob('host_query_inputs.json'))
    subprocess.run([sys.executable,str(args.bundle/'opencode_text_handoff.py'),'--teacher',str(args.output/'teacher'),
        '--challenges',str(args.output/'challenges.json'),'--started-unix',str(started),'--output',str(args.output/'handoff.json')],check=True)
    subprocess.run(common+['--output',str(args.output/'student'),'--text-handoff',str(args.output/'handoff.json')],check=True)
    server.shutdown()
    assert len(seen)==32
    assert all(set(c)=={'demonstrations','previous_program','training_feedback'} for c in seen[:16])
    assert all(set(c['teacher_text_handoff'])=={'rule','evidence'} for c in seen[16:])
    assert all('def transform' not in json.dumps(c['teacher_text_handoff']) for c in seen[16:])
    result=json.loads((args.output/'student/submission.json').read_text())
    assert all(rows[0]['attempt_1']==[[3,4]] for rows in result.values())
    final=json.loads((args.output/'student/COMPLETE.json').read_text())
    assert final['global_started_unix']==started and final['completed_unix']<started+3600
    receipt={'status':'PASS','requests':32,'teacher_query_executions':0,'text_handoff_coverage':16,
             'student_valid_deliveries':16,'shared_clock_verified':True,'gpu_used':False}
    (args.output/'SMOKE_PASS.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
