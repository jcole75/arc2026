#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=Path('/media/jcole75/8T/arc2026-runs/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v4_prepared/bundle')
RUN='arcgentica_qwen38_nvfp4_80a900e0_terminal_capture_20260915_v6'
DEST=Path('/media/jcole75/8T/arc2026-runs')/f'{RUN}_prepared'/'bundle'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=SRC,check=True)
 if DEST.exists(): raise FileExistsError(DEST)
 shutil.copytree(SRC,DEST,ignore=shutil.ignore_patterns('SHA256SUMS','PLAN.json','__pycache__'))
 challenges=json.loads((SRC/'challenges.json').read_text())
 (DEST/'challenges.json').write_text(json.dumps({'80a900e0':challenges['80a900e0']},separators=(',',':'))+'\n')
 proxy=r'''#!/usr/bin/env python3
import argparse,hashlib,http.client,json,os,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
class Handler(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 def do_GET(self): self.forward()
 def do_POST(self): self.forward()
 def forward(self):
  started=time.time_ns(); root=self.server.output/f'{started}-{os.getpid()}-{self.connection.fileno()}'
  root.mkdir(parents=True,exist_ok=False)
  length=int(self.headers.get('Content-Length','0')); body=self.rfile.read(length)
  (root/'request.body').write_bytes(body)
  (root/'request.meta.json').write_text(json.dumps({'method':self.command,'path':self.path,'started_ns':started,'headers':dict(self.headers)},indent=2,sort_keys=True)+'\n')
  try:
   headers={k:v for k,v in self.headers.items() if k.lower() not in {'host','connection','content-length','accept-encoding'}}
   headers['Content-Length']=str(len(body)); headers['Accept-Encoding']='identity'
   conn=http.client.HTTPConnection(self.server.upstream.hostname,self.server.upstream.port,timeout=600)
   conn.request(self.command,self.path,body=body,headers=headers); response=conn.getresponse(); data=response.read()
   (root/'response.body').write_bytes(data)
   (root/'response.meta.json').write_text(json.dumps({'status':response.status,'reason':response.reason,'headers':response.getheaders(),'finished_ns':time.time_ns(),'sha256':hashlib.sha256(data).hexdigest()},indent=2,sort_keys=True)+'\n')
   self.send_response(response.status,response.reason)
   for k,v in response.getheaders():
    if k.lower() not in {'connection','content-length','content-encoding','transfer-encoding'}: self.send_header(k,v)
   self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data); conn.close()
  except BaseException as exc:
   (root/'proxy_error.txt').write_text(repr(exc)+'\n'); self.send_error(502,repr(exc))
 def log_message(self,*args): pass
def main():
 p=argparse.ArgumentParser(); p.add_argument('--listen',type=int,required=True); p.add_argument('--upstream',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
 server=ThreadingHTTPServer(('127.0.0.1',a.listen),Handler); server.upstream=urlsplit(a.upstream); server.output=a.output; server.serve_forever()
if __name__=='__main__': main()
'''
 (DEST/'capture_proxy.py').write_text(proxy); (DEST/'capture_proxy.py').chmod(0o755)
 docker=(DEST/'Dockerfile').read_text().replace('COPY run_pilot.py /opt/run_pilot.py\n','COPY run_pilot.py /opt/run_pilot.py\nCOPY capture_proxy.py /opt/capture_proxy.py\n')
 (DEST/'Dockerfile').write_text(docker)
 runner=(DEST/'run_remote.sh').read_text()
 runner=runner.replace('arcgentica-qwen38-model-v4','arcgentica-qwen38-model-v6').replace('arcgentica-qwen38-agent-v4','arcgentica-qwen38-agent-v6').replace('arcgentica-qwen38-v4','arcgentica-qwen38-v6').replace('arcgentica-qwen38:v4','arcgentica-qwen38:v6')
 runner=runner.replace('/lambda/nfs/east-3/arc2026-drm/runs/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v4',f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN}')
 old='"python -m application.main --inference-endpoint http://$model_container:8042/v1/chat/completions'
 new='"python /opt/capture_proxy.py --listen 18042 --upstream http://$model_container:8042 --output /output/http_capture > /output/proxy.log 2>&1 & proxy=\\$!; python -m application.main --inference-endpoint http://127.0.0.1:18042/v1/chat/completions'
 if old not in runner: raise ValueError('agent command marker missing')
 runner=runner.replace(old,new).replace('--concurrency 6 --max-num-agents 2','--concurrency 1 --max-num-agents 2').replace('kill \\$server 2>/dev/null || true','kill \\$server \\$proxy 2>/dev/null || true')
 (DEST/'run_remote.sh').write_text(runner); (DEST/'run_remote.sh').chmod(0o755)
 plan={'schema':'arcgentica-terminal-capture-v1','run_id':RUN,'status':'prepared_not_dispatched_or_scored','purpose':'Post-hoc single-task contract diagnostic of the second-round 16,384-token failure selected by GPT-6 Pro. Not an efficacy panel.','predecessor':'arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v5','task_ids':['80a900e0'],'task_count':1,'query_labels_deployed':False,'model':'Qwen3.8-27B NVFP4','model_id':'local/qwen38-nvfp4','concurrency':1,'attempts_per_task':1,'max_agents_per_task':2,'max_agent_tokens':32768,'max_round_tokens':16384,'max_agent_rounds':8,'external_budget_seconds':900,'capture':'exact provider-bound HTTP request and response body plus metadata','selection':'post-hoc diagnostic because v4 logged only a 229-token inspection response before an unlogged 16,384-token terminal failure; excluded from efficacy inference','panel_sha256':sha(DEST/'challenges.json')}
 (DEST/'PLAN.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 files=sorted(p for p in DEST.rglob('*') if p.is_file()); (DEST/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(DEST)}\n' for p in files))
 subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=DEST,check=True); subprocess.run(['bash','-n','run_remote.sh'],cwd=DEST,check=True)
 receipt=ROOT/'docs/experiments/arcgentica_qwen38_terminal_capture_v6_preparation_20260915.json'; receipt.write_text(json.dumps(plan|{'bundle':str(DEST),'manifest_sha256':sha(DEST/'SHA256SUMS')},indent=2,sort_keys=True)+'\n'); print(receipt)
if __name__=='__main__': main()
