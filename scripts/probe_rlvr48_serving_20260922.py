"""Bounded request throughput and tool-call smoke; no ARC score claims."""
import concurrent.futures,json,pathlib,time,urllib.request,sys
out=pathlib.Path(sys.argv[1]);out.mkdir(exist_ok=True)
url='http://127.0.0.1:18081/v1/chat/completions'
def call(i,n,tool=False):
 body=dict(model='qwen38-nvfp4',messages=[dict(role='user',content=(f'Request {i}. '+('Call write_solver with Python source defining transform(grid) that returns a copy of its input.' if tool else 'Write a concise Python ARC grid utility library for connected components, cropping and rotations. Explain decisions as needed.')))],max_tokens=1024 if tool else 512,temperature=0.6,top_p=0.95,seed=2026092201+i,chat_template_kwargs={'enable_thinking':True})
 if tool:body['tools']=[dict(type='function',function=dict(name='write_solver',description='Save Python solver source',parameters=dict(type='object',properties=dict(source=dict(type='string')),required=['source']))) ]
 start=time.monotonic()
 try:
  with urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=180) as r:d=json.load(r)
  return dict(index=i,seconds=time.monotonic()-start,response=d)
 except Exception as e:return dict(index=i,seconds=time.monotonic()-start,error=str(e))
report=[]
for n in [1,8,15]:
 start=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:rows=list(ex.map(lambda i:call(i,n),range(n)))
 seconds=time.monotonic()-start;tokens=sum(r.get('response',{}).get('usage',{}).get('completion_tokens',0) for r in rows)
 report.append(dict(concurrency=n,wall_seconds=seconds,completion_tokens=tokens,aggregate_tokens_per_second=tokens/seconds,requests=rows))
 (out/'THROUGHPUT.json').write_text(json.dumps(report,indent=2));print(n,seconds,tokens/seconds,flush=True)
rows=[call(101,1,True),call(102,1,True)]
(out/'TOOLS.json').write_text(json.dumps(rows,indent=2))
(out/'COMPLETE.json').write_text(json.dumps(dict(completed_unix=time.time(),scope='short synthetic serving probe; not ARC accuracy or long-context throughput'),indent=2))
