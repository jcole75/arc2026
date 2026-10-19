import os,json,time,pathlib,subprocess,urllib.request,fcntl
root=pathlib.Path('/home/ubuntu/arc2026-staged/dots-speed-20260922'); root.mkdir(exist_ok=True)
lock=open('/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/gpu.lock','w')
(root/'status.json').write_text('{"status":"waiting_for_gpu_lock"}')
fcntl.flock(lock,fcntl.LOCK_EX)
if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip(): raise RuntimeError('GPU busy')
bin='/home/ubuntu/llama.cpp-dots3-58367713/build-cuda-sm90/bin'
model='/home/ubuntu/models/dots3-note-prev-iq2xs-b5e996be/dots-studio_dots3-note-prev-IQ2_XS/dots-studio_dots3-note-prev-IQ2_XS-00001-of-00003.gguf'
source=pathlib.Path('/home/ubuntu/arc2026-staged/dots3-note-iq2xs-opencode-smoke-nomtp-20260921/capture')
body=json.loads(next(source.glob('000001*/request.body')).read_text())
body.update(stream=False,max_tokens=32,temperature=0,seed=123)
results=[]
for name,kv,threads,ub in [('f16-t8-u512','f16',8,512),('q8-t8-u512','q8_0',8,512),('f16-t32-u128','f16',32,128)]:
 (root/'status.json').write_text(json.dumps({'status':'benchmarking','arm':name}))
 log=open(root/(name+'.log'),'w')
 env=dict(os.environ,LD_LIBRARY_PATH=bin,GGML_SCHED_DEBUG='1')
 cmd=[bin+'/llama-server','-m',model,'--host','127.0.0.1','--port','18089','--alias','dots3-note-iq2-xs','-c','16384','-np','1','-ngl','999','-fa','on','-ctk',kv,'-ctv',kv,'-b','2048','-ub',str(ub),'-t',str(threads),'--spec-type','none','--offline','--jinja','--no-webui','-lv','4']
 p=subprocess.Popen(cmd,env=env,stdout=log,stderr=log)
 try:
  for _ in range(120):
   if p.poll() is not None: raise RuntimeError('server exited')
   try:
    urllib.request.urlopen('http://127.0.0.1:18089/health',timeout=2);break
   except Exception: time.sleep(1)
  start=time.monotonic()
  req=urllib.request.Request('http://127.0.0.1:18089/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=650) as resp: data=json.load(resp)
  elapsed=time.monotonic()-start
  (root/(name+'.json')).write_text(json.dumps(data,indent=2))
  results.append({'arm':name,'seconds':elapsed,'usage':data.get('usage'),'timings':data.get('timings')})
 except Exception as e: results.append({'arm':name,'error':str(e)})
 finally:
  p.terminate()
  try:p.wait(timeout=20)
  except subprocess.TimeoutExpired:p.kill();p.wait()
  log.close()
 (root/'results.json').write_text(json.dumps(results,indent=2))
(root/'status.json').write_text('{"status":"complete"}')
