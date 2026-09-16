import importlib.util,sys,tempfile,json,time,hashlib,os
from pathlib import Path
sys.dont_write_bytecode=True
b=Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910_prepared/bundle');sys.path[:0]=[str(b/'scripts'),str(b)]
spec=importlib.util.spec_from_file_location('salvage_runner',b/'scripts/run_rlm_vision_pair.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as t:
 root=Path(t);out=root/'text';(out/'pilot').mkdir(parents=True);start=time.time()-1000
 for name,delta,grid in [('early',980,[[1]]),('late',995,[[9]])]:
  p=root/'cp'/'snapshots'/name;p.mkdir(parents=True)
  vals={'submission':{'x':[{'attempt_1':grid,'attempt_2':[]}]},'manifest':{'selection_uses_query_labels':False},'receipt':{'run_id':'test','submission_durable_unix':start+delta,'submission_path':str(p/'submission.json')}}
  hashes={}
  for k,v in vals.items():
   raw=json.dumps(v).encode();(p/(k+'.json')).write_bytes(raw);hashes[k+'_sha256']=hashlib.sha256(raw).hexdigest()
  (p/'COMPLETE.json').write_text(json.dumps(hashes));os.utime(p/'COMPLETE.json',(start+delta,start+delta))
 (out/'pilot/submission.json').write_text(json.dumps({'x':[{'attempt_1':[[0]],'attempt_2':[[0]]}]}))
 (out/'pilot/records.json').write_text(json.dumps({'records':[{'task_id':'x','test_index':0,'submission_candidate_available':True}]}))
 r=m.freeze_candidate_checkpoint({'run_id':'test','solver_startup_inclusive_cutoff_seconds':990},{'checkpoint_root':root/'cp'},b,out,start,reason='test')
 got=json.loads(Path(r['combined_submission']['path']).read_text());assert got=={'x':[{'attempt_1':[[0]],'attempt_2':[[1]]}]},got
 assert 'early' in r['combined_submission']['path'];assert not (root/'cp/snapshots/late/combined_submission.json').exists()
print(json.dumps({'durable_pre_cutoff_only':True,'legitimate_zero_grid_preserved':True,'distinct_side_second_answer':True,'late_checkpoint_censored':True}))
