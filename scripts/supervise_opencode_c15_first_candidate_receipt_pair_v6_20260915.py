#!/usr/bin/env python3
from __future__ import annotations
import json,os,subprocess,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNS=['opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_control_seed20260919_20260915_v6','opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_treatment_seed20260919_20260915_v6']
STATUS=ROOT/'eval_out/opencode_c15_first_candidate_receipt_pair_v6_postprocess_status.json';RESULT=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_result_20260915.json'
def write(status,**extra):
 v={'schema':'opencode-c15-first-candidate-receipt-pair-v6-postprocess-v1','status':status,'updated_unix':time.time(),'run_ids':RUNS,**extra};STATUS.parent.mkdir(parents=True,exist_ok=True);q=STATUS.with_suffix('.json.tmp');q.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n');os.replace(q,STATUS)
def main():
 try:
  write('waiting_for_both_terminal_observers')
  while not all((ROOT/'eval_out'/r/'OBSERVER_TERMINAL.json').is_file() for r in RUNS):time.sleep(15)
  write('sealing_host_scored_pair')
  subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/report_opencode_c15_first_candidate_receipt_pair_v6_20260915.py')],cwd=ROOT,check=True)
  subprocess.run(['systemctl','--user','restart','arc-opencode-encoding-dashboard-20260905.service'],check=True)
  write('sealed_result_ready_for_decision',result_path=str(RESULT.relative_to(ROOT)))
 except Exception as exc:
  write('failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc());raise
if __name__=='__main__':main()
