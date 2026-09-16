#!/usr/bin/env python3
"""Wait for and seal the solver-diff feasibility run."""
from __future__ import annotations
import json,os,subprocess,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN_ID='opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v5'
STATUS=ROOT/'eval_out/opencode_second_guess_diff_30min_v5_postprocess_status.json'
RESULT=ROOT/'docs/experiments/opencode_second_guess_diff_30min_v5_result_20260915.json'
def write(status:str,**extra):
    value={'schema':'opencode-second-guess-diff-30min-postprocess-v5','status':status,'updated_unix':time.time(),'run_id':RUN_ID,**extra}
    STATUS.parent.mkdir(parents=True,exist_ok=True); tmp=STATUS.with_suffix('.json.tmp'); tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n'); os.replace(tmp,STATUS)
def main():
    try:
        write('waiting_for_terminal_observer')
        while not (ROOT/'eval_out'/RUN_ID/'OBSERVER_TERMINAL.json').is_file(): time.sleep(15)
        write('sealing_host_scored_mechanism_result')
        subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/report_opencode_second_guess_diff_30min_v5_20260915.py')],cwd=ROOT,check=True)
        subprocess.run(['systemctl','--user','restart','arc-opencode-encoding-dashboard-20260905.service'],check=True)
        write('sealed_result_ready_for_decision',result_path=str(RESULT.relative_to(ROOT)))
    except Exception as exc:
        write('failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()); raise
if __name__=='__main__': main()
