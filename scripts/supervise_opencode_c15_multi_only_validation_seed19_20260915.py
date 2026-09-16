#!/usr/bin/env python3
"""Wait for the seed-19 validation pair, seal it, and refresh the dashboard."""
from __future__ import annotations
import json, os, subprocess, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1'
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1'
STATUS = ROOT / 'eval_out/opencode_c15_multi_only_validation_seed19_postprocess_status.json'
RESULT = ROOT / 'docs/experiments/opencode_c15_multi_only_validation_seed19_result_20260915.json'

def write(status: str, **extra) -> None:
    value={'schema':'opencode-c15-multi-only-validation-seed19-postprocess-v1','status':status,
           'updated_unix':time.time(),'treatment_run_id':TREATMENT,'control_run_id':CONTROL,**extra}
    STATUS.parent.mkdir(parents=True,exist_ok=True); tmp=STATUS.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n'); os.replace(tmp,STATUS)

def main() -> None:
    try:
        write('waiting_for_both_terminal_observers')
        while not all((ROOT/'eval_out'/rid/'OBSERVER_TERMINAL.json').is_file() for rid in (TREATMENT,CONTROL)):
            time.sleep(15)
        write('sealing_host_scored_validation_pair')
        subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/report_opencode_c15_multi_only_validation_seed19_20260915.py')],cwd=ROOT,check=True)
        subprocess.run(['systemctl','--user','restart','arc-opencode-encoding-dashboard-20260905.service'],check=True)
        write('sealed_result_ready_for_decision',result_path=str(RESULT.relative_to(ROOT)))
    except Exception as exc:
        write('failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()); raise

if __name__ == '__main__': main()
