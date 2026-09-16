#!/usr/bin/env python3
"""Repair only the treatment's pre-STARTED command validation; do not dispatch."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from scripts.run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
OLD = 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v4'
NEW = 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5'
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v4'
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
RECEIPT = ROOT/'docs/experiments/opencode_c15_passive_candidate_treatment_v5_preparation_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = RUNS/f'{OLD}_prepared/bundle'
    bundle = RUNS/f'{NEW}_prepared/bundle'
    if bundle.parent.exists():
        raise FileExistsError(bundle.parent)
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=source,check=True)
    shutil.copytree(source,bundle,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo'))
    controller=bundle/'scripts/run_rlm_vision_pair.py'
    code=controller.read_text()
    old="    started = float(started_path.read_text())\n"
    if code.count(old)!=1:
        raise ValueError('treatment STARTED gate changed')
    code=code.replace(old,
        '    # The controller calls this once before QUEUED/STARTED to validate\n'
        '    # plan limits, then again after model readiness to launch inference.\n'
        '    if not started_path.is_file():\n'
        '        return run\n'
        +old,1)
    controller.write_text(code)
    compile(code,str(controller),'exec')
    plan_path=bundle/'PLAN.json'
    plan=json.loads(plan_path.read_text())
    if plan['run_id']!=OLD or plan['predecessor']!=str(REMOTE/CONTROL):
        raise ValueError('treatment identity changed')
    plan['run_id']=NEW
    plan['experiment']=NEW
    plan['remote_output']=str(REMOTE/NEW)
    plan['remote_bundle']=str(REMOTE/NEW/'bundle')
    plan['container']='arc-c15-passive-capture-20260914-v5'
    plan['dispatch_status']='prepared_not_dispatched'
    plan['comparison_scope']=(
        'Control v4 versus treatment v5: same protected public30/43 panel, model, '
        'serving, order, seed, c15, solver-facing prompt and one-hour clock. '
        'Treatment controller additionally defers absolute capture-cutoff '
        'calculation until STARTED; this is pre-inference lifecycle plumbing.'
    )
    plan_path.write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    (bundle/'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n'
        for p in sorted(bundle.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'
    ))
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=bundle,check=True)
    validate_bundle(bundle)
    changed=[]
    for p in sorted(bundle.rglob('*')):
        if p.is_file() and sha(p)!=sha(source/p.relative_to(bundle)):
            changed.append(p.relative_to(bundle).as_posix())
    if changed!=['PLAN.json','SHA256SUMS','scripts/run_rlm_vision_pair.py']:
        raise ValueError(f'unexpected treatment changes: {changed}')
    RECEIPT.write_text(json.dumps({
        'status':'prepared_not_dispatched_or_scored',
        'control_run_id':CONTROL,'failed_treatment_run_id':OLD,
        'new_treatment_run_id':NEW,'changed_files':changed,
        'controller_sha256':sha(controller),'manifest_sha256':sha(bundle/'SHA256SUMS'),
        'predecessor':plan['predecessor'],'query_labels_deployed':False,
        'reason':'Pre-STARTED command validation cannot read STARTED; compute capture cutoff at actual generation call.',
    },indent=2,sort_keys=True)+'\n')
    print(RECEIPT)


if __name__=='__main__':
    main()
