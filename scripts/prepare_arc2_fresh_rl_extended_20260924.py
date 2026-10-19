#!/usr/bin/env python3
"""Freeze a reviewed long continuation without importing unrelated workspace edits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

from prepare_thinkingcap_eval_bundle_20260923 import sha, write_sums
from rlvr_fresh_policy import verify_manifest

REPO = Path(__file__).resolve().parents[1]
PARENT = Path('/media/jcole75/8T/arc2026-runs/arc2_fresh_rl_eval_r72_20260924_prepared/bundle')
PARENT_SHA = '9f23ade828d071cb403cf3405c11a1117966189ce814a1be22aecf70189d1fcf'
REVIEWED_MODULES = ('run_arc2_fresh_rl_pilot_20260924.py',
                    'run_arc2_fresh_rl_extended_20260924.py')


def prepare(output):
    output = Path(output).resolve()
    verify_manifest(PARENT, PARENT_SHA)
    if output.exists():
        raise FileExistsError('Never overwrite a prepared attempt: '+str(output))
    shutil.copytree(PARENT, output, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in REVIEWED_MODULES:
        shutil.copy2(REPO/'scripts'/name, output/'rlvr'/name)
    write_sums(output, 'SHA256SUMS')
    verify_manifest(output)
    changed = sorted(str(p.relative_to(output)) for p in output.rglob('*')
        if p.is_file() and (not (PARENT/p.relative_to(output)).is_file()
                           or sha(p) != sha(PARENT/p.relative_to(output))))
    if changed != sorted(['SHA256SUMS']+['rlvr/'+n for n in REVIEWED_MODULES]):
        raise ValueError('Unexpected frozen bundle changes: '+repr(changed))
    receipt = {'status':'PREPARED_NOT_DISPATCHED', 'observed_unix':time.time(),
        'bundle_sha256':sha(output/'SHA256SUMS'), 'parent_bundle_sha256':PARENT_SHA,
        'changed':changed, 'initial_updates_required':8, 'segment_target_updates':32,
        'planned_total_updates':64, 'next_full_evaluation_at':32,
        'max_groups_per_update':4, 'optimizer_reset':False,
        'authorization':'User September 24: check things over again for any bugs or issues and continue training much longer.',
        'prior_eight_update_contracts_preserved':True,
        'cpu_admission_and_live_gpu_verification_still_required':True}
    (output.parent/'PREPARATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    prepare(parser.parse_args().output)
