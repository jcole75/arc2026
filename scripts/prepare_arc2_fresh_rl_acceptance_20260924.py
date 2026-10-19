#!/usr/bin/env python3
"""Preserve R59's harness and freeze only the audited fresh-RL dependencies."""
import argparse
import ast
import json
from pathlib import Path
import shutil

from prepare_thinkingcap_eval_bundle_20260923 import write_sums, sha
from rlvr_eval_policy import validate_evaluation_source
from rlvr_fresh_policy import PARENT_SHA, verify_manifest

REPO = Path(__file__).resolve().parents[1]
PARENT = Path('/media/jcole75/8T/arc2026-runs/arc2_second_answer_r59_20260924_prepared/bundle')
CHANGES = ('run_arc2_fresh_rl_acceptance_20260924.py','rlvr_fresh_policy.py',
    'rlvr_sampling.py','rlvr_policy_capture.py','rlvr_serving.py','rlvr_core.py',
    'rlvr_integrity.py','rlvr_harness_adaptation_update.py','rlvr_host_verifier.py',
    'export_arc2_lora_serving_namespace.py')


def prepare(output):
    verify_manifest(PARENT,PARENT_SHA)
    shutil.copytree(PARENT,output,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in CHANGES:
        shutil.copy2(REPO/'scripts'/name,output/'rlvr'/name)
    for path in output.rglob('*.py'):
        ast.parse(path.read_text())
    receipt = validate_evaluation_source(output/'harness')
    if sha(output/'harness/SOURCE_SHA256SUMS') != sha(PARENT/'harness/SOURCE_SHA256SUMS'):
        raise ValueError('fresh RL preparation unexpectedly changed the selected evaluator')
    write_sums(output,'SHA256SUMS')
    verify_manifest(output)
    receipt.update(status='PREPARED_NOT_GPU_ACCEPTED',parent_bundle_sha256=PARENT_SHA,
        bundle_sha256=sha(output/'SHA256SUMS'),target_optimizer_updates=1,
        changes=[str(p.relative_to(output)) for p in sorted(output.rglob('*')) if p.is_file()
            and (not (PARENT/p.relative_to(output)).exists() or sha(p)!=sha(PARENT/p.relative_to(output)))])
    (output.parent/'PREPARATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('output',type=Path)
    prepare(parser.parse_args().output)
