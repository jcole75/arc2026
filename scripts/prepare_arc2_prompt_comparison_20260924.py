#!/usr/bin/env python3
"""Freeze board-only presentation from R56; exclude unrelated mutable research code."""
import argparse
import json
from pathlib import Path
import shutil
from prepare_thinkingcap_eval_bundle_20260923 import replace_once, write_sums, sha
from rlvr_eval_policy import validate_evaluation_source

REPO=Path(__file__).resolve().parents[1]
OLD=Path('/media/jcole75/8T/arc2026-runs/arc2_rlvr_corrected_checkpoint74_r56_20260923_prepared/bundle')


def prepare(output,reference):
    if sha(OLD/'SHA256SUMS')!='6fd365902c6f39e3222f0e7a19c02a1db78ce2fee746a59255b0f92f1c83aae8':
        raise ValueError('wrong R56 source bundle')
    for line in (OLD/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        if sha(OLD/name)!=expected:
            raise ValueError('R56 source checksum mismatch')
    shutil.copytree(OLD,output,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    evaluator=output/'harness/scripts/eval_opencode_precommit_reconcile_arc2.py'
    text=evaluator.read_text()
    marker="    rlm_enabled = bool(getattr(args, 'rlm_training_context', False))\n"
    text=replace_once(text,marker,marker+'''    rlm_inline_training_boards_only = bool(getattr(args, "rlm_inline_training_boards_only", False))
    if rlm_inline_training_boards_only and (
        not getattr(args, "rlm_training_context", False) or not prompt_only_test_inputs
        or getattr(args, 'rlm_inline_training_prompt', False)
    ):
        raise ValueError('Board-only presentation requires RLM prompt-only queries and excludes the instruction-changing inline flag')
''')
    text=replace_once(text,"{'train': [], 'test': task.get('test', [])} if rlm_enabled else task",
        "{'train': [], 'test': task.get('test', [])} if rlm_enabled and not rlm_inline_training_boards_only else task")
    marker='            "prompt_only_test_inputs": prompt_only_test_inputs,\n'
    start=text.index('def evaluate_code_only_task(')
    end=text.index('\ndef ',start+1)
    portion=text[start:end]
    portion=replace_once(portion,marker,marker+'            "rlm_inline_training_boards_only": rlm_inline_training_boards_only,\n')
    text=text[:start]+portion+text[end:]
    marker='    parser.add_argument(\n        "--rlm-training-context",'
    text=replace_once(text,marker,'    parser.add_argument("--rlm-inline-training-boards-only", action="store_true", help="Include complete training boards without changing RLM instructions.")\n'+marker)
    evaluator.write_text(text)
    scheduler=output/'harness/scripts/run_nvarc_opencode_fallback.py'
    text=scheduler.read_text()
    marker="    parser.add_argument('--rlm-training-context', action='store_true',"
    text=replace_once(text,marker,'    parser.add_argument("--rlm-inline-training-boards-only", action="store_true", help="Include complete training boards without changing RLM instructions.")\n'+marker)
    marker='    return args\n'
    text=replace_once(text,marker,'''    if args.rlm_inline_training_boards_only and (
        not args.rlm_training_context or not args.prompt_only_test_inputs
    ):
        parser.error("board-only presentation requires RLM prompt-only inputs and excludes the legacy inline flag")
'''+marker)
    for spaces in (8,12):
        indent=' '*spaces
        marker='\n'+indent+'**protocol.early_source_prompt_identity(args),\n'
        text=replace_once(text,marker,marker+indent+'"rlm_inline_training_boards_only": bool(getattr(args, "rlm_inline_training_boards_only", False)),\n')
    scheduler.write_text(text)
    for name in ('rlvr_eval_policy.py','rlvr_eval_capture.py','rlvr_prompt_presentation.py',
                 'run_arc2_model_comparison_20260923.py','run_arc2_prompt_comparison_20260924.py'):
        shutil.copy2(REPO/'scripts'/name,output/'rlvr'/name)
    shutil.copy2(reference,output/'REFERENCE.json')
    receipt=validate_evaluation_source(output/'harness')
    write_sums(output/'harness','SOURCE_SHA256SUMS')
    write_sums(output,'SHA256SUMS')
    receipt.update(bundle_sha256=sha(output/'SHA256SUMS'),parent_bundle_sha256=sha(OLD/'SHA256SUMS'),
        hypothesis='Only add complete training input/output boards; no instruction, tool, sampling, rescue or compaction change.',
        changes=[str(p.relative_to(output)) for p in sorted(output.rglob('*')) if p.is_file()
                 and (not (OLD/p.relative_to(output)).exists() or sha(p)!=sha(OLD/p.relative_to(output)))])
    (output.parent/'PREPARATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('reference',type=Path)
    args=p.parse_args();prepare(args.output,args.reference)
