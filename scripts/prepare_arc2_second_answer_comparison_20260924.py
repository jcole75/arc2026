#!/usr/bin/env python3
"""Freeze only optional two-answer changes on the accepted R57 source."""
import argparse
import ast
import json
from pathlib import Path
import shutil

from prepare_thinkingcap_eval_bundle_20260923 import replace_once, write_sums, sha
from rlvr_eval_policy import validate_evaluation_source

REPO=Path(__file__).resolve().parents[1]
PARENT=Path('/media/jcole75/8T/arc2026-runs/arc2_prompt_boards_r57_20260924_prepared/bundle')
PARENT_SHA='0adbdc66dbdc50539ac6cf0ff4e1c0bd10a69c7698856b59f919aede20323959'


def prepare(output):
    if sha(PARENT/'SHA256SUMS') != PARENT_SHA:
        raise ValueError('unexpected R57 parent bundle')
    for line in (PARENT/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        if sha(PARENT/name) != expected:
            raise ValueError('parent file identity changed: '+name)
    shutil.copytree(PARENT,output,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    evaluator=output/'harness/scripts/eval_opencode_precommit_reconcile_arc2.py'
    text=evaluator.read_text()
    marker='    """Infer one executable transform and apply it to every test input in a task."""\n'
    text=replace_once(text,marker,marker+'''    if bool(getattr(args, 'second_answer_phase', False)):
        import arc_second_answer
        return arc_second_answer.evaluate(task_id, task, query_specs, args=args,
                                           protocol=sys.modules[__name__])
''')
    marker='    if atomic_commit_tool:\n        solver_prompt_used += "\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM\n'
    text=replace_once(text,marker,'''    if getattr(args, '_second_answer_prompt_addendum', None):
        solver_prompt_used += args._second_answer_prompt_addendum
'''+marker)
    marker='    parser.add_argument("--rlm-inline-training-boards-only",'
    text=replace_once(text,marker,'''    from arc_second_answer import options as second_answer_options
    second_answer_options(parser)
'''+marker)
    ast.parse(text);evaluator.write_text(text)
    scheduler=output/'harness/scripts/run_nvarc_opencode_fallback.py'
    text=scheduler.read_text()
    marker='    parser.add_argument("--rlm-inline-training-boards-only",'
    text=replace_once(text,marker,'''    from arc_second_answer import options as second_answer_options
    second_answer_options(parser)
'''+marker)
    marker='    return args\n'
    text=replace_once(text,marker,'''    if args.second_answer_phase and args.second_answer_max_seconds > 0 and (
        not args.single_code_only or args.airv_mode != 'single'
        or not args.prompt_only_test_inputs or not args.opencode_sandbox
        or not args.disable_direct_candidates or not args.disable_runtime_recovery
    ):
        parser.error('--second-answer-phase requires sandboxed code-only host-query execution')
    from arc_second_answer import configuration as second_answer_configuration
    second_answer_configuration(args)
'''+marker)
    ast.parse(text);scheduler.write_text(text)
    for name in ('arc_second_answer.py','rlvr_second_answer_audit.py','rlvr_eval_policy.py',
                 'run_arc2_model_comparison_20260923.py','run_arc2_second_answer_comparison_20260924.py'):
        shutil.copy2(REPO/'scripts'/name,output/'rlvr'/name)
    shutil.copy2(REPO/'scripts/arc_second_answer.py',output/'harness/scripts/arc_second_answer.py')
    for path in output.rglob('*.py'):
        ast.parse(path.read_text())
    receipt=validate_evaluation_source(output/'harness')
    write_sums(output/'harness','SOURCE_SHA256SUMS')
    write_sums(output,'SHA256SUMS')
    receipt.update(status='PREPARED_NOT_GPU_ACCEPTED',parent_bundle_sha256=PARENT_SHA,
        bundle_sha256=sha(output/'SHA256SUMS'),
        hypothesis='Optional second executable answer inside the same clock on the measured R57 board-policy winner.',
        changes=[str(p.relative_to(output)) for p in sorted(output.rglob('*')) if p.is_file()
                 and (not (PARENT/p.relative_to(output)).exists() or sha(p)!=sha(PARENT/p.relative_to(output)))])
    (output.parent/'PREPARATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    prepare(parser.parse_args().output)
