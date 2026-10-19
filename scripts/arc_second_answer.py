"""Optional second executable answer inside one existing task/run deadline.

No query predictions or labels enter the second model prompt. Both isolated
workspaces retain their evidence; a failed alternative cannot overwrite answer 1.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import time


def options(parser):
    import argparse
    parser.add_argument('--second-answer-phase', action=argparse.BooleanOptionalAction, default=False,
        help='Reserve bounded time for a second executable hypothesis; --no-second-answer-phase skips it entirely.')
    parser.add_argument('--second-answer-max-seconds', type=float, default=180,
        help='Maximum optional second-phase time, charged inside the existing deadline; zero disables it.')
    parser.add_argument('--second-answer-reserve-fraction', type=float, default=0.25,
        help='Maximum fraction of the task allowance reserved for the second answer.')


def configuration(args):
    enabled=bool(getattr(args,'second_answer_phase',False))
    maximum=float(getattr(args,'second_answer_max_seconds',180))
    fraction=float(getattr(args,'second_answer_reserve_fraction',0.25))
    if not math.isfinite(maximum) or maximum<0 or not math.isfinite(fraction) or not 0<fraction<=0.5:
        raise ValueError('second-answer budget must be finite, nonnegative, and reserve at most half the task')
    return enabled and maximum>0,maximum,fraction


def alternative_prompt(source):
    return ("\n\nOPTIONAL SECOND EXECUTABLE ANSWER\n"
        "The first phase is finished and its answer is preserved outside this workspace. "
        "Use this fresh workspace to investigate a different general transformation consistent with every training pair. "
        "The previous program below is a fallible hypothesis, not evidence of query correctness. "
        "Do not make arbitrary perturbations solely to force a difference. Write your alternative transform(grid) "
        "to solver.py and verify with unchanged tests.py. Query execution remains host-only; you receive no query outputs or labels. "
        "If the training examples support only the same rule, retain that conclusion rather than inventing a difference.\n"
        "PREVIOUS PROGRAM (source only):\n```python\n"+str(source or '# No runnable first program was delivered.')+"\n```\n")


def _phase_args(args, *, deadline, scratch_root):
    now=time.time(); remaining=deadline-now
    if remaining<60:
        raise ValueError('phase admission requires at least 60 seconds; never round a short window up')
    cloned=copy.copy(args)
    cloned.second_answer_phase=False
    cloned.scratch_root=Path(scratch_root)
    cloned.task_budget_seconds=remaining
    cloned.configured_task_budget_seconds=max(remaining,float(getattr(args,'configured_task_budget_seconds',remaining)))
    cloned.stop_at_unix=deadline
    cloned.no_task_timeout=False
    configured_rescue=max(0,float(getattr(args,'configured_no_write_rescue_timeout',getattr(args,'no_write_rescue_timeout',0)) or 0))
    reserve=min(configured_rescue,remaining/4)
    cloned.stage_timeout=min(float(getattr(args,'stage_timeout',float('inf'))),remaining-reserve)
    cloned.no_write_rescue_timeout=min(configured_rescue,max(0,remaining-cloned.stage_timeout))
    cloned.configured_no_write_rescue_timeout=configured_rescue
    cloned.scheduler_remaining_seconds_at_dispatch=remaining
    cloned.scheduler_deadline_clamped=True
    return cloned


def evaluate(task_id,task,query_specs,*,args,protocol):
    enabled,maximum,fraction=configuration(args)
    if not enabled:
        plain=copy.copy(args)
        plain.second_answer_phase=False
        return protocol.evaluate_code_only_task(task_id,task,query_specs,args=plain)
    if (not getattr(args,'prompt_only_test_inputs',False) or not getattr(args,'opencode_sandbox',False)
            or not getattr(args,'disable_direct_candidates',False)
            or not getattr(args,'disable_runtime_recovery',False)):
        raise ValueError('second executable answer requires sandboxed host-only queries and bounded code-only stages')
    if any(getattr(args,key,None) for key in ('early_source_queue','_completed_candidate_sink','pseudocode_handoff')):
        raise ValueError('second-answer phase has not been accepted with asynchronous candidate or pseudocode workflows')
    started=time.time()
    budget=protocol.validated_code_only_task_budget(args)
    if budget is None:
        raise ValueError('second-answer phase requires an explicit finite task budget')
    deadline=min(started+budget,float(getattr(args,'stop_at_unix',float('inf'))))
    remaining=deadline-started
    reserve=min(maximum,fraction*remaining)
    if reserve<60 or remaining-reserve<60:
        plain=copy.copy(args)
        plain.second_answer_phase=False
        rows=protocol.evaluate_code_only_task(task_id,task,query_specs,args=plain)
        for row in rows:
            row['second_answer']={'enabled':True,'attempted':False,'skip_reason':'insufficient_original_budget',
                                  'deadline_unix':deadline,'reserved_seconds':0}
        return rows
    root=Path(args.scratch_root)/'two_answers'/task_id
    first_args=_phase_args(args,deadline=deadline-reserve,scratch_root=root/'first')
    first=protocol.evaluate_code_only_task(task_id,task,query_specs,args=first_args)
    # Persist the original records before admitting phase two. No later write
    # changes these bytes, solver files, or candidate arrays.
    root.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(first,sort_keys=True,default=str).encode()
    (root/'FIRST_ANSWER.json').write_bytes(raw)
    receipt={'enabled':True,'attempted':False,'reserved_seconds':reserve,
             'first_deadline_unix':deadline-reserve,'deadline_unix':deadline,
             'first_records_sha256':hashlib.sha256(raw).hexdigest(),
             'first_records_path':str(root/'FIRST_ANSWER.json'),
             'selection_uses_query_labels':False,'promoted_indices':[]}
    source=first[0].get('solver_source_final') if first else None
    second=[]
    if min(maximum,deadline-time.time())<60:
        receipt['skip_reason']='remaining_deadline_below_60_seconds'
    else:
        second_deadline=min(deadline,time.time()+maximum)
        second_args=_phase_args(args,deadline=second_deadline,scratch_root=root/'second')
        second_args._second_answer_prompt_addendum=alternative_prompt(source)
        receipt.update(attempted=True,second_deadline_unix=second_deadline)
        try:
            second=protocol.evaluate_code_only_task(task_id,task,query_specs,args=second_args)
            receipt['second_records_path']=str(root/'SECOND_ANSWER.json')
            (root/'SECOND_ANSWER.json').write_text(json.dumps(second,sort_keys=True,default=str))
        except Exception as error:
            # Keep the completed answer while making infrastructure failure
            # explicit. An evaluation controller must reject this receipt.
            receipt['infrastructure_error']=repr(error)
    expected={int(s['test_index']) for s in query_specs}
    by_index={int(r['test_index']):r for r in second}
    structural=(len(second)==len(expected) and set(by_index)==expected
                and all(r.get('task_id')==task_id and (r.get('audit') or {}).get('protocol_clean')
                        and (r.get('audit') or {}).get('shared_solver_across_test_inputs') for r in second))
    if receipt['attempted'] and not structural:
        receipt.setdefault('infrastructure_error','second phase did not return one clean coherent task group')
    merged=copy.deepcopy(first)
    for row in merged:
        index=int(row['test_index']); other=by_index.get(index,{})
        candidate=other.get('attempt_1')
        if (structural and other.get('training_ok_final') and other.get('source_written')
                and protocol.valid_grid(candidate) and candidate!=row.get('attempt_1')
                and (row.get('attempt_2') is None or row.get('attempt_2')==row.get('attempt_1'))):
            row['attempt_2']=copy.deepcopy(candidate)
            row['attempt_2_source']='second_executable_answer'
            receipt['promoted_indices'].append(index)
        row['second_answer_record']=other or None
        row['seconds']=time.time()-started
    receipt['elapsed_seconds']=time.time()-started
    for row in merged:
        row['second_answer']=copy.deepcopy(receipt)
        row.setdefault('settings',{}).update(second_answer_phase=True,
            second_answer_max_seconds=maximum,second_answer_reserve_fraction=fraction)
    (root/'SECOND_ANSWER_RECEIPT.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    return merged
