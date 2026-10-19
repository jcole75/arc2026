import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import arc_second_answer as phase


def arguments(tmp_path,**changes):
    values=dict(second_answer_phase=True,second_answer_max_seconds=180,
        second_answer_reserve_fraction=.25,task_budget_seconds=600,
        configured_task_budget_seconds=600,stop_at_unix=1600,stage_timeout=450,
        configured_no_write_rescue_timeout=float('inf'),no_write_rescue_timeout=150,
        scratch_root=tmp_path,prompt_only_test_inputs=True,opencode_sandbox=True,
        disable_direct_candidates=True,disable_runtime_recovery=True)
    return SimpleNamespace(**{**values,**changes})


def record(value):
    return dict(task_id='a',test_index=0,attempt_1=[[value]],attempt_2=None,
                training_ok_final=True,source_written=True,solver_source_final='def transform(grid): return [[1]]',
                audit={'protocol_clean':True,'shared_solver_across_test_inputs':True})


def runner(monkeypatch,clock,calls,second=None,error=None):
    monkeypatch.setattr(phase.time,'time',lambda:clock[0])
    def execute(tid,task,specs,*,args):
        calls.append(copy.copy(args))
        clock[0]+=20
        if len(calls)==2 and error:
            raise error
        return copy.deepcopy([record(1)] if len(calls)==1 else second or [record(2)])
    return SimpleNamespace(evaluate_code_only_task=execute,
        validated_code_only_task_budget=lambda args:args.task_budget_seconds,
        valid_grid=lambda value:isinstance(value,list) and bool(value))


def run(args,protocol):
    return phase.evaluate('a',{'train':[{'input':[[0]],'output':[[1]]}],
        'test':[{'input':[[3]],'output':[[8]]}]},[{'test_index':0}],args=args,protocol=protocol)


@pytest.mark.parametrize('changes',[{'second_answer_phase':False},{'second_answer_max_seconds':0}])
def test_skip_switch_makes_exactly_one_unchanged_call(tmp_path,monkeypatch,changes):
    calls=[];protocol=runner(monkeypatch,[1000],calls)
    output=run(arguments(tmp_path,**changes),protocol)
    assert output==[record(1)] and len(calls)==1
    assert not calls[0].second_answer_phase
    assert not (tmp_path/'two_answers').exists()


def test_second_answer_preserves_first_and_obeys_existing_clock(tmp_path,monkeypatch):
    calls=[];protocol=runner(monkeypatch,[1000],calls)
    output=run(arguments(tmp_path),protocol)
    row=output[0]
    assert row['attempt_1']==[[1]] and row['attempt_2']==[[2]]
    assert row['second_answer']['reserved_seconds']==150
    assert calls[0].stop_at_unix==1450 and calls[1].stop_at_unix==1200
    assert calls[0].scratch_root!=calls[1].scratch_root
    assert all(c.stop_at_unix<=1600 and not c.second_answer_phase for c in calls)
    assert row['second_answer']['promoted_indices']==[0]
    assert '[[8]]' not in calls[1]._second_answer_prompt_addendum
    saved=json.loads(Path(row['second_answer']['first_records_path']).read_text())
    assert saved==[record(1)]


@pytest.mark.parametrize('second',[[record(1)],[{**record(2),'training_ok_final':False}]])
def test_duplicate_or_unverified_second_does_not_fill_slot(tmp_path,monkeypatch,second):
    calls=[];protocol=runner(monkeypatch,[1000],calls,second=second)
    row=run(arguments(tmp_path),protocol)[0]
    assert row['attempt_1']==[[1]] and row['attempt_2'] is None


def test_second_failure_preserves_first_but_is_not_silent(tmp_path,monkeypatch):
    calls=[];protocol=runner(monkeypatch,[1000],calls,error=ValueError('bad configuration'))
    row=run(arguments(tmp_path),protocol)[0]
    assert row['attempt_1']==[[1]] and row['attempt_2'] is None
    assert 'bad configuration' in row['second_answer']['infrastructure_error']
    from scripts.rlvr_eval_policy import audit_evaluation_records
    with pytest.raises(ValueError,match='second-answer'):
        audit_evaluation_records({'a':{'test':[{}]}},[row])


def test_short_dispatch_does_not_round_up_or_make_second_call(tmp_path,monkeypatch):
    calls=[];protocol=runner(monkeypatch,[1000],calls)
    row=run(arguments(tmp_path,task_budget_seconds=90,stop_at_unix=1090),protocol)[0]
    assert len(calls)==1 and calls[0].task_budget_seconds==90
    assert calls[0].second_answer_phase is False
    assert row['second_answer']['skip_reason']=='insufficient_original_budget'


def test_optional_phase_does_not_admit_unbounded_work(tmp_path,monkeypatch):
    calls=[];protocol=runner(monkeypatch,[1000],calls)
    protocol.validated_code_only_task_budget=lambda args:None
    with pytest.raises(ValueError,match='finite task budget'):
        run(arguments(tmp_path),protocol)
    assert not calls


def test_cli_has_explicit_off_switch():
    parser=argparse.ArgumentParser();phase.options(parser)
    assert not parser.parse_args([]).second_answer_phase
    assert parser.parse_args(['--second-answer-phase']).second_answer_phase
    assert not parser.parse_args(['--second-answer-phase','--no-second-answer-phase']).second_answer_phase
