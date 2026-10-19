import json
from pathlib import Path
import pytest
from scripts.rlvr_prompt_presentation import inline_prompt, audit_presentation_capture, effective_server_command
from scripts.rlvr_eval_policy import evaluation_command
from src.modules.opencode_arc_runner import build_task_user_prompt


def task():
    return {'train':[{'input':[[1,0],[0,1]],'output':[[2,0],[0,2]]},
                     {'input':[[3,0,3]],'output':[[4,0,4]]}],
            'test':[{'input':[[5,0]],'output':[[9,9]]},{'input':[[6,0]]}]}


def test_boards_only_is_exact_native_rendering_and_never_exposes_query_labels():
    t = task()
    external = build_task_user_prompt({**t,'train':[]})
    inline = inline_prompt(external,t)
    assert inline == build_task_user_prompt(t)
    assert '99' not in inline
    assert inline.count('Test input 0') == inline.count('Test input 1') == 1
    assert 'do not spend an initial turn' not in inline.lower()


def test_actual_request_must_change_only_boards(tmp_path):
    t=task(); external=build_task_user_prompt({**t,'train':[]})
    root=tmp_path/'capture'; (root/'one').mkdir(parents=True)
    path=root/'one/forwarded_request.body'
    content='Fixed instructions.\n'+inline_prompt(external,t)+'\nFixed tail.'
    request={'tools':[{}],'messages':[{'role':'user','content':content}]}
    path.write_text(json.dumps(request))
    refs={'a':'Fixed instructions.\n'+external+'\nFixed tail.'}
    result=audit_presentation_capture(root,{'a':t},{'a':external},inline=True,control_users=refs)
    assert result['task_ids']==['a']
    request['messages'][0]['content'] += ' Changed instructions.'
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='beyond training boards'):
        audit_presentation_capture(root,{'a':t},{'a':external},inline=True,control_users=refs)


def test_command_changes_only_explicit_boards_flag():
    args=[Path('/run'),Path('/source'),Path('/entry'),Path('/python')]
    external=evaluation_command(*args,port=1234,seconds=3600)
    inline=evaluation_command(*args,port=1234,seconds=3600,inline_training_boards=True)
    assert inline==external+['--rlm-inline-training-boards-only']


def test_server_command_comparison_keeps_all_effective_settings():
    a=['docker','run','--name','a','--label','owner=a','--max-num-seqs','15']
    b=['docker','run','--name','b','--label','owner=b','--max-num-seqs','15']
    assert effective_server_command(a)==effective_server_command(b)
    b[-1]='16'
    assert effective_server_command(a)!=effective_server_command(b)
