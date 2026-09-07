import copy
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from opencode_selective_escalation import unresolved,preserve_and_merge


def test_route_missing_second_and_both_missing_preserve_valid():
    tasks={t:{'test':[{'input':[[0]]}]} for t in ('complete','one','empty')}
    student={'complete':[{'attempt_1':[[1]],'attempt_2':[[2]]}],
             'one':[{'attempt_1':[[3]],'attempt_2':[]}],
             'empty':[{'attempt_1':[],'attempt_2':[]}]}
    frozen=copy.deepcopy(student)
    assert set(unresolved(student,tasks))=={'one','empty'}
    teacher={'one':[{'attempt_1':[[3]],'attempt_2':[[4]]}],
             'empty':[{'attempt_1':[[5]],'attempt_2':[[6]]}]}
    result,replacements=preserve_and_merge(student,teacher,tasks)
    assert student==frozen and len(replacements)==3
    assert result['complete']==frozen['complete']
    assert result['one']==[{'attempt_1':[[3]],'attempt_2':[[4]]}]
    assert result['empty']==teacher['empty']
    with pytest.raises(ValueError,match='outside unresolved'):
        preserve_and_merge(student,{'complete':teacher['empty']},tasks)


def test_duplicate_or_invalid_teacher_output_does_not_fill():
    tasks={'x':{'test':[{'input':[[0]]}]}}
    student={'x':[{'attempt_1':[[3]],'attempt_2':[]}]}
    result,replacements=preserve_and_merge(student,{'x':[{'attempt_1':[[3]],'attempt_2':[[100]]}]},tasks)
    assert result==student and replacements==[]
