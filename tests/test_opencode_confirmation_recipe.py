from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from freeze_opencode_confirmation_policy import recipe


def test_confirmation_controls_follow_selected_policy():
    student={'escalation_student_policy':'adapter-14'};teacher={'selected_checkpoint':'7'}
    candidate,control=recipe('teacher-7',student,teacher)
    assert candidate['checkpoint']=='7' and control['checkpoint'] is None and control['model']=='teacher'
    candidate,control=recipe('escalation-selective-escalation',student,teacher)
    assert candidate['kind']=='cascade' and control=={'kind':'compact','model':'student','checkpoint':'14'}
    candidate,control=recipe('fallback-27b-fallback',student,teacher)
    assert candidate['model']=='teacher' and control['checkpoint']=='7'
    candidate,control=recipe('student-text-handoff',student,teacher)
    assert candidate['kind']=='handoff' and control['checkpoint'] is None
    with pytest.raises(ValueError,match='unknown'):recipe('unregistered-policy',student,teacher)
    teacher['selected_checkpoint']=None
    with pytest.raises(ValueError,match='absent'):recipe('fallback-27b-fallback',student,teacher)
