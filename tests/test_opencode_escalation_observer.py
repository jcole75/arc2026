import json
from pathlib import Path
import sys
from unittest.mock import patch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from observe_opencode_escalation import recorded_predictions,publish


def test_baseline_placeholders_are_not_teacher_predictions():
    submission={'a':[{'attempt_1':[[1]],'attempt_2':[[0]]}], 'b':[{'attempt_1':[[0]],'attempt_2':[[0]]}]}
    records=[{'task_id':'a','test_index':0,'attempt_1':[[1]],'attempt_1_source':'final_code','attempt_2':None}]
    assert recorded_predictions(submission,records)=={'a':[{'attempt_1':[[1]],'attempt_2':[]}]}
    records[0]['attempt_1']=[[2]]
    with pytest.raises(ValueError,match='differs'):recorded_predictions(submission,records)


def test_no_receipt_for_late_snapshot(tmp_path):
    with patch('observe_opencode_escalation.time.time',return_value=4601):
        assert publish(tmp_path,{},0,1000,{}) is None
    assert not list(tmp_path.glob('*.receipt.json'))
    with patch('observe_opencode_escalation.time.time',return_value=4599):
        result=publish(tmp_path,{},1,1000,{})
    assert result['observed_unix']==4599
