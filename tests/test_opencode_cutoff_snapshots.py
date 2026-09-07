from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_opencode_cutoff_snapshots import curve,points


def test_cutoff_uses_global_start_and_task_macro():
    gold={'a':[[[1]]],'b':[[[2]],[[3]]]}
    output={'a':[{'attempt_1':[[1]],'attempt_2':[]}],
            'b':[{'attempt_1':[[2]],'attempt_2':[]},{'attempt_1':[],'attempt_2':[]}]}
    result=curve([{'observed_unix':750,'submission':output}],gold,['a','b'],100,[600,700])
    assert result[0]['task_macro']==0
    assert result[1]['task_macro']==0.75
    assert result[1]['query_hits']==2
    with pytest.raises(ValueError,match='query count'):
        points({'a':output['a'],'b':[]},gold,['a','b'])
