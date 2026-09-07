import copy
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_opencode_confirmation_panel import select_inputs


def test_reserved_ids_and_label_exclusion():
    source={str(i):{'train':[{'input':[[1]],'output':[[1]]}],'test':[{'input':[[2]]}]} for i in range(18)}
    split={'confirmation_ids':[str(i) for i in range(16)],'development_ids':['16'],'training_pool_ids':['17']}
    result=select_inputs(source,split)
    assert list(result)==split['confirmation_ids'] and set(result).isdisjoint({'16','17'})
    bad=copy.deepcopy(source);bad['0']['test'][0]['output']=[[2]]
    with pytest.raises(ValueError,match='query labels'):select_inputs(bad,split)
    split['training_pool_ids'].append('0')
    with pytest.raises(ValueError,match='overlap'):select_inputs(source,split)
