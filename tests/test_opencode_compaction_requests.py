import json
import pytest
from scripts.prepare_opencode_compaction_requests import make_request, transform_contract, verify_manifest


def test_request_omits_query_inputs_and_outputs():
    task={'train':[{'input':[[1]],'output':[[2]]}],'test':[{'input':[[9,8]],'output':[[7,6]]}]}
    messages=make_request(task,'def transform(grid): return grid','def transform(grid): return [[2]]',{}, {})
    payload=json.loads(messages[1]['content'])
    assert payload['demonstrations']==task['train']
    assert 'test' not in payload
    assert '9,8' not in messages[1]['content']
    assert '7,6' not in messages[1]['content']


@pytest.mark.parametrize('source',['async def transform(grid): pass','def transform(grid,index): pass','def transform(grid): pass\ndef transform(grid): pass'])
def test_rejects_invalid_transform_contract(source):
    with pytest.raises(ValueError):transform_contract(source)


def test_manifest_rejects_traversal(tmp_path):
    (tmp_path/'SHA256SUMS').write_text('0'*64+'  ../unexpected\n')
    with pytest.raises(ValueError,match='unsafe'):verify_manifest(tmp_path)
