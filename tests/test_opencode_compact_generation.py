import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_opencode_compact_policy import parse_response


def response(program='def transform(grid): return [row[:] for row in grid]'):
    value={key:'Supported by demonstrations.' for key in ('rule','evidence','rejected_alternative','repair_reason')}
    value['program']=program
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(value)}}]}


def test_contract_rejects_incomplete_or_async_program():
    assert parse_response(response())[0].startswith('def transform')
    incomplete=response();incomplete['choices'][0]['finish_reason']='length'
    with pytest.raises(ValueError,match='nonterminal'):
        parse_response(incomplete)
    with pytest.raises(ValueError,match='synchronous'):
        parse_response(response('async def transform(grid): return grid'))
