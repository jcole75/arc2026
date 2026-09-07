import json
import hashlib
import io
import pytest
from scripts.generate_opencode_compact_explanations import validate_explanation


def message(**changes):
    fields=dict(rule='Crop the marked object.',evidence='The demonstrations preserve its shape.',
                rejected_alternative='Ambiguous beyond the supplied examples.',repair_reason='The previous crop boundary was incorrect.')
    fields.update(changes)
    return {'content':json.dumps(fields)}


def test_explanation_has_bounded_schema_and_no_tools():
    explanation,words=validate_explanation(message())
    assert words<250 and explanation['rule']
    with pytest.raises(ValueError,match='cap'):validate_explanation(message(rule='word '*251))
    bad=message();bad['tool_calls']=[{'name':'execute'}]
    with pytest.raises(ValueError,match='tools'):validate_explanation(bad)
    with pytest.raises(ValueError,match='schema'):validate_explanation(message(extra='unrequested'))


def test_rejected_execution_never_reaches_teacher(tmp_path, monkeypatch):
    from scripts import generate_opencode_compact_explanations as module
    source=tmp_path/'source';source.mkdir()
    raw=''.join(json.dumps({'id':i,'task_id':i})+'\n' for i in ('valid','invalid')).encode()
    (source/'requests.jsonl').write_bytes(raw)
    check=tmp_path/'check.json'
    check.write_text(json.dumps({'status':'REJECTED_TARGETS','request_sha256':hashlib.sha256(raw).hexdigest(),
        'results':[{'id':'valid','eligible_for_explanation':True},{'id':'invalid','eligible_for_explanation':False}]}))
    calls=[]
    def generate(row,*args):
        calls.append(row['id'])
        return {'id':row['id'],'task_id':row['task_id'],'status':'FORMATTED_EXPLANATION_FROZEN'}
    monkeypatch.setattr(module,'generate',generate)
    monkeypatch.setattr(module.request,'urlopen',lambda *a,**k:io.BytesIO(b'{"data":[{"id":"qwen38-nvfp4"}]}'))
    monkeypatch.setattr('sys.argv',['tool','--requests',str(source),'--recheck',str(check),'--output',str(tmp_path/'out')])
    module.main()
    assert calls==['valid']
    report=json.loads((tmp_path/'out/report.json').read_text())
    assert report['rejected']==1
    assert {r['id'] for r in report['results']}=={'valid','invalid'}


def test_recovery_reuses_accepted_response_bytes(tmp_path,monkeypatch):
    from scripts import generate_opencode_compact_explanations as module
    source=tmp_path/'source';source.mkdir()
    raw=''.join(json.dumps({'id':i,'task_id':i})+'\n' for i in ('good','retry')).encode()
    (source/'requests.jsonl').write_bytes(raw)
    check=tmp_path/'check.json'
    check.write_text(json.dumps({'status':'PASS','request_sha256':hashlib.sha256(raw).hexdigest(),
        'results':[{'id':i,'eligible_for_explanation':True} for i in ('good','retry')]}))
    previous=tmp_path/'previous';(previous/'good').mkdir(parents=True)
    response=b'original response bytes'
    good={'id':'good','task_id':'good','status':'FORMATTED_EXPLANATION_FROZEN','response_sha256':hashlib.sha256(response).hexdigest()}
    (previous/'good/response.body').write_bytes(response)
    (previous/'good/result.json').write_text(json.dumps(good))
    (previous/'report.json').write_text(json.dumps({'model':'qwen38-nvfp4','source_requests_sha256':hashlib.sha256(raw).hexdigest(),
        'recheck_sha256':hashlib.sha256(check.read_bytes()).hexdigest(),'results':[good,{'id':'retry','task_id':'retry','status':'REJECTED'}]}))
    (previous/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(previous)}\n' for p in sorted(previous.rglob('*')) if p.is_file()))
    calls=[]
    def generate(row,*args):
        calls.append(row['id']);return {'id':row['id'],'task_id':row['task_id'],'status':'REJECTED'}
    monkeypatch.setattr(module,'generate',generate)
    monkeypatch.setattr(module.request,'urlopen',lambda *a,**k:io.BytesIO(b'{"data":[{"id":"qwen38-nvfp4"}]}'))
    monkeypatch.setattr('sys.argv',['tool','--requests',str(source),'--recheck',str(check),'--output',str(tmp_path/'out'),'--reuse-formatted-from',str(previous)])
    module.main()
    assert calls==['retry']
    assert (tmp_path/'out/good/response.body').read_bytes()==response
