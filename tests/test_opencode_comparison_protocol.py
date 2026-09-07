import json
from pathlib import Path
import sys
import hashlib
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_opencode_comparison_protocol import audit_compact, archived_handoff
from opencode_compact_policy import SYSTEM


def test_audit_rejects_query_fields_in_learner_input(tmp_path):
    (tmp_path/'t/step-0').mkdir(parents=True)
    (tmp_path/'GENERATION_FROZEN.json').write_text(json.dumps({'candidate_records':{'t':[]},'unix':2}))
    (tmp_path/'COMPLETE.json').write_text(json.dumps({'status':'GENERATED_AND_HOST_FINALIZED_NOT_SCORED','deliveries':[]}))
    demos=[{'input':[[1]],'output':[[1]]}]
    context={'demonstrations':demos,'previous_program':'','training_feedback':{}}
    body={'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(context)}],
          'chat_template_kwargs':{'enable_thinking':False},'max_tokens':8192}
    path=tmp_path/'t/step-0/request.body'
    path.write_text(json.dumps(body))
    assert audit_compact(tmp_path,{'t':{'train':demos,'test':[{'input':[[2]]}]}})['protocol_clean']
    context['query_outputs']=[[[2]]]
    body['messages'][1]['content']=json.dumps(context);path.write_text(json.dumps(body))
    assert not audit_compact(tmp_path,{'t':{'train':demos,'test':[{'input':[[2]]}]}})['protocol_clean']


def test_archived_handoff_checks_relative_evidence(tmp_path):
    value={'entries':{'t':{'rule':'Copy cells.','evidence':'Training pairs match.'}}}
    files={'handoff.json':value,'teacher/evaluation/COMPLETE.json':{},
           'teacher/evaluation/GENERATION_FROZEN.json':{},'student/evaluation/COMPLETE.json':{}}
    for name,content in files.items():
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(content))
    path=tmp_path/'student/evaluation/run.json'
    path.write_text(json.dumps({'text_handoff_sha256':hashlib.sha256((tmp_path/'handoff.json').read_bytes()).hexdigest()}))
    files['student/evaluation/run.json']={}
    report={'status':'COMPLETE','protocol_clean':True,'query_labels_read':False,
            'source_sha256':{name:hashlib.sha256((tmp_path/name).read_bytes()).hexdigest() for name in files}}
    (tmp_path/'independent_protocol_audit.json').write_text(json.dumps(report))
    assert archived_handoff(tmp_path,{'t':{}})[0]==value['entries']
    (tmp_path/'teacher/evaluation/COMPLETE.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='source changed'):archived_handoff(tmp_path,{'t':{}})
