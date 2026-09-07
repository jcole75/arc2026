import hashlib
import json
from scripts.build_opencode_compact_sft import assemble_row,genuine_repair


def fixture():
    source='def transform(grid): return [[2]]'
    context={'demonstrations':[{'input':[[1]],'output':[[2]]}],
             'previous_program':'def transform(grid): raise NotImplementedError()',
             'previous_training_verifier':{'passed':False}}
    row={'id':'r','task_id':'t','messages':[{}, {'content':json.dumps(context)}],'verified_target_program':source}
    check={'id':'r','task_id':'t','eligible_for_explanation':True,'verifier':{'full_pass':True},'source_sha256':hashlib.sha256(source.encode()).hexdigest()}
    explanation={'id':'r','task_id':'t','status':'FORMATTED_EXPLANATION_FROZEN','explanation':{k:'description' for k in ['rule','evidence','rejected_alternative','repair_reason']},'response_sha256':'abc'}
    return row,check,explanation


def test_stub_proposal_is_not_counted_as_repair():
    row,check,explanation=fixture()
    sample,reason=assemble_row(row,check,explanation)
    assert reason is None and sample['genuine_repair'] is False
    context=json.loads(row['messages'][1]['content']);context['previous_program']='def transform(grid): return grid'
    row['messages'][1]['content']=json.dumps(context)
    assert genuine_repair(row)


def test_partial_target_is_retained_outside_successful_sft():
    row,check,explanation=fixture();check['verifier']['full_pass']=False
    assert assemble_row(row,check,explanation)==(None,'target_not_full_training_pass')
