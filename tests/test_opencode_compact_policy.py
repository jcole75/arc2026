import json
from scripts.opencode_compact_policy import learner_messages


def test_corrected_program_feedback_and_explanation_are_targets_only():
    context={'demonstrations':[{'input':[[1]],'output':[[2]]}],
             'previous_program':'def transform(grid): return grid',
             'previous_training_verifier':{'passed':False},
             'verified_program':'def transform(grid): return CORRECTED_TARGET_SENTINEL',
             'new_training_verifier':{'SECRET_NEW_RESULT':True}}
    request={'messages':[{}, {'content':json.dumps(context)}],
             'verified_target_program':context['verified_program']}
    explanation={k:'TEACHER_EXPLANATION_SENTINEL' for k in ['rule','evidence','rejected_alternative','repair_reason']}
    messages=learner_messages(request,explanation)
    prefix=json.dumps(messages[:-1])
    assert 'CORRECTED_TARGET_SENTINEL' not in prefix
    assert 'SECRET_NEW_RESULT' not in prefix
    assert 'TEACHER_EXPLANATION_SENTINEL' not in prefix
    assert json.loads(messages[-1]['content'])['program']==context['verified_program']
    assert json.loads(messages[1]['content'])['training_feedback']=={'passed':False}
