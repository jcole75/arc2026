from standalone.qwen27_compact_ttt.score import score_arm

def test_inverse_views_then_vote_and_score():
    arm={'seconds':1,'records':[
        {'test_index':0,'view':'identity','prediction':[[1,2],[3,4]],'completion_tokens':8},
        {'test_index':0,'view':'rot180','prediction':[[4,3],[2,1]],'completion_tokens':8},
        {'test_index':0,'view':'rot90','prediction':None,'completion_tokens':128},
    ]}
    result=score_arm(arm, [[[1,2],[3,4]]])
    assert result['top1_query_hits']==1
    assert result['pixel_accuracy']==1
    assert result['parsed_views']==2
    assert result['queries'][0]['top1_votes']==2

def test_wrong_shape_is_not_partially_counted_as_correct():
    arm={'seconds':1,'records':[
        {'test_index':0,'view':'identity','prediction':[[1,2]],'completion_tokens':4},
    ]}
    result=score_arm(arm, [[[1,2],[3,4]]])
    assert result['top1_query_hits']==0
    assert result['pixel_accuracy']==0
