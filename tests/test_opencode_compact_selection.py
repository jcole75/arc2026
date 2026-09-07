from scripts.select_opencode_compact_checkpoint import assess


def arm(a,b,seconds=100):
    return [{'score':score,'seconds':seconds,'protocol_clean':True} for score in (a,b)]


def test_pooled_win_cannot_hide_one_replicate_regression():
    assert not assess(arm(.9,.4),[arm(.5,.5),arm(.5,.5)])['eligible']
    assert assess(arm(.6,.5),[arm(.5,.5),arm(.5,.5)])['eligible']


def test_tie_requires_fifteen_percent_time_gain_against_both_controls():
    assert not assess(arm(.5,.5,90),[arm(.5,.5),arm(.5,.5,200)])['eligible']
    assert assess(arm(.5,.5,85),[arm(.5,.5),arm(.5,.5,200)])['eligible']
    bad=arm(.6,.6);bad[0]['protocol_clean']=False
    assert not assess(bad,[arm(.5,.5),arm(.5,.5)])['eligible']
