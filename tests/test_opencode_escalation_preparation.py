import hashlib
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_opencode_escalation import prepare


@pytest.mark.parametrize('panel',['development','confirmation'])
def test_routes_frozen_holes_and_rejects_post_cutoff_changes(tmp_path,panel):
    tasks={t:{'train':[],'test':[{'input':[[0]]}]} for t in ('one','complete')}
    submission={'one':[{'attempt_1':[[1]],'attempt_2':[]}], 'complete':[{'attempt_1':[[2]],'attempt_2':[[3]]}]}
    for name,value in [('submission.json',submission),('snapshot.json',submission),
        ('run.json',{'global_started_unix':1000,'global_budget_seconds':1200,'panel':panel}),
        ('GENERATION_FROZEN.json',{'unix':1100})]:
        (tmp_path/name).write_text(json.dumps(value))
    done={'status':'GENERATED_AND_HOST_FINALIZED_NOT_SCORED','global_deadline_unix':2200,
          'completed_unix':1150,'deliveries':[{'snapshot':'snapshot.json','observed_unix':1140,
          'submission_sha256':hashlib.sha256((tmp_path/'snapshot.json').read_bytes()).hexdigest()}]}
    path=tmp_path/'COMPLETE.json';path.write_text(json.dumps(done))
    split={panel+'_ids':list(tasks)}
    result=prepare(tmp_path,tasks,split,1000,panel)
    assert list(result['challenges'])==['one']
    assert result['routing']['unresolved_slots']=={'one':[(0,'attempt_2')]}
    done['completed_unix']=2201;path.write_text(json.dumps(done))
    with pytest.raises(ValueError,match='deadline'):prepare(tmp_path,tasks,split,1000,panel)
    done['completed_unix']=1150;path.write_text(json.dumps(done))
    submission['one'][0]['attempt_1']=[[9]];(tmp_path/'submission.json').write_text(json.dumps(submission))
    with pytest.raises(ValueError,match='final differs'):prepare(tmp_path,tasks,split,1000,panel)
