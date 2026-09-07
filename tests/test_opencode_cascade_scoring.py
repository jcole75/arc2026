import hashlib
import json
from pathlib import Path
import subprocess
import sys


def test_cascade_scores_only_available_snapshots(tmp_path):
    def write(name,value):
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value));return p
    split=write('split.json',{'development_ids':['t']})
    write('solutions.json',{'t':[[[1]]]})
    write('arm/student/evaluation/run.json',{'global_started_unix':1000,'replicate':0,'global_budget_seconds':1200,
          'split_sha256':hashlib.sha256(split.read_bytes()).hexdigest(),'challenges_sha256':'synthetic'})
    write('arm/CASCADE_FROZEN.json',{'status':'CASCADE_FROZEN_NOT_SCORED','global_started_unix':1000,
          'global_deadline_unix':4600,'completed_unix':2500})
    write('arm/ESCALATION_ARM_COMPLETE',{})
    snapshot=write('arm/publication_observations/checkpoint_000000.submission.json',{'t':[{'attempt_1':[[1]],'attempt_2':[]}]})
    write('arm/publication_observations/checkpoint_000000.receipt.json',{'observed_unix':2300,
          'submission_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest()})
    write('runs.json',[{'name':'cascade','kind':'cascade','root':str(tmp_path/'arm')}])
    subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/score_opencode_cutoff_snapshots.py'),
        '--runs',str(tmp_path/'runs.json'),'--split',str(split),'--solutions',str(tmp_path/'solutions.json'),
        '--output',str(tmp_path/'scores.json')],check=True,capture_output=True)
    result=json.loads((tmp_path/'scores.json').read_text())
    assert [r['task_macro'] for r in result['results']['cascade']]==[0,0,1,1,1,1]
    assert result['arm_metadata']['cascade']['observed_completion_seconds']==1500
