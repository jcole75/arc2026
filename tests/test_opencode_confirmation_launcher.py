import json
from pathlib import Path
import subprocess
import sys


def test_champion_launcher_uses_confirmation_role(tmp_path):
    script=(Path(__file__).resolve().parents[1]/'scripts/run_opencode_champion_arm.sh').read_text()
    embedded=script.split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
    bundle=tmp_path/'bundle';root=tmp_path/'arm';bundle.mkdir();root.mkdir()
    tasks={str(i):{'train':[],'test':[{'input':[[1]]}]} for i in range(16)}
    split={'development_ids':['excluded'],'confirmation_ids':list(tasks)}
    (bundle/'challenges.json').write_text(json.dumps(tasks));(bundle/'split_manifest.json').write_text(json.dumps(split))
    subprocess.run([sys.executable,'-c',embedded,str(bundle),str(root),'confirmation'],check=True)
    panel=json.loads((root/'panel.json').read_text())
    assert panel['dev_task_ids']==[] and panel['confirm_task_ids']==list(tasks)
    assert panel['panel_role']=='confirmation'
