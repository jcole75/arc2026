import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize('kind',['compact','cascade','handoff','skip'])
def test_confirmation_mapping_and_skip(tmp_path,kind):
    script=(Path(__file__).resolve().parents[1]/'scripts/watch_opencode_confirmation_gate.sh').read_text()
    embedded=script.split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
    if kind=='skip':
        (tmp_path/'DECISION.json').write_text(json.dumps({'status':'NO_DEVELOPMENT_CANDIDATE_QUALIFIED'}))
        (tmp_path/'SKIPPED_NO_QUALIFYING_POLICY').touch()
    else:
        (tmp_path/'arms').mkdir();(tmp_path/'arms/ALL_CONFIRMATION_ARMS_FROZEN').touch()
        (tmp_path/'DECISION.json').write_text(json.dumps({'selected':{'policy_id':'frozen-policy'}}))
        policy=tmp_path/'POLICY.json';policy.write_text(json.dumps({'status':'POLICY_ARTIFACTS_FROZEN','policy_id':'frozen-policy','candidate':{'kind':kind}}))
        (tmp_path/'arms/POLICY_SHA256').write_text(hashlib.sha256(policy.read_bytes()).hexdigest())
    subprocess.run([sys.executable,'-c',embedded,str(tmp_path)],check=True)
    if kind=='skip':
        assert json.loads((tmp_path/'CONFIRMATION_GATE_COMPLETE.json').read_text())['confirmation_executed'] is False
        assert not (tmp_path/'runs.json').exists()
    else:
        runs=json.loads((tmp_path/'runs.json').read_text());assert len(runs)==6
        candidates=[r for r in runs if r['name'].startswith('candidate')]
        assert all(r['kind']==('cascade' if kind=='cascade' else 'compact') for r in candidates)
        assert all(('handoff_root' in r)==(kind=='handoff') for r in candidates)
