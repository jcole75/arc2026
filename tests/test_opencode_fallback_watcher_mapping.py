import json
from pathlib import Path
import subprocess
import sys


def test_fallback_watcher_qualified_and_skip_mapping(tmp_path):
    script=(Path(__file__).resolve().parents[1]/'scripts/watch_opencode_27b_fallback_gate.sh').read_text()
    embedded=script.split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
    for checkpoint in (None,'7'):
        root=tmp_path/str(checkpoint);archive=root/'archive';teacher=root/'teacher'
        (archive/'arms').mkdir(parents=True);teacher.mkdir()
        selection={'selected_checkpoint':checkpoint,'status':'27B_DEVELOPMENT_GATE_COMPLETE'}
        (teacher/'27B_GATE_COMPLETE.json').write_text(json.dumps(selection))
        (archive/'arms/SELECTION_RECEIPT.json').write_text(json.dumps(selection))
        marker='SKIPPED_NO_QUALIFYING_27B_CHECKPOINT' if checkpoint is None else 'FALLBACK_ARMS_FROZEN'
        (archive/'arms'/marker).touch()
        subprocess.run([sys.executable,'-c',embedded,str(archive),str(teacher),str(teacher)],check=True)
        if checkpoint is None:
            assert not (archive/'runs.json').exists()
            assert json.loads((archive/'FALLBACK_GATE_COMPLETE.json').read_text())['promoted'] is False
        else:
            runs=json.loads((archive/'runs.json').read_text())
            assert len(runs)==6
            assert [r['kind'] for r in runs]==['compact','champion','cascade']*2
            assert all('adapter-u7' in r['root'] for r in runs if r['kind']=='compact')
