import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import eval_opencode_precommit_reconcile_arc2 as protocol


def test_initial_source_preserves_label_free_workspace(tmp_path):
    task = {'train': [{'input': [[1]], 'output': [[2]]}], 'test': [{'input': [[7]]}]}
    scratch = tmp_path / 'workspace'
    protocol.harness.seed_task_code_workspace(task, scratch, base_url='http://unused',
        model_id='test', include_test_inputs=False)
    source = 'def transform(grid):\n return [[x+1 for x in row] for row in grid]\n'
    sources = tmp_path / 'sources.json'
    sources.write_text(json.dumps({'task': source, 'other': 'OTHER_TASK_CONTENT'}))
    receipt = protocol.install_initial_solver(scratch, 'task', sources)
    assert receipt['characters'] == len(source)
    assert (scratch / 'solver.py').read_text() == source
    protocol.audit_seeded_workspace(task, scratch, prompt_only_test_inputs=True)
    assert json.loads((scratch / 'arc_data.json').read_text()) == {'train': task['train']}
    assert protocol.install_initial_solver(scratch, 'absent', sources) is None
    sources.write_text(json.dumps({'task': 'not python'}))
    with pytest.raises(ValueError): protocol.install_initial_solver(scratch, 'task', sources)
