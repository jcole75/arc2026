import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from src.modules.arc_generic_dsl_bridge import as_grid, stage_generic_dsl, to_rows


SOURCE = Path('/media/jcole75/8T/arc2026-cache/arc-dsl-generic-635de490')


def test_bridge_grid_contract():
    assert as_grid([[1, 2, 3], [4, 5, 6]]) == ((1, 2, 3), (4, 5, 6))
    assert to_rows(((4, 1), (5, 2), (6, 3))) == [[4, 1], [5, 2], [6, 3]]
    with pytest.raises(ValueError):
        as_grid([[1, 2], [3]])
    with pytest.raises(ValueError):
        as_grid([[True]])


def test_staged_generic_dsl_imports_and_rotates_without_solver_files(tmp_path):
    if not SOURCE.is_dir():
        pytest.skip('Pinned ARC-DSL cache unavailable')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    receipt = stage_generic_dsl(workspace, SOURCE)
    assert receipt['task_specific_solver_files_copied'] is False
    assert {p.name for p in workspace.iterdir()} == {
        'arc_types.py', 'constants.py', 'dsl.py', 'ARC_DSL_LICENSE', 'arc_dsl_bridge.py',
        'arc_dsl_quickstart.md'}
    code = ('from dsl import rot90, hmirror, vmirror\n'
            'from arc_dsl_bridge import as_grid, to_rows\n'
            'g=as_grid([[1,2,3],[4,5,6]])\n'
            'assert to_rows(rot90(g)) == [[4,1],[5,2],[6,3]]\n'
            'assert to_rows(hmirror(g)) == [[4,5,6],[1,2,3]]\n'
            'assert to_rows(vmirror(g)) == [[3,2,1],[6,5,4]]\n')
    subprocess.run([sys.executable, '-c', code], cwd=workspace, check=True)


def test_staging_rejects_modified_or_task_specific_source(tmp_path):
    if not SOURCE.is_dir():
        pytest.skip('Pinned ARC-DSL cache unavailable')
    source = tmp_path / 'source'
    shutil.copytree(SOURCE, source, ignore=shutil.ignore_patterns('__pycache__'))
    (source / 'dsl.py').write_text((source / 'dsl.py').read_text() + '\n# modified\n')
    with pytest.raises(ValueError, match='source mismatch'):
        stage_generic_dsl(tmp_path / 'workspace', source)
    shutil.copyfile(SOURCE / 'dsl.py', source / 'dsl.py')
    receipt_path = source / 'SOURCE_RECEIPT.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['files'].append({'name': 'solvers.py', 'bytes': 0, 'sha256': '0' * 64})
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='exactly the generic files'):
        stage_generic_dsl(tmp_path / 'workspace', source)


def test_staging_rejects_preexisting_guide_before_copying(tmp_path):
    if not SOURCE.is_dir():
        pytest.skip('Pinned ARC-DSL cache unavailable')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    guide = workspace / 'arc_dsl_quickstart.md'
    guide.write_text('preexisting content')
    with pytest.raises(FileExistsError):
        stage_generic_dsl(workspace, SOURCE)
    assert {p.name for p in workspace.iterdir()} == {guide.name}
