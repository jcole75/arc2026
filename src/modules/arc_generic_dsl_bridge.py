"""Small, label-free bridge for optional generic ARC-DSL primitives."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from .arc_dsl_bridge_runtime import as_grid, to_rows


SOURCE_COMMIT = '635de4902a5fb4e376f27333feaa396d3f5dfdcb'
GENERIC_HASHES = {
    'arc_types.py': '139d189d40fe7bfb6a70f3d8bfe6bc71dda340b0d2c4d13b459015d7a8794ec3',
    'constants.py': '8f89201bbc565325d78095f22c8984b202c587ceca2999c22718d8ffb6cc09fa',
    'dsl.py': '1589a0a036c9378e5708d1d8393152bbde71b115b9d9f4486822d98fcad0bb3a',
    'LICENSE': '6f85db3b07ba2c63579f35419820732c5e7eef8ba8f5f1516acaa4bfe0285ec1',
}
GENERIC_FILES = tuple(GENERIC_HASHES)
GUIDE_NAME = 'arc_dsl_quickstart.md'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_generic_dsl(workspace: Path, source: Path) -> dict:
    """Copy only hash-pinned generic primitives into one isolated task workspace."""
    workspace = Path(workspace)
    source = Path(source)
    receipt_path = source / 'SOURCE_RECEIPT.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('commit') != SOURCE_COMMIT:
        raise ValueError('ARC-DSL source commit is not pinned revision')
    expected_names = {entry['name'] for entry in receipt['files']}
    if expected_names != set(GENERIC_FILES):
        raise ValueError('ARC-DSL receipt does not contain exactly the generic files')
    if not {'solvers.py', 'tests.py'}.issubset(set(receipt.get('excluded') or [])):
        raise ValueError('ARC-DSL receipt lacks the solver exclusions')
    for entry in receipt['files']:
        path = source / entry['name']
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != entry['bytes']
                or _sha(path) != entry['sha256'] or entry['sha256'] != GENERIC_HASHES[entry['name']]):
            raise ValueError(f"ARC-DSL source mismatch: {entry['name']}")
    targets = {
        name: workspace / ('ARC_DSL_LICENSE' if name == 'LICENSE' else name)
        for name in GENERIC_FILES
    }
    bridge = workspace / 'arc_dsl_bridge.py'
    guide = workspace / GUIDE_NAME
    for target in (*targets.values(), bridge, guide):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    for name, target in targets.items():
        shutil.copyfile(source / name, target)
    shutil.copyfile(Path(__file__).with_name('arc_dsl_bridge_runtime.py'), bridge)
    shutil.copyfile(Path(__file__).with_name(GUIDE_NAME), guide)
    return {'source_commit': receipt['commit'], 'source_receipt_sha256': _sha(receipt_path),
            'files': {name: _sha(workspace / ('ARC_DSL_LICENSE' if name == 'LICENSE' else name))
                      for name in GENERIC_FILES},
            'bridge_sha256': _sha(bridge), 'guide_sha256': _sha(guide),
            'task_specific_solver_files_copied': False}
