#!/usr/bin/env python3
"""Rebuild executable source from authenticated rendered Kaggle version-2 cells."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path('/media/jcole75/8T/arc2026-runs/kaggle_best32_baseline_recovery_20260913')
CELLS = ROOT / 'rendered_v2_cells'
DEST = ROOT / 'rendered_v2_reconstruction'
INDICES = (0, 2, 4, 6, 8, 10, 12, 14)
SOURCE_URL = 'https://www.kaggle.com/code/jcole75/2b-2048-steps-w-new-and-fixed-data?scriptVersionId=316667294'


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    if DEST.exists():
        raise FileExistsError(DEST)
    output = {}
    code_cells = []
    for index in INDICES:
        path = CELLS / f'cell_{index:02d}.txt'
        receipt = json.loads((CELLS / f'cell_{index:02d}.receipt.json').read_text())
        raw = path.read_bytes()
        source = raw.decode('utf-8')
        assert receipt['index'] == index
        assert len(source) == receipt['characters'] and sha(raw) == receipt['sha256']
        source = source.replace('\r\n', '\n')
        assert '\r' not in source
        if index == 14:
            name = 'launch_cell.py'
            body = source
        else:
            magic, body = source.split('\n', 1)
            assert magic.startswith('%%writefile ')
            name = magic.removeprefix('%%writefile ')
            assert name in {'settings.py', 'arc_loader.py', 'arc_decoder.py',
                            'arc_solver.py', 'starter.py', 'make_submission.py', 'run_all.py'}
        ast.parse(body, filename=name)
        output[name] = body
        code_cells.append({'cell_type': 'code', 'execution_count': None,
                           'metadata': {}, 'outputs': [], 'source': source.splitlines(True)})
    assert len(output) == 8
    DEST.mkdir(parents=True)
    manifest = {
        'source_url': SOURCE_URL, 'script_version_id': 316667294,
        'kaggle_notebook_version': 2, 'public_score': 32.36,
        'provenance': ('All eight source code cells were extracted from the authenticated '
                       'Kaggle version-2 rendered page, in renderer order. Browser form '
                       'submission converted LF to CRLF; these files normalize CRLF to LF.'),
        'limitation': ('This is a content-level reconstruction of visible code cells, '
                       'not the original .ipynb bytes or pinned Kaggle input revision metadata.'),
        'files': {},
    }
    for name, body in output.items():
        target = DEST / name
        target.write_text(body)
        manifest['files'][name] = {'sha256': sha(target.read_bytes()),
                                   'bytes': target.stat().st_size}
    notebook = {'cells': code_cells, 'metadata': {'source_provenance': manifest['provenance']},
                'nbformat': 4, 'nbformat_minor': 5}
    (DEST / 'rendered_v2_code_cells.ipynb').write_text(json.dumps(notebook, indent=2) + '\n')
    (DEST / 'RECONSTRUCTION_RECEIPT.json').write_text(json.dumps(manifest, indent=2,
                                                                  sort_keys=True) + '\n')
    print(json.dumps({'files': len(output), 'receipt': str(DEST / 'RECONSTRUCTION_RECEIPT.json')},
                     indent=2))


if __name__ == '__main__':
    main()
