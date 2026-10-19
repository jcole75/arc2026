#!/usr/bin/env python3
"""Add execution receipts to the immutable v12 notebook without changing inference."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

from repair_arcsmith_nvarc_runtime_20260925 import function, put, replace_assignment, replace_function, source


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'work/arcsmith_score625_audit_20260925/execution_clock_repair_20260926/uploaded_source.ipynb'
SOURCE_SHA256 = 'a09c88f431b4311041004c83dcea9d56d06371dd96195664ec53af8272d00c92'
DEFAULT_OUTPUT = ROOT / 'notebooks/arc2026-nvarc-arcsmith-inference-receipts-20260926.ipynb'


def build(notebook, solver_patch, repl_patch):
    result = copy.deepcopy(notebook)
    solver_cells = [c for c in result['cells']
                    if source(c).startswith('%%writefile ')
                    and Path(source(c).splitlines()[0].split()[-1]).name == 'arc_solver.py']
    if len(solver_cells) != 1:
        raise ValueError('Expected one frozen NVARC solver')
    cell = solver_cells[0]
    header, original = source(cell).split('\n', 1)
    old_sha = hashlib.sha256(original.encode()).hexdigest()
    if old_sha != '921929170528f62fe9acefd7e1dbb7c77ec8a38a714a99cb6afb42dfe1eed919':
        raise ValueError('NVARC source differs from audited v12')
    patched = solver_patch(original)
    compile(patched, 'arc_solver.py', 'exec')
    new_sha = hashlib.sha256(patched.encode()).hexdigest()
    put(cell, header + '\n' + patched)
    gates = [c for c in result['cells'] if old_sha in source(c)]
    if len(gates) != 1 or source(gates[0]).count(old_sha) != 1:
        raise ValueError('NVARC checksum gate differs from audited v12')
    put(gates[0], source(gates[0]).replace(old_sha, new_sha))

    repl_cell = next(c for c in result['cells'] if source(c).startswith('%%writefile ')
                     and source(c).splitlines()[0].endswith('/bundle/scripts/arc_training_repl.py'))
    header, original_repl = source(repl_cell).split('\n', 1)
    patched_repl = repl_patch(original_repl)
    compile(patched_repl, 'arc_training_repl.py', 'exec')
    put(repl_cell, header + '\n' + patched_repl)
    manifest_cell = next(c for c in result['cells'] if 'INLINE_SOURCE_SHA256 = ' in source(c))
    manifest = next(ast.literal_eval(node.value) for node in ast.parse(source(manifest_cell)).body
                    if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                        and target.id == 'INLINE_SOURCE_SHA256' for target in node.targets))
    manifest['scripts/arc_training_repl.py'] = hashlib.sha256(patched_repl.encode()).hexdigest()
    put(manifest_cell, replace_assignment(source(manifest_cell), 'INLINE_SOURCE_SHA256', manifest))
    result['metadata']['arc2026_readable_source']['inline_source_files'] = manifest

    acceptance = (ROOT / 'scripts/arcsmith_public_eval_acceptance_20260925.py').read_text()
    cells = [c for c in result['cells'] if 'def finish_inline_acceptance(' in source(c)]
    if len(cells) != 1:
        raise ValueError('Expected one public acceptance cell')
    replacement = (function(acceptance, 'primary_inference_coverage') + '\n\n'
                   + function(acceptance, 'finish_inline_acceptance'))
    put(cells[0], replace_function(source(cells[0]), 'finish_inline_acceptance', replacement))

    runtime = next(c for c in result['cells'] if 'def runner_command(' in source(c)
                   and not source(c).startswith('%%writefile '))
    put(runtime, source(runtime).replace(
        '"mode": "hidden_test",',
        '"mode": "hidden_test" if HIDDEN_RERUN else "public_evaluation_validation",',
        1,
    ))

    put(result['cells'][0], source(result['cells'][0]) + '''

Inference audit repair: each NVARC inference batch records its planned views,
completion or error, and beam/valid-grid counts, including zero candidates.
Public acceptance requires every planned view to complete and reports candidate
coverage separately. A completed search with no surviving candidate remains a
hole for ARCsmith; it is not mislabeled as unattempted inference. Skipped,
partial or failed inference still fails acceptance. No training, decoding,
sampling, augmentation, time budget or ensemble merge settings were changed.

A task with a finite deadline now keeps its REPL namespace through long model
reasoning or compaction pauses, until that deadline or task-final cleanup.
The previous 20-minute idle fallback applies only without a finite deadline.
''')
    result['metadata']['arcsmith_inference_receipts'] = {
        'base_notebook_sha256': SOURCE_SHA256,
        'previous_nvarc_solver_sha256': old_sha,
        'nvarc_solver_sha256': new_sha,
        'candidate_coverage_is_separate_from_execution': True,
        'repl_namespace_waits_until_finite_task_deadline': True,
        'repl_sha256': manifest['scripts/arc_training_repl.py'],
        'gpu_validated': False,
    }
    for cell in result['cells']:
        cell.pop('id', None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    raw = DEFAULT_SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Immutable source changed; reconcile first')
    from arcsmith_nvarc_inference_receipts_20260926 import patch_arc_solver_source
    from arcsmith_repl_deadline_20260926 import patch_repl_idle_timeout
    result = build(json.loads(raw), patch_arc_solver_source, patch_repl_idle_timeout)
    args.output.write_text(json.dumps(result, indent=1) + '\n')
    print(args.output)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
