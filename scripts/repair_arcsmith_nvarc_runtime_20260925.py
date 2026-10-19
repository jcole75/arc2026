#!/usr/bin/env python3
"""Build a local, unsubmitted ARCsmith repair from two audited notebook sources.

Keeps the ensemble's one-pass NVARC -> ARCsmith policy, admission report, GPU
budget, sandbox and merge. Transplants the working NVARC runtime and solver
repairs, without adding the reference notebook's second learning-rate phase.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path


def source(cell):
    return ''.join(cell['source'])


def put(cell, text):
    cell['source'] = text.splitlines(keepends=True)
    if cell['cell_type'] == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []


def code(text):
    cell = {'cell_type': 'code', 'metadata': {}}
    put(cell, text)
    return cell


def writefiles(notebook):
    return {source(c).splitlines()[0].removeprefix('%%writefile '):
            source(c).split('\n', 1)[1]
            for c in notebook['cells'] if source(c).startswith('%%writefile ')}


def function(text, name):
    node = next(n for n in ast.parse(text).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, node)


def replace_function(text, name, replacement):
    old = function(text, name)
    assert text.count(old) == 1
    return text.replace(old, replacement, 1)


def replace_assignment(text, name, value):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    old = ast.get_source_segment(text, node)
    return text.replace(old, f'{name} = {value!r}', 1)


def strip_legacy_prelude(text):
    """Remove the complete incompatible import/monkeypatch block, not one copy."""
    start = text.index('# Ensure system site-packages precede')
    tree = ast.parse(text)
    node = next(n for n in tree.body if isinstance(n, ast.Try)
                and 'import transformers' in ast.get_source_segment(text, n)
                and '_CompileConfigStub' in ast.get_source_segment(text, n))
    end = sum(len(line) for line in text.splitlines(keepends=True)[:node.end_lineno])
    return text[:start] + 'import runtime_compat\n' + text[end:]


HEALTH_HELPER = '''def record_training_health(group_keys, probe, stats):
    import json
    import math
    from pathlib import Path
    report = dict(probe, task_ids=list(group_keys),
                  training_loss=float(stats.training_loss),
                  global_step=int(stats.global_step))
    report["passed"] = bool(
        report.get("supervised_tokens", 0) > 0
        and math.isfinite(float(report.get("loss", float("nan"))))
        and math.isfinite(report["training_loss"])
        and report["global_step"] > 0
    )
    root = Path(getattr(CFG, "TRAINING_HEALTH_DIR", "/kaggle/working/nvarc_training_health"))
    root.mkdir(parents=True, exist_ok=True)
    target = root / ("-".join(group_keys) + ".json")
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, sort_keys=True) + "\\n")
    temporary.replace(target)
    if not report["passed"]:
        raise RuntimeError("NVARC training health failed: " + repr(report))
    return report
'''


def isolate_vllm_environment(text):
    old = '    env["PYTHONPATH"] = str(site) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")'
    assert text.count(old) == 1
    text = text.replace(old, '''    # NVARC's utility path contains compiled packages for a different Python.
    # The server uses its own wheelhouse plus this interpreter's system packages.
    env["PYTHONPATH"] = str(site)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONSAFEPATH"] = "1"''', 1)
    marker = '    SERVER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,'
    assert text.count(marker) == 1
    probe = '''    probe_code = (
        "import json, scipy, transformers, vllm; "
        "from scipy.optimize import linear_sum_assignment; "
        "assert all('pip_install_unsloth_flash_patch' not in str(m.__file__) for m in (scipy, transformers, vllm)); "
        "print(json.dumps({m.__name__: m.__file__ for m in (scipy, transformers, vllm)}))"
    )
    probe = subprocess.run([sys.executable, "-c", probe_code], env=env,
                           capture_output=True, text=True, timeout=60, check=False)
    imports = {"returncode": probe.returncode, "stdout": probe.stdout[-4000:],
               "stderr": probe.stderr[-4000:], "pythonpath": env["PYTHONPATH"]}
    STATE["server_import_preflight"] = imports
    write_json("SERVER_IMPORT_PREFLIGHT.json", imports)
    if probe.returncode != 0:
        log.close()
        raise RuntimeError("ARCsmith server import preflight failed; see SERVER_IMPORT_PREFLIGHT.json")
'''
    return text.replace(marker, probe + marker, 1)


def repair(ensemble, reference, public_eval=False, isolate_vllm=False, fast_public=False):
    if fast_public and not public_eval:
        raise ValueError('Fast public augmentations require the public evaluation panel')
    notebook = copy.deepcopy(ensemble)
    donor = writefiles(reference)
    files = writefiles(notebook)
    settings = files['settings.py']
    settings = replace_function(settings, 'apply_runtime_environment',
                                function(donor['settings.py'], 'apply_runtime_environment'))
    settings = settings.replace('from __future__ import annotations\n',
                                'from __future__ import annotations\n\nimport runtime_compat\n', 1)
    settings = replace_assignment(settings, 'RESCORE_AUG_PERMUTE_N', 1)
    settings = settings.replace('2 rescore passes (16 prompts)', '1 rescore pass (8 prompts)')
    settings = settings.replace('8 * 2 = 16 rescoring prompts', '8 * 1 = 8 rescoring prompts')
    settings = settings.replace('# AUTHORITATIVE SCORED-EQUIVALENT SETTINGS',
                                '# NVARC RUNTIME REPAIR CANDIDATE; GPU VALIDATION PENDING')
    settings = settings.replace('# Effective values match Kaggle ref 55728713; stale overrides removed.',
                                '# Model, LR and augmentation settings follow the 28.89 reference primary.')
    if public_eval:
        settings = settings.replace('    EVAL_ONLY_KEYS = ["67a3c6ac"]',
            '    import json as _public_json\n'
            '    EVAL_ONLY_KEYS = _public_json.loads(os.environ["ARC_INLINE_PRIMARY_TASK_IDS"])')
    if fast_public:
        settings += '''
# Cheap public integration check only; hidden reruns keep the full recipe.
if PUBLIC_VALIDATION:
    TRAIN_AUG_PERMUTE_N = 1  # one pass x eight geometry variants = eight examples
    INFERENCE_AUG_EXACT_COUNT = 2
    RESCORE_AUG_EXACT_COUNT = 2
'''

    solver = donor['arc_solver.py']
    # The donor has optional row filtering and LR selection; pin this ensemble
    # to its existing single 5e-5 primary, never a second NVARC phase.
    solver = solver.replace('learning_rate=float(os.environ.get("NVARC_DUAL_LR", "5e-5")),',
                            'learning_rate=5e-5,\n        logging_nan_inf_filter=False,')
    anchor = 'from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments\n'
    guard = '''
import transformers as _nvarc_transformers
if _nvarc_transformers.__version__ != "4.55.4":
    raise RuntimeError("NVARC requires its verified Transformers 4.55.4 runtime; got "
                       + _nvarc_transformers.__version__)
'''
    assert solver.count(anchor) == 1
    solver = solver.replace(anchor, anchor + guard, 1)
    solver = solver.replace('def process_group(', HEALTH_HELPER + '\n\ndef process_group(', 1)
    solver = solver.replace('            stats = trainer.train()\n',
                            '            stats = trainer.train()\n'
                            '            record_training_health(group_keys, probe_receipt, stats)\n', 1)

    starter = strip_legacy_prelude(files['starter.py'])
    starter = starter.replace("_STARTER_FALLBACK_FLASH_ATTN = globals().get('_fallback_flash_attn_func')\n", '')
    worker = function(donor['starter.py'], 'local_worker')
    worker = worker.replace('(rank, queue, end_time, arm, learning_rate, target_base_keys=None)',
                            '(rank, queue, end_time)')
    remove_start = worker.index('    os.environ["NVARC_DUAL_LR"]')
    remove_end = worker.index('    # Import CUDA-initializing', remove_start)
    worker = worker[:remove_start] + worker[remove_end:]
    starter = replace_function(starter, 'local_worker', worker)
    starter = replace_function(starter, 'keys_to_run',
        function(donor['starter.py'], 'visible_task_cells') + '\n\n' +
        function(donor['starter.py'], 'keys_to_run'))
    replacements = {'settings.py': settings, 'arc_solver.py': solver,
                    'starter.py': starter, 'arc_loader.py': donor['arc_loader.py'],
                    'arc_decoder.py': donor['arc_decoder.py'],
                    'run_all.py': strip_legacy_prelude(files['run_all.py'])}
    reference_sha = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()

    for cell in notebook['cells']:
        s = source(cell)
        if isolate_vllm and 'def start_server(' in s and not s.startswith('%%writefile '):
            s = isolate_vllm_environment(s)
        if s.startswith('%%writefile '):
            name = s.splitlines()[0].removeprefix('%%writefile ')
            if name in replacements:
                s = '%%writefile ' + name + '\n' + replacements[name]
        elif '# Ensure system site-packages precede' in s:
            s = strip_legacy_prelude(s)
        elif '_patch_run_all_for_starter_receipt' in s:
            # Remove another copy embedded around the primary subprocess.
            start = s.index('            _sorokin = ')
            end = s.index('            result = subprocess.run', start)
            s = s[:start] + '            import runtime_compat\n' + s[end:]
        if 'expected_primary_settings = ' in s:
            tree = ast.parse(s)
            node = next(n for n in tree.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'expected_primary_settings' for t in n.targets))
            values = ast.literal_eval(node.value)
            values.update(RESCORE_AUG_PERMUTE_N=1, RESCORE_AUG_COUNT=8)
            s = replace_assignment(s, 'expected_primary_settings', values)
            if fast_public:
                marker = 'if resolved_primary_settings != expected_primary_settings:'
                assert s.count(marker) == 1
                s = s.replace(marker, '''if CFG.PUBLIC_VALIDATION:
    expected_primary_settings.update(
        TRAIN_AUG_PERMUTE_N=1, TRAIN_AUG_COUNT=8,
        INFERENCE_AUG_EXACT_COUNT=2, INFERENCE_AUG_COUNT=2,
        RESCORE_AUG_EXACT_COUNT=2, RESCORE_AUG_COUNT=2,
    )
''' + marker, 1)
            s = s.replace('resolved NVARC settings differ from scored ref 55728713:',
                          'resolved NVARC settings differ from the repair specification:')
            s = s.replace('scored-equivalent-primary-then-residual-time-holes-only',
                          'repaired-5e5-primary-then-residual-time-holes-only')
        if not s.startswith('%%writefile '):
            s = s.replace('scored-equivalent primary', 'repaired single-pass primary')
            s = s.replace('scored-equivalent-primary', 'repaired-single-pass-primary')
            s = s.replace('"historical_scored_source_notebook_sha256": \'8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8\'',
                          '"runtime_reference_notebook_sha256": ' + repr(reference_sha))
            s = s.replace('"normalized_settings_cell_sha256": \'450a8dc7715b82a82e911e7a237bb11f83f67b45f685bf5449b2fc787aade982\'',
                          '"repaired_settings_sha256": ' + repr(hashlib.sha256(settings.encode()).hexdigest()))
        if 'def finish_inline_acceptance(' in s:
            if public_eval:
                helper = Path(__file__).with_name('arcsmith_public_eval_acceptance_20260925.py').read_text()
                if fast_public:
                    helper = helper.replace("'max_seconds': 2400, 'primary_seconds': 1200,",
                        "'max_seconds': 2400, 'primary_seconds': 1200,\n"
                        "            'nvarc_augmentations': {'train_examples': 8, 'inference_views': 2, 'rescore_views': 2},")
                    helper = helper.replace(
                        'four reused public evaluation tasks; runtime/coverage acceptance, not leaderboard',
                        'four reused public evaluation tasks; reduced-augmentation integration check, not an accuracy comparison')
                s = helper + "\nINLINE_VALIDATION_INFO = prepare_inline_acceptance('ensemble')\n"
                put(cell, s)
                continue
            marker = '    report = {"scope": info["scope"], "checks": checks,'
            insert = '''    if info["kind"] == "ensemble":
        health = [read(path) for path in (working / "nvarc_training_health").glob("*.json")]
        covered = {task_id for row in health if row.get("passed") is True
                   for task_id in row.get("task_ids", [])}
        checks["nvarc_training_health_verified"] = set(info["primary_task_ids"]) <= covered
'''
            assert s.count(marker) == 1
            s = s.replace(marker, insert + marker, 1)
        put(cell, s)

    # Must exist before any system imports that can bind Transformers 5.0.
    notebook['cells'].insert(2, code('%%writefile runtime_compat.py\n' + donor['runtime_compat.py']))
    current_files = writefiles(notebook)
    gate = next(c for c in notebook['cells'] if 'expected_runtime_hashes = ' in source(c))
    expected = {name: sorted({hashlib.sha256(body.encode()).hexdigest(),
                             hashlib.sha256((body.rstrip('\n') + '\n').encode()).hexdigest()})
                for name, body in current_files.items() if '/' not in name}
    put(gate, replace_assignment(source(gate), 'expected_runtime_hashes', expected))
    put(notebook['cells'][0], '''# NVARC + ARCsmith: runtime repair candidate

Local candidate following the 6.25 submission audit; GPU acceptance is pending.
NVARC uses the compatible Transformers 4.55.4 runtime and solver repairs from
the 28.89 notebook: LR 5e-5, 32 training examples, 16 inference views and 8
rescoring views. Its queue prioritizes smaller visible inputs. Training health
is checked, per-task deadlines reach training and decoding, and decoded grids
are saved before optional rescoring. No lower-LR NVARC phase is added.

ARCsmith retains the existing multi-test-first hole-filling policy and saved
slot report. Valid NVARC answers stay in place. No confidence routing is added.
The existing residual-time policy and public 40-minute cap are unchanged.
The small public integration panel is an engineering check, not a score benchmark.
''')
    if public_eval:
        put(notebook['cells'][0], source(notebook['cells'][0]).replace(
            'The small public integration panel is an engineering check, not a score benchmark.',
            'Public acceptance uses four ARC-AGI-2 evaluation tasks (five test outputs): '
            '0934a4d8, 36a08778, 981571dc and aa4ec2a5. NVARC gets up to 20 minutes '
            'including setup for the first three; aa4ec2a5 is deferred to ARCsmith only '
            'on the public side. The full public pipeline stops at 40 minutes. '
            'Scoring runs after models stop and reports NVARC and ensemble top-1/top-2 '
            'plus ARCsmith added solves. Hidden runs use all hidden inputs and do not '
            'apply public IDs, deferral, or the public clock. This reused panel is '
            'runtime/coverage acceptance, not a new independent accuracy estimate.'))
    if isolate_vllm:
        put(notebook['cells'][0], source(notebook['cells'][0]) +
            '\nARCsmith now starts with a separate Python package path, excluding '
            'the NVARC utility packages. A child-process import preflight checks '
            'SciPy, Transformers and vLLM before server startup. This successor '
            'has CPU validation only; the v7 GPU result remains preserved.\n')
    if fast_public:
        put(notebook['cells'][0], source(notebook['cells'][0]) +
            '\n**Faster public validation:** NVARC uses one training pass x eight '
            'geometry variants (8 examples instead of 32), 2 inference views '
            'instead of 16, and 2 rescoring views instead of 8. This is a pipeline '
            'test, not an accuracy comparison. Hidden competition runs retain '
            '32 training examples, 16 inference views and 8 rescoring views.\n')
    notebook['metadata']['arcsmith_runtime_repair'] = {
        'date': '2026-09-25', 'reference_kernel_version': 7,
        'reference_public_score': '28.89', 'reference_source_sha256': reference_sha,
        'status': 'local candidate; no GPU acceptance or competition score',
        'preserved': ['ARCsmith bundle', 'slot ownership', 'residual-time policy'],
        'no_second_nvarc_phase': True,
        'public_evaluation_acceptance': public_eval,
        'isolated_vllm_environment': isolate_vllm,
        'fast_public_augmentations': fast_public,
    }
    # Kaggle's pinned renderer uses the 4.4 schema, which rejects the cell IDs
    # inserted by newer editors. Keep the inherited format and cells consistent.
    notebook['nbformat'] = 4
    notebook['nbformat_minor'] = 4
    for i, cell in enumerate(notebook['cells']):
        s = source(cell)
        cell.pop('id', None)
        if cell['cell_type'] == 'code':
            compile(s.split('\n', 1)[1] if s.startswith('%%writefile ') else s,
                    f'cell-{i}', 'exec')
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ensemble', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--public-eval', action='store_true',
                        help='Use the four-task public evaluation acceptance panel')
    parser.add_argument('--isolate-vllm', action='store_true',
                        help='Exclude NVARC import paths from the ARCsmith server and probe imports')
    parser.add_argument('--fast-public', action='store_true',
                        help='Use 8 training examples, 2 inference views and 2 rescore views only in public validation')
    args = parser.parse_args()
    notebook = repair(json.loads(args.ensemble.read_text()), json.loads(args.reference.read_text()),
                      public_eval=args.public_eval, isolate_vllm=args.isolate_vllm,
                      fast_public=args.fast_public)
    args.output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({'output': str(args.output), 'cells': len(notebook['cells']),
                      'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      'gpu_launched': False, 'uploaded': False}))


if __name__ == '__main__':
    main()
