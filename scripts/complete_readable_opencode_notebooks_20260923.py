"""Finalize readable notebooks with bounded, real public model validation."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace_assignment(source, name, value):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1]) + f'{name} = {value!r}\n' + ''.join(lines[node.end_lineno:])


def replace_function(source, name, value):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1]) + value.rstrip() + '\n\n' + ''.join(lines[node.end_lineno:])


def finalise(notebook, kind):
    def text(cell):
        return ''.join(cell['source']) if isinstance(cell['source'],list) else cell['source']
    def put(cell, source):
        cell['source'] = source.splitlines(keepends=True)
    def code(source):
        return {'cell_type':'code','source':source.splitlines(keepends=True),
                'metadata':{},'execution_count':None,'outputs':[]}

    helper = (ROOT/'scripts/opencode_inline_acceptance_20260923.py').read_text()
    if kind=='opencode':
        # Exercise the real multi-query task path in the standalone canary.
        helper=helper.replace('"0d3d703e"','"25ff71a9"')
    bootstrap = helper + f'\nINLINE_VALIDATION_INFO = prepare_inline_acceptance({kind!r})\n'
    notebook['cells'].insert(1,code(bootstrap))
    put(notebook['cells'][0],text(notebook['cells'][0]).replace(
        'A visible OpenCode run has a two-hour budget and scores in a separate host process.',
        'Visible runs execute a 40-minute public training integration test and score after the solver stops.'
    ).replace('Visible runs perform structural checks.',
              'Visible runs execute both models on a fixed three-task public training integration panel.'))
    put(notebook['cells'][0],text(notebook['cells'][0]) + '\nPublic validation uses 67a3c6ac, 3c9b0459, and 0d3d703e from the attached training split. '
        'For the ensemble, NVARC attempts the first task; ARCsmith fills the other two. '
        'This validates execution and answer preservation, not competition accuracy. Hidden reruns use the full test input and ignore the public panel.\n')
    if kind=='opencode':
        put(notebook['cells'][0],text(notebook['cells'][0]).replace('0d3d703e','25ff71a9')+
            '\nThe standalone panel includes a real two-test-input task to exercise multi-test-first scheduling and shared-solver publication.\n')
    for cell in notebook['cells']:
        source=text(cell)
        if cell['cell_type'] != 'code' or source.startswith('%%writefile '):
            continue
        if 'SETTINGS = {' in source:
            tree=ast.parse(source)
            node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SETTINGS' for t in n.targets))
            settings=ast.literal_eval(node.value)
            settings.update(visible_max_seconds=2400,visible_archive_reserve_seconds=120)
            source=replace_assignment(source,'SETTINGS',settings)
        if kind=='ensemble':
            # Enable execution gates, but keep is_rerun() and challenge selection honest.
            lines=source.splitlines(keepends=True)
            for node in ast.parse(source).body:
                if isinstance(node,ast.If):
                    test=ast.unparse(node.test)
                    if test=='CFG.is_rerun()':
                        lines[node.lineno-1]=lines[node.lineno-1].replace('CFG.is_rerun()', '(CFG.is_rerun() or CFG.PUBLIC_VALIDATION)')
                    elif test=='not CFG.is_rerun()':
                        lines[node.lineno-1]=lines[node.lineno-1].replace('not CFG.is_rerun()', 'not (CFG.is_rerun() or CFG.PUBLIC_VALIDATION)')
            source=''.join(lines)
            source=source.replace('int(clock.get("total_seconds", -1)) != 12 * 3600',
                'int(clock.get("total_seconds", -1)) != (2400 if CFG.PUBLIC_VALIDATION else 12 * 3600)')
            source=source.replace('allowed = None if CFG.is_rerun() else getattr(CFG, "EVAL_ONLY_KEYS", None)',
                'allowed = None if (CFG.is_rerun() or CFG.PUBLIC_VALIDATION) else getattr(CFG, "EVAL_ONLY_KEYS", None)')
            source=source.replace('if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):',
                'if hidden_rerun():')
            source=source.replace('_early_start = time.time()', '_early_start = INLINE_VALIDATION_INFO["started_unix"]')
            if 'Published raw NVARC fail-safe submission:' in source:
                source=source.replace(
                    '    nvarc = json.loads(final_path.read_text()) if final_path.is_file() else empty_submission(challenges)\n'
                    '    atomic_write_json(nvarc_path, nvarc)',
                    '    nvarc_bytes = final_path.read_bytes()\n'
                    '    nvarc = json.loads(nvarc_bytes)\n'
                    '    _atomic_write_bytes(nvarc_path, nvarc_bytes)')
                source=source.replace(
                    '    atomic_write_json(final_path, nvarc)',
                    '    # Keep the exact bytes bound to the successful primary receipt.\n'
                    '    # Re-serializing even identical JSON changes its file checksum.\n'
                    '    _atomic_write_bytes(final_path, nvarc_bytes)')
        put(cell,source)

    if kind=='ensemble':
        cfg=next(c for c in notebook['cells'] if text(c).startswith('%%writefile settings.py\n'))
        settings=text(cfg).split('\n',1)[1]
        settings=replace_function(settings,'is_rerun','''def is_rerun() -> bool:
    return os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() not in {"", "0", "false", "no", "off"}
''')
        settings=replace_function(settings,'compute_end_time','''def compute_end_time() -> float:
    if PUBLIC_VALIDATION:
        return float(os.environ["ARC_INLINE_PRIMARY_STOP"])
    clock_path = "/kaggle/working/nvarc_opencode_clock.json"
    if os.path.isfile(clock_path):
        import json
        with open(clock_path) as handle:
            clock = json.load(handle)
        return min(time.time() + TOTAL_RUN_SECONDS, float(clock["hard_stop"])) - TIMEOUT_SAFETY_SECONDS
    return time.time() + TOTAL_RUN_SECONDS - TIMEOUT_SAFETY_SECONDS
''')
        settings+='''
# Public engineering validation only; the hidden task path is never replaced.
PUBLIC_VALIDATION = not is_rerun() and os.getenv("ARC_INLINE_PUBLIC_VALIDATION") == "1"
if PUBLIC_VALIDATION:
    EVALUATION_CHALLENGES_PATH = os.environ["ARC_INLINE_CHALLENGES"]
    EVAL_ONLY_KEYS = ["67a3c6ac"]
'''
        put(cfg,'%%writefile settings.py\n'+settings)
        # Scoring belongs to the final host-only check, after both models stop.
        publisher=next(c for c in notebook['cells'] if text(c).startswith('%%writefile make_submission.py\n'))
        publisher_source=text(publisher).split('\n',1)[1].replace(
            'if not CFG.is_rerun() and ',
            'if not (CFG.is_rerun() or CFG.PUBLIC_VALIDATION) and ')
        put(publisher,'%%writefile make_submission.py\n'+publisher_source)
        for cell in notebook['cells']:
            source=text(cell)
            if source.startswith('%%writefile '):continue
            if 'expected_runtime_hashes = ' in source:
                node=next(n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected_runtime_hashes' for t in n.targets))
                hashes=ast.literal_eval(node.value)
                for name,body in [('settings.py',settings),('make_submission.py',publisher_source)]:
                    hashes[name]=sorted({hashlib.sha256(body.encode()).hexdigest(),hashlib.sha256((body.rstrip('\n')+'\n').encode()).hexdigest()})
                put(cell,replace_assignment(source,'expected_runtime_hashes',hashes))

    runtime=text(notebook['cells'][-1])
    runtime=runtime.replace('if HIDDEN_RERUN:\n    raise RuntimeError("Public-only diagnostic refuses competition reruns")\n','')
    runtime=runtime.replace('STARTED = time.time()', 'STARTED = INLINE_VALIDATION_INFO["started_unix"]')
    public_select='''    if INLINE_VALIDATION_INFO.get("enabled") and not HIDDEN_RERUN:
        return Path(INLINE_VALIDATION_INFO["challenge_path"])
'''
    header='def _competition_file(mode):\n' if kind=='opencode' else 'def _competition_file(hidden):\n'
    runtime=runtime.replace(header,header+public_select)
    if kind=='opencode':
        runtime=runtime.replace('if COMPETITION_MODE == "visible_evaluation":',
            'if COMPETITION_MODE == "visible_evaluation" and not INLINE_VALIDATION_INFO.get("enabled"):')
    else:
        runtime=runtime.replace('HIDDEN_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true", "yes", "on"}',
            'HIDDEN_RERUN = hidden_rerun()')
        runtime=runtime.replace('if not HIDDEN_RERUN:\n            STATE["status"] = "visible_structural_preflight_only"',
            'if not HIDDEN_RERUN and not INLINE_VALIDATION_INFO.get("enabled"):\n            STATE["status"] = "visible_structural_preflight_only"')
        runtime=runtime.replace('if remaining() < 4200:',
            'if remaining() < (180 if INLINE_VALIDATION_INFO.get("enabled") else 4200):')
        handoff_arg = '"--challenges", str(panel), "--nvarc-submission", str(baseline),'
        if runtime.count(handoff_arg) != 1:
            raise ValueError('expected one ensemble runner handoff')
        runtime=runtime.replace(handoff_arg, handoff_arg + '\n'
            '        "--slot-report", "/kaggle/working/nvarc_slot_report.json",')
        put(notebook['cells'][0], text(notebook['cells'][0]) +
            '\nAdmission repair (2026-09-24): ARCsmith uses the exact saved NVARC slot report. '
            'Missing or malformed reports stop the optional stage; valid primary answers, '
            'including decoded zero grids and input-copy predictions, retain their slots. '
            'Confidence-based rerouting is not enabled.\n')
    # Remove shadowed legacy definitions so the visible source has one implementation.
    tree=ast.parse(runtime); funcs={}
    for node in tree.body:
        if isinstance(node,ast.FunctionDef):funcs.setdefault(node.name,[]).append(node)
    lines=runtime.splitlines(keepends=True)
    for node in sorted([n for values in funcs.values() for n in values[:-1]],key=lambda n:n.lineno,reverse=True):
        del lines[node.lineno-1:node.end_lineno]
    runtime=''.join(lines)
    compile(runtime,'inline-runtime','exec')
    runtime+='''\nif INLINE_VALIDATION_INFO.get("enabled"):
    finish_inline_acceptance(INLINE_VALIDATION_INFO, STATE, WORK)
elif STATE.get("status") in {"error", "competition_phase_incomplete"}:
    raise RuntimeError("Solver pipeline failed; inspect FINAL_RECEIPT.json")
'''
    if kind=='ensemble':
        # A failed optional stage must not discard a valid primary submission.
        # Public integration still fails loudly above; hidden recovery checks
        # the actual files and retained slots rather than trusting a status flag.
        recovery='''def require_preserved_primary_after_failure():
    challenges = _load_challenges(_competition_file(True))
    primary = json.loads(Path("/kaggle/working/nvarc_submission.json").read_text())
    candidate = json.loads(ROOT_SUBMISSION.read_text())
    slots = json.loads(Path("/kaggle/working/nvarc_slot_report.json").read_text())
    if not _valid_submission(primary, challenges) or not _valid_submission(candidate, challenges):
        raise RuntimeError("OpenCode failed and no valid full-shape primary submission remains")
    checked = _retained_primary_slots(primary, candidate, slots)
    STATE["optional_opencode_failure_recovery"] = {
        "valid_submission_preserved": True, "retained_slots_checked": checked,
        "opencode_status": STATE.get("status"), "opencode_error": STATE.get("error"),
    }
    write_json("FINAL_RECEIPT.json", STATE)
    print("OpenCode failed; preserved the validated NVARC submission.", flush=True)

'''
        runtime=runtime.replace('\nmain()\n', '\n'+recovery+'main()\n')
        runtime=runtime.replace(
            '    raise RuntimeError("Solver pipeline failed; inspect FINAL_RECEIPT.json")',
            '    require_preserved_primary_after_failure()')
    put(notebook['cells'][-1],runtime)
    notebook['metadata']['arc2026_readable_source']['validation_policy']='bounded-real-public-training-integration; hidden inputs unchanged'
    for i,cell in enumerate(notebook['cells']):
        cell['id']=f'arc26-{kind}-{i:02d}-{hashlib.sha256(text(cell).encode()).hexdigest()[:8]}'
    return notebook
