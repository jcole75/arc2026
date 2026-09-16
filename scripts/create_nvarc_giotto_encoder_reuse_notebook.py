"""Build the NVARC primary / Giotto encoder-reuse fallback deployment.

Reuse the exact three-file overlay already accepted on Kaggle, rather than
silently including unrelated changes in the current research checkout.
"""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import json
from pathlib import Path

from scripts.create_qwen93k_secondary_fallback_notebooks import build_notebook as build_base
from scripts.kaggle_ensemble_storage import audit_nvarc_storage_policy

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'notebooks/arc2026-giotto-fork-encoder-reuse-kaggle.ipynb'
OUTPUT = ROOT / 'notebooks/arc2026-nvarc4b-giotto-encoder-reuse-kaggle.ipynb'
# Extend the original four-task NVARC smoke with four tasks from the fixed
# Giotto smoke. No solution labels are consulted by this builder.
SMOKE_IDS = ['0934a4d8', '36a08778', '981571dc', 'aa4ec2a5',
             '13e47133', '247ef758', '28a6681f', '3a25b0d8']
EXPECTED = {
    'pipeline_orchestrator.py': 'f96247dad062493bc5e7fa84bda17442caf101826b3ffed6b9c41717d48a91ed',
    'distributed_executor.py': '8b1c12f98133ea4cd3e27a1c432272f73bd61ec3368abe88628556a9efc9506c',
    'giotto.py': '2e567d5541964cb2f468b78a6f8c9cc873c7da50af6be85644390bcb432513ac',
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Notebook contract changed: ' + old[:100])
    return source.replace(old, new, 1)


def frozen_overlay():
    nb = json.loads(FROZEN.read_text())
    sources = [''.join(c['source']) for c in nb['cells']]
    source, = [s for s in sources if '# Standalone Giotto storage bootstrap' in s]
    overlay = source.split('# Standalone Giotto storage bootstrap', 1)[0]
    scope = {}
    exec(overlay, scope)
    items = scope['_GIOTTO_STORAGE_FILES']
    if {i['filename']: i['patched_sha256'] for i in items} != EXPECTED:
        raise ValueError('Frozen, accepted Kaggle overlay changed')
    for item in items:
        raw = gzip.decompress(base64.b64decode(item['payload']))
        if hashlib.sha256(raw).hexdigest() != item['patched_sha256']:
            raise ValueError('Frozen payload hash mismatch')
        compile(raw.decode(), item['filename'], 'exec')
    return overlay


BOOTSTRAP = '''import os
from pathlib import Path
import sys


def run():
    from giotto_verified_overlay import install_ensemble_giotto_storage
    root = Path(__file__).resolve().parent
    install_ensemble_giotto_storage(root)
    from src.modules import utils
    original_copy = utils.copy_code_from_dataset

    def use_verified_runtime():
        # The parent already extracted the mounted dataset into this isolated
        # root. A second copy into /kaggle/working is unnecessary and can expose
        # unpatched modules to child processes. Revalidate the owned copy.
        install_ensemble_giotto_storage(root)
        print('Giotto using verified isolated runtime:', root, flush=True)
        return True

    utils.copy_code_from_dataset = use_verified_runtime
    try:
        from src import main
        for name in ('src.main', 'src.modules.pipeline_orchestrator',
                     'src.modules.distributed_executor'):
            module = sys.modules.get(name)
            if module is not None and not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError('Giotto imported outside verified runtime: ' + name)
        main.main()
    finally:
        utils.copy_code_from_dataset = original_copy


if __name__ == '__main__':
    run()
'''


def build_notebook():
    nb = build_base('giotto')
    overlay = frozen_overlay()
    changes = []
    for i, cell in enumerate(nb['cells']):
        source = ''.join(cell['source'])
        original = source
        if i == 0:
            source = '''# ARC 2026 — NVARC 93k → Giotto with encoder reuse

NVARC runs first with task-local LoRA and 4/2/1 augmentation passes.
Giotto fills genuinely missing slots first, then label-free invalid candidates
if time remains. Valid primary predictions are preserved and every merge is atomic.

Giotto uses the accepted encoder-reuse scorer and checkpoint cleanup: full FT,
one epoch, effective microbatch 2 with accumulation 2, 40 views × 2 beams,
D4 / 8 color permutations / 4 demo reorders, row traversal, score-first ranking.
Only unresolved query items are sent to Giotto. NVARC does not save adapters.

The visible run uses eight fixed evaluation tasks and a two-hour wall budget.
Competition reruns use all hidden tasks, a 12-hour wall budget, reserve 3.5 hours
for Giotto, and retain a fifteen-minute final buffer. Both solver process trees
have enforced deadlines, measured from the first executable notebook cell.
Early NVARC completion gives
Giotto the remaining time. This upload is a smoke run, not a scored submission.
'''
        elif i == 1:
            source = ('# Start the shared clock before setup and solver imports.\n'
                      'import os, time\n'
                      'os.environ.setdefault("ARC_ENSEMBLE_START_UNIX", str(time.time()))\n')
            cell['cell_type'] = 'code'
        elif i == 2:
            source = replace_once(source,
                'EVAL_ONLY_KEYS = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]',
                'EVAL_ONLY_KEYS = ' + repr(SMOKE_IDS))
            source = replace_once(source, 'ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60',
                                  'ENSEMBLE_FINAL_BUFFER_SECONDS = 15 * 60')
            source = replace_once(source, '    payload = {\n        "start": time.time(),',
                                  '    start = float(os.environ.get("ARC_ENSEMBLE_START_UNIX") or time.time())\n'
                                  '    payload = {\n        "start": start,')
            source = replace_once(source, '"hard_stop": time.time() + int(ENSEMBLE_TOTAL_SECONDS)',
                                  '"hard_stop": start + int(ENSEMBLE_TOTAL_SECONDS)')
            source += '''\n# Visible smoke limits never restrict competition reruns.
if not is_rerun():
    ENSEMBLE_TOTAL_SECONDS = 2 * 3600
    ENSEMBLE_DRM_RESERVE_SECONDS = 3600
    ENSEMBLE_FINAL_BUFFER_SECONDS = 3 * 60
    TOTAL_RUN_SECONDS = 3600
    TIMEOUT_SAFETY_SECONDS = 3 * 60
'''
        elif 'Starting Qwen 93k primary solver...' in source:
            helper = (ROOT / 'scripts/kaggle_ensemble_deadline.py').read_text()
            compile(helper, 'ensemble_deadline.py', 'exec')
            source = ('from pathlib import Path\nimport sys\nimport settings as CFG\n'
                      'Path("ensemble_deadline.py").write_text(' + repr(helper) + ')\n'
                      'from ensemble_deadline import run_bounded_stage\n'
                      'clock = CFG.persist_ensemble_clock()\n'
                      'primary_stop = min(clock["start"] + CFG.TOTAL_RUN_SECONDS,\n'
                      '                   clock["hard_stop"] - CFG.ENSEMBLE_FINAL_BUFFER_SECONDS)\n'
                      'print("Starting Qwen 93k primary solver...", flush=True)\n'
                      'primary_result = run_bounded_stage(\n'
                      '    [sys.executable, "run_all.py"], deadline=primary_stop,\n'
                      '    receipt_path="nvarc_deadline_receipt.json")\n'
                      'print("run_all.py return code:", primary_result["returncode"], flush=True)\n')
        elif '_GIOTTO_STORAGE_FILES =' in source:
            # Keep the extraction body, replacing its generated current-source
            # overlay with the exact payload accepted in the standalone smoke.
            anchor = 'from pathlib import Path\nimport os\nimport shutil\nimport zipfile\n'
            prefix, body = source.split(anchor, 1)
            source = overlay + anchor + body
            source = replace_once(source, '    SECONDARY_RUNTIME_READY = True',
                '    (runtime_root / "giotto_verified_overlay.py").write_text(' + repr(overlay) + ')\n'
                '    (runtime_root / "run_verified_giotto.py").write_text(' + repr(BOOTSTRAP) + ')\n'
                '    SECONDARY_RUNTIME_READY = True')
        elif 'Starting giotto phase:' in source:
            source = replace_once(source, '"GIOTTO_MAX_TRAIN_BATCH_SIZE": "4"',
                                  '"GIOTTO_MAX_TRAIN_BATCH_SIZE": "2"')
            source = replace_once(source, '"GIOTTO_ADAPTIVE_ENABLED": "false",',
                '"GIOTTO_ADAPTIVE_ENABLED": "false",\n'
                '        "GIOTTO_SCORING_ENCODER_REUSE": "true",\n'
                '        "GIOTTO_CLEANUP_AFTER_PERSIST": "true",\n'
                '        "ARC_DISABLE_UNSLOTH_IMPORT": "1",\n')
            source = replace_once(source, '[sys.executable, "-u", "-m", "src.main"]',
                '[sys.executable, "-u", str(runtime_root / "run_verified_giotto.py")]')
            start = source.index('    process = subprocess.Popen(')
            end = source.index('    print("Secondary phase finished:', start)
            source = (source[:start] + '''    signature = None
    def refresh_phase():
        global signature
        if submission_path.is_file():
            stat = submission_path.stat()
            current = (stat.st_mtime_ns, stat.st_size)
            if current != signature:
                publish("group_commit", phase_name)
                signature = current

    from ensemble_deadline import run_bounded_stage
    stage_result = run_bounded_stage(
        [sys.executable, "-u", str(runtime_root / "run_verified_giotto.py")],
        cwd=str(output_dir), env=env, deadline=stage_hard_stop,
        progress=refresh_phase, poll_seconds=poll_seconds,
        receipt_path=output_dir / "deadline_receipt.json",
    )
    if submission_path.is_file():
        publish("phase_final", phase_name)
    code = stage_result["returncode"]
''' + source[end:])
        elif 'stage_hard_stop = hard_stop - drm_reserve' in source:
            source = replace_once(source, 'stage_hard_stop = hard_stop - drm_reserve',
                'stage_hard_stop = hard_stop - drm_reserve - CFG.ENSEMBLE_FINAL_BUFFER_SECONDS')
        if source != original:
            changes.append(i)
        cell['source'] = source.splitlines(keepends=True)
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
            compile(source.split('\n', 1)[1] if source.startswith('%%') else source,
                    f'ensemble-cell-{i}', 'exec')
    if len(changes) != 7:
        raise ValueError('Expected seven changed configuration/integration cells: ' + repr(changes))
    audit_nvarc_storage_policy(nb)
    return nb


if __name__ == '__main__':
    nb = build_notebook()
    OUTPUT.write_text(json.dumps(nb, indent=1) + '\n')
    print(OUTPUT)
    print(json.dumps(audit_nvarc_storage_policy(nb), indent=2))
