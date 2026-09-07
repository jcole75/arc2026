"""Stage published DRM runtime and unchanged 5.69 settings without GPU use."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904')
SLUG = 'jcole75/arc2026-drm-w1280-code-20260814'
PREFIX = 'drm/DenoisingRecursionModels/'
CONFIGS = {'cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval.yaml',
    'cfg_full_ttt_airv_support_w1280_c4_halt_detached_eval.yaml',
    'cfg_full_ttt_airv_support_w1280_c4_lr6e5_eval.yaml',
    'cfg_full_ttt_airv_support_w1280_c4_eval.yaml', 'cfg_full_ttt_airv_eval.yaml',
    'drm_support_w1280_c4.yaml', 'drm_width_1024_support.yaml', 'drm_width_1024.yaml'}


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    files, token = [], None
    while True:
        response = api.dataset_list_files(SLUG, page_token=token, page_size=200)
        for item in response.files:
            if not item.name.startswith(PREFIX):
                continue
            rel = Path(item.name.removeprefix(PREFIX))
            if rel.parts[0] == 'configs' and rel.name not in CONFIGS:
                continue
            if rel.suffix in {'.py', '.yaml'} and (len(rel.parts) == 1 or rel.parts[0] in
                    {'models', 'configs', 'utils', 'dataset', 'evaluators', 'diffusion'}):
                files.append((item.name, rel, item.total_bytes))
        token = response.next_page_token
        if not token:
            break
    total = sum(f[2] for f in files)
    assert files and total < 30_000_000, total
    print(f'Staging {len(files)} runtime files, {total} bytes', flush=True)
    runtime = ROOT / 'runtime'
    def download(item):
        name, rel, size = item
        dest = runtime / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            for attempt in range(3):
                result = subprocess.run([str(Path(sys.executable).with_name('kaggle')), 'datasets', 'download',
                    SLUG, '-f', name, '-p', str(dest.parent), '-q'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                if result.returncode == 0:
                    break
                if '429' not in result.stderr or attempt == 2:
                    raise RuntimeError(f'{name}: {result.stderr}')
                print('Rate limited; waiting 30 seconds before retry', flush=True)
                time.sleep(30)
            time.sleep(1)
        assert dest.is_file() and dest.stat().st_size == size, str(dest)
        return str(rel), hashlib.sha256(dest.read_bytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=1) as pool:
        hashes = dict(pool.map(download, files))
    notebook = next(Path('/tmp/drm569-review').glob('*.ipynb'))
    doc = json.loads(notebook.read_text())
    source = '\n'.join(''.join(c.get('source', [])) for c in doc['cells'])
    tree = ast.parse(source)
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'USER_CONFIG' for t in n.targets))
    # Evaluate only the literal settings expression; its sole external value is a Path.
    settings = eval(compile(ast.Expression(node), '<notebook-config>', 'eval'),
                    {'WORKING_ROOT': Path('/kaggle/working'), 'str': str})
    plan = {'status': 'STAGED_NOT_LAUNCHED_GPU_BUSY', 'published_dataset': SLUG,
        'notebook_sha256': hashlib.sha256(notebook.read_bytes()).hexdigest(),
        'original_user_config': settings, 'runtime_sha256': hashes,
        'local_changes_only': ['One RTX3090 instead of four L4 GPUs',
            'Frozen public development30 challenge panel instead of hidden tasks',
            'Local output/checkpoint paths; no solutions passed to generation'],
        'purpose': 'Reproduce the low result before changing any scientific setting',
        'challenge_path': '/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500/suite/challenges.json',
        'scoring': 'Separate host-side scorer only after all generation freezes',
        'launch_gate': 'Current batch test terminal and fresh ownership checks; preserve external owner'}
    (ROOT / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print('STAGED', ROOT, flush=True)


if __name__ == '__main__':
    main()
