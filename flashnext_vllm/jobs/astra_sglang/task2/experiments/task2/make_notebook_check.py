#!/usr/bin/env python3
"""Private Kaggle check of the deliverable notebook itself (task2-notebook/arc_prize_2026.ipynb).

Differences from the deliverable, all in the first code cell / CONFIG cell: public evaluation input, a short
RUNTIME_HOURS, the 28 holdout task ids, and no in-notebook scoring (the final cell's solution read is removed;
the submission is scored locally after download). Nothing else changes.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=1.0)
    ap.add_argument('--out', default=str(ROOT / 'experiments/task2/kaggle/notebook-check'))
    ap.add_argument('--title', default='ARC Astra T2 Notebook Check')
    ap.add_argument('--all-tasks', action='store_true', help='all 120 public evaluation tasks')
    ap.add_argument('--coredump', action='store_true', help='CUDA core dump on a GPU exception (crash localization)')
    a = ap.parse_args()
    src = ROOT / 'task2-notebook'
    nb = json.loads((src / 'arc_prize_2026.ipynb').read_text())
    cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    first = ''.join(cells[0]['source'])
    old_eval = 'EVALUATE_PUBLIC = os.environ.get("ARC_EVALUATE_PUBLIC", "0") == "1"'
    old_hours = 'RUNTIME_HOURS = min(11.5, float(os.environ.get("ARC_HOURS", "11.5")))'
    assert old_eval in first and old_hours in first
    first = first.replace(old_eval, 'EVALUATE_PUBLIC = True').replace(old_hours, f'RUNTIME_HOURS = {a.hours!r}')
    cells[0]['source'] = first.splitlines(True)
    config = next(c for c in cells if ''.join(c['source']).startswith('CONFIG = '))
    text = ''.join(config['source'])
    marker = '(WORK/"run-config.json").write_text(json.dumps(CONFIG, indent=2))'
    assert marker in text
    ids = json.loads((ROOT / 'results-20261105/holdout28_task_ids.json').read_text())
    extra = {} if a.all_tasks else {'task_ids': ids}
    if a.coredump:
        extra['server_env'] = {'CUDA_ENABLE_COREDUMP_ON_EXCEPTION': '1',
            'CUDA_COREDUMP_GENERATION_FLAGS': 'skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory',
            'CUDA_COREDUMP_FILE': '/kaggle/working/cuda-core.%h.%p'}
    text = text.replace(marker, f'CONFIG.update({extra!r})\n' + marker)
    config['source'] = text.splitlines(True)
    last = cells[-1]
    body = ''.join(last['source'])
    assert 'solution_path' in body
    body = body.split('if split == "evaluation":')[0] + 'print("Scoring is done offline from submission.json.")\n'
    body = body.replace('validate_submission(TASKS, SUBMISSION)',
                        'validate_submission({t: TASKS[t] for t in CONFIG.get("task_ids") or TASKS}, SUBMISSION)')
    last['source'] = body.splitlines(True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'arc_prize_2026.ipynb').write_text(json.dumps(nb))
    meta = json.loads((src / 'kernel-metadata.json').read_text())
    username = json.loads((Path.home() / '.kaggle/kaggle.json').read_text())['username']
    meta.update(id=f'{username}/' + a.title.lower().replace(' ', '-'), title=a.title, is_private=True, enable_internet=False)
    assert meta['is_private'] and not meta['enable_internet']
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(out, (out / 'arc_prize_2026.ipynb').stat().st_size / 1e6, 'MB', meta['id'])


if __name__ == '__main__':
    main()
