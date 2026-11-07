#!/usr/bin/env python3
"""Build the Task 2 Kaggle notebook: Astra's harness with unlimited searches and the faster serving stack.

Writes configs/flash_task2_final.json (the keep map inline) and task2-notebook/arc_prize_2026.ipynb with its
kernel-metadata.json (private, internet off, 4x L4, pinned CP312 image). Nothing is pushed or published here.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', default=str(ROOT / 'experiments/task2/expert-keep-k384.json'))
    ap.add_argument('--settings', default='{"max_num_seqs": 16, "concurrency": 16, "mamba_cache": 112, '
                                          '"chunked_prefill_size": 1024, "max_prefill_tokens": 2048, "memory_fraction": 0.91}')
    ap.add_argument('--out', default=str(ROOT / 'task2-notebook'))
    a = ap.parse_args()
    cfg = json.loads((ROOT / 'configs/flash_task2.json').read_text())
    cfg.update(json.loads(a.settings))
    keep = json.loads(Path(a.keep).read_text())
    cfg['expert_keep'] = {'original_experts': keep['original_experts'], 'num_experts': keep['num_experts'],
                          'layers': keep['layers']}
    path = ROOT / 'configs/flash_task2_final.json'
    path.write_text(json.dumps(cfg, indent=1))
    import build_notebook
    build_notebook.build('flash', str(path), a.out)
    meta_path = Path(a.out) / 'kernel-metadata.json'
    meta = json.loads(meta_path.read_text())
    meta.update(title='ARC 2026 Verified Search Task2', is_private=True, enable_internet=False)
    meta['id'] = meta['id'].split('/')[0] + '/arc-2026-verified-search-task2'
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: cfg[k] for k in ('attempts', 'max_num_seqs', 'mamba_cache', 'chunked_prefill_size',
                                          'request_timeout', 'prefetch_pages', 'drop_cache_after_load')}))


if __name__ == '__main__':
    main()
