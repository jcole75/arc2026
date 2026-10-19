"""Build and privately upload the standalone eight-task Kaggle wiring smoke."""
import argparse
from pathlib import Path
import subprocess
import sys

from build_notebook import build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kernel-id', default='jcole75/drm1280-2048-codet5-standalone')
    args = parser.parse_args()
    source = build()
    repo = Path(__file__).resolve().parents[2]
    command = [sys.executable, str(repo / 'scripts/push_kaggle_kernel.py'),
               '--source', str(source), '--kernel-id', args.kernel_id,
               '--title', 'DRM1280 2048 CodeT5 Standalone',
               '--competition-source', 'arc-prize-2026-arc-agi-2',
               '--machine-shape', 'NvidiaL4', '--accelerator', 'NvidiaL4',
               '--no-default-datasets', '--no-default-models', '--offline',
               '--timeout', '43200']
    for dataset in ('jcole75/arc2026-drm-w1280-step1600k',
                    'jcole75/arc2026-drm-w2048-step1800k', 'jcole75/codet5-large'):
        command += ['--dataset-source', dataset]
    subprocess.run(command, cwd=repo, check=True)


if __name__ == '__main__':
    main()
