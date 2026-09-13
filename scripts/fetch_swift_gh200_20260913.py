#!/usr/bin/env python3
"""Resume the pinned Swift GGUF into GH200 NFS and verify every byte."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/lambda/nfs/east-3/arc2026-drm/models/swift_qwen38_27b_gguf_20260913')
NAME = 'Swift-Qwen3.8-27B-Q4_K_M.gguf'
REV = 'b12fc8f44af7bdf31a3c3309891acb345d3106a2'
EXPECTED_SIZE = 18024380576
EXPECTED_SHA256 = 'ad5811e291431bd0de1cec0c4004a5eac98daee9850882edac69a823209e88ab'


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / NAME
    if target.exists() and target.stat().st_size > EXPECTED_SIZE:
        raise RuntimeError('Existing model is larger than pinned source')
    if target.exists() and target.stat().st_size < EXPECTED_SIZE:
        subprocess.run([
            'curl', '--fail', '--location', '--retry', '5', '--retry-delay', '5',
            '--continue-at', '-', '--output', str(target),
            f'https://huggingface.co/ukisai/Swift-Qwen3.8-27B-GGUF/resolve/{REV}/{NAME}',
        ], check=True)
    elif not target.exists():
        subprocess.run([
            'curl', '--fail', '--location', '--retry', '5', '--retry-delay', '5',
            '--output', str(target),
            f'https://huggingface.co/ukisai/Swift-Qwen3.8-27B-GGUF/resolve/{REV}/{NAME}',
        ], check=True)
    if target.stat().st_size != EXPECTED_SIZE:
        raise RuntimeError(f'Model size mismatch: {target.stat().st_size}')
    digest = hashlib.sha256()
    with target.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != EXPECTED_SHA256:
        raise RuntimeError(f'Model SHA-256 mismatch: {digest.hexdigest()}')
    receipt = {
        'status': 'verified', 'unix': time.time(), 'path': str(target),
        'revision': REV, 'size': target.stat().st_size, 'sha256': digest.hexdigest(),
    }
    tmp = ROOT / 'VERIFIED.json.tmp'
    tmp.write_text(json.dumps(receipt, indent=2) + '\n')
    tmp.replace(ROOT / 'VERIFIED.json')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
