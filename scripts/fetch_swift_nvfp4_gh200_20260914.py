#!/usr/bin/env python3
"""Stage the pinned Swift NVFP4 vLLM checkpoint on GH200 NFS, without GPU use."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import snapshot_download


REPO = 'ukisai/Swift-Qwen3.8-27B-NVFP4'
REVISION = 'c282aa2636bd4f7efbbced64b55271d62b326f9b'
BASE = Path('/lambda/nfs/east-3/arc2026-drm/models')
DESTINATION = BASE / 'swift_qwen38_27b_nvfp4_20260914'
STAGING = BASE / 'swift_qwen38_27b_nvfp4_20260914.partial'
WEIGHTS = {
    'model-00001-of-00002.safetensors': 19967515360,
    'model-00002-of-00002.safetensors': 7734875448,
    'model_mtp.safetensors': 849400392,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if DESTINATION.exists():
        receipt = DESTINATION / 'MODEL_READY.json'
        if not receipt.is_file() or json.loads(receipt.read_text()).get('revision') != REVISION:
            raise RuntimeError(f'Existing destination lacks matching receipt: {DESTINATION}')
        print(receipt.read_text())
        return
    if not Path('/lambda/nfs/east-3').is_mount():
        raise RuntimeError(f'Model NFS is not mounted: {BASE}')
    STAGING.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=str(STAGING),
                      max_workers=2, ignore_patterns=['*.png', '.gitattributes', 'README.md'])
    for name, size in WEIGHTS.items():
        path = STAGING / name
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f'Missing or incorrectly sized pinned weight: {name}')
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                 'model.safetensors.index.json', 'chat_template.jinja'):
        if not (STAGING / name).is_file():
            raise RuntimeError(f'Missing model metadata: {name}')
    files = []
    for path in sorted(STAGING.iterdir()):
        if path.is_file():
            files.append({'name': path.name, 'bytes': path.stat().st_size,
                          'sha256': sha256(path)})
    receipt = {'repo': REPO, 'revision': REVISION, 'verified_unix': time.time(),
               'files': files, 'weight_bytes': sum(WEIGHTS.values())}
    (STAGING / 'MODEL_READY.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    STAGING.rename(DESTINATION)
    print(json.dumps({'destination': str(DESTINATION), 'revision': REVISION,
                      'files': len(files), 'weight_bytes': receipt['weight_bytes']}))


if __name__ == '__main__':
    main()
