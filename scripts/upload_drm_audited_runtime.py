"""Publish only the frozen, hash-verified runtime, never dirty checkout code."""
import hashlib
import json
from pathlib import Path
import zipfile
from upload_drm_asset_to_kaggle import _upload
from upload_to_kaggle import setup_kaggle_credentials

def main():
    root = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904')
    hashes = json.loads((root / 'plan.json').read_text())['runtime_sha256']
    dest = Path('/home/jcole75/arc2026/dist/drm-audited-runtime-20260905')
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest / 'drm.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, digest in hashes.items():
            data = (root / 'runtime' / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest, name
            archive.writestr('DenoisingRecursionModels/' + name, data)
    (dest / 'dataset-metadata.json').write_text(json.dumps({
        'id': 'jcole75/arc2026-drm-audited-code-20260905',
        'title': 'ARC2026 DRM Audited Code 20260905', 'isPrivate': True,
        'licenses': [{'name': 'other'}]}))
    setup_kaggle_credentials()
    _upload(dest, dataset_id='jcole75/arc2026-drm-audited-code-20260905',
            version_note='Frozen 64-file runtime verified in four-L4 integration test', dir_mode='skip')

if __name__ == '__main__':
    main()
