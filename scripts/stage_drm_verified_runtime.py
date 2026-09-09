"""Stage a verified published DRM runtime with explicit, recorded repairs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from upload_drm_asset_to_kaggle import _upload
from upload_to_kaggle import setup_kaggle_credentials


FROZEN = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904')
ROOT = Path(__file__).resolve().parents[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage(destination: Path, dataset_id: str, overlays: dict[str, Path]) -> Path:
    expected = json.loads((FROZEN / 'plan.json').read_text())['runtime_sha256']
    files = {}
    for name, digest in expected.items():
        data = (FROZEN / 'runtime' / name).read_bytes()
        if sha(data) != digest:
            raise ValueError(f'Frozen runtime hash mismatch: {name}')
        files[name] = data
    changes = {}
    for name, path in overlays.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or relative.suffix != '.py':
            raise ValueError(f'Invalid runtime overlay: {name}')
        data = path.read_bytes()
        compile(data, name, 'exec')
        changes[name] = {'original_sha256': expected.get(name),
                         'source': str(path.resolve()), 'sha256': sha(data)}
        files[name] = data
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {'runtime_sha256': {name: sha(data) for name, data in sorted(files.items())},
                'original_runtime_sha256': expected, 'overlays': changes,
                'source_plan': str(FROZEN / 'plan.json')}
    manifest_path = destination / 'runtime_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    with zipfile.ZipFile(destination / 'drm.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr('DenoisingRecursionModels/' + name, data)
    with zipfile.ZipFile(destination / 'drm.zip') as archive:
        for name, digest in manifest['runtime_sha256'].items():
            if sha(archive.read('DenoisingRecursionModels/' + name)) != digest:
                raise ValueError(f'Archive verification failed: {name}')
    (destination / 'dataset-metadata.json').write_text(json.dumps({
        'id': dataset_id, 'title': 'ARC2026 DRM Verified Runtime 20260907',
        'isPrivate': True, 'licenses': [{'name': 'other'}]}, indent=2) + '\n')
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT / 'dist/drm-verified-runtime-20260907')
    parser.add_argument('--dataset-id', default='jcole75/arc2026-drm-verified-code-20260907')
    parser.add_argument('--overlay', action='append', default=[], metavar='RELATIVE=SOURCE')
    parser.add_argument('--upload', action='store_true')
    args = parser.parse_args()
    overlays = {}
    for value in args.overlay:
        name, separator, path = value.partition('=')
        if not separator or name in overlays:
            parser.error('Each overlay must be a unique RELATIVE=SOURCE pair')
        overlays[name] = Path(path)
    manifest = stage(args.destination, args.dataset_id, overlays)
    print(manifest)
    if args.upload:
        if not setup_kaggle_credentials():
            raise RuntimeError('Kaggle credentials unavailable')
        _upload(args.destination, dataset_id=args.dataset_id,
                version_note='Frozen published runtime with explicit audited repairs',
                dir_mode='skip')


if __name__ == '__main__':
    main()
