"""Offline input and runtime checks before any model consumes GPU time."""
import hashlib
import importlib.metadata
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def mounted_path(path):
    path = Path(path)
    if path.exists():
        return str(path)
    # Kaggle supports both legacy /input/slug and newer /input/datasets/owner/slug.
    parts = path.parts
    if len(parts) >= 4 and parts[1:3] == ('kaggle', 'input'):
        slug, suffix = parts[3], parts[4:]
        candidates = [p.joinpath(*suffix) for p in Path('/kaggle/input/datasets').glob(f'*/{slug}')]
        candidates += [p.joinpath(*suffix) for p in Path('/kaggle/input/competitions').glob(slug)]
        matches = [p for p in candidates if p.exists()]
        if len(matches) == 1:
            return str(matches[0])
    raise FileNotFoundError(f'Missing attached input: {path}')


def validate(config):
    from runtime import is_rerun
    import torch
    from transformers import T5ForConditionalGeneration  # Validate import before scheduling workers.
    del T5ForConditionalGeneration
    runtime = {name: importlib.metadata.version(name)
               for name in ('torch', 'transformers', 'tokenizers', 'numpy')}
    if tuple(int(x) for x in runtime['torch'].split('+')[0].split('.')[:2]) < (2, 6):
        raise RuntimeError('This notebook requires PyTorch >=2.6 for local CodeT5 .bin loading')
    print('Runtime:', json.dumps(runtime), flush=True)
    source = 'hidden_challenges' if is_rerun() else 'visible_challenges'
    config[source] = mounted_path(config[source])
    models = {}
    for name, settings in config['models'].items():
        if not settings['enabled']:
            continue
        if name.startswith('drm'):
            path = Path(mounted_path(settings['checkpoint_path']))
            settings['checkpoint_path'] = str(path)
            actual = sha256(path)
            expected = settings.get('checkpoint_sha256')
            if expected and actual != expected:
                raise ValueError(f'{name}: unexpected checkpoint SHA256 {actual}')
            models[name] = {'checkpoint': str(path), 'sha256': actual}
        else:
            path = Path(mounted_path(settings['model_path']))
            settings['model_path'] = str(path)
            model_config = json.loads((path / 'config.json').read_text())
            if model_config.get('tie_word_embeddings', True):
                raise ValueError('CodeT5 requires the fine-tuned checkpoint with untied lm_head')
            expected = settings.get('checkpoint_sha256')
            weights = path / 'pytorch_model.bin'
            if not weights.exists():
                raise FileNotFoundError(weights)
            actual = sha256(weights)
            if expected and actual != expected:
                raise ValueError('Unexpected CodeT5 weights checksum')
            models[name] = {'checkpoint': str(path), 'sha256': actual}
    config['verified_models'] = models
    config['runtime_versions'] = runtime
    return config
