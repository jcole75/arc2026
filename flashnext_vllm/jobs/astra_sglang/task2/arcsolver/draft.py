"""Adapt the public INT4 MTP checkpoint's metadata without copying weights.

The target/ignore rules follow Daniel Franzen's public Flash-Next launcher.
"""
import hashlib
import json
from pathlib import Path


EXPERT_TARGET = r're:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$'
DENSE_IGNORE = r're:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*'


def prepare_draft(target, source, runtime, work):
    target, source, runtime, work = map(Path, (target, source, runtime, work))
    cfg = json.loads((source/'config.json').read_text())
    quant = cfg['quantization_config']
    assert quant['quant_method'] == 'compressed-tensors'
    group = quant['config_groups']['mtp_routed_experts']
    weights = group['weights']
    assert (weights['num_bits'], weights['group_size'], weights['symmetric']) == (4, 32, True)
    assert group['targets'] in (['RoutedExperts'], [EXPERT_TARGET])
    assert quant.get('ignore', []) in ([], [DENSE_IGNORE])
    group['targets'] = [EXPERT_TARGET]
    quant['ignore'] = [DENSE_IGNORE]
    index = json.loads((source/'model.safetensors.index.json').read_text())
    assert any(k.startswith('mtp.layers.0.mlp.experts.') for k in index['weight_map'])
    names = sorted(set(index['weight_map'].values()))
    for name in names:
        rel = Path(name)
        assert not rel.is_absolute() and '..' not in rel.parts
        assert (source/rel).is_file() and (source/rel).stat().st_size >= 8
    identity = json.dumps({'config':cfg, 'source':str(source.resolve()),
                           'target':str(target.resolve())}, sort_keys=True)
    view = runtime/('draft-view-'+hashlib.sha256(identity.encode()).hexdigest()[:16])
    view.mkdir(parents=True, exist_ok=True)
    (view/'config.json').write_text(json.dumps(cfg, indent=2))
    links = {name:source/name for name in names+['model.safetensors.index.json']}
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                 'generation_config.json', 'preprocessor_config.json',
                 'video_preprocessor_config.json'):
        if (target/name).is_file():links[name] = target/name
    for name, original in links.items():
        link = view/name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            assert link.resolve() == original.resolve()
        elif link.exists():
            raise RuntimeError('Unexpected file in draft metadata view: '+str(link))
        else:link.symlink_to(original.resolve())
    report = {'source':str(source), 'view':str(view), 'weights_copied':False,
              'config_sha256':hashlib.sha256((view/'config.json').read_bytes()).hexdigest(),
              'shards':{name:(source/name).stat().st_size for name in names}}
    (work/'draft-view.json').write_text(json.dumps(report, indent=2))
    return view
