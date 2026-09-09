"""Extend a frozen Giotto storage-repaired notebook with scalar encoder reuse.

The mounted dataset stays fixed. Only two scorer functions are transplanted
from local source; all other published Giotto code and notebook recipe survive.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path


PUBLISHED_GIOTTO_SHA256 = '2a98174e7399b825bd1a477533c52aad4bcfb5e7593957ff22186f304f1a9887'
ROOT = Path(__file__).resolve().parents[1]


def scorer_overlay(published: str, local: str) -> str:
    if hashlib.sha256(published.encode()).hexdigest() != PUBLISHED_GIOTTO_SHA256:
        raise ValueError('Published Giotto source hash changed')
    def functions(source):
        return {n.name:n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    old, new = functions(published), functions(local)
    name = '_batched_component_loglikelihoods'
    # Require the same baseline scorer: the one opt-in branch is the only
    # change allowed inside the existing function.
    stripped = copy.deepcopy(new[name])
    branch = stripped.body.pop(1)
    if 'GIOTTO_SCORING_ENCODER_REUSE' not in ast.unparse(branch):
        raise ValueError('Encoder reuse dispatch contract changed')
    if ast.dump(stripped) != ast.dump(old[name]):
        raise ValueError('Unrelated scorer changes would enter the smoke')
    replacement = ast.get_source_segment(local,new['_encoder_reuse_component_loglikelihoods'])
    replacement += '\n\n\n' + ast.get_source_segment(local,new[name])
    lines = published.splitlines(keepends=True)
    result = ''.join(lines[:old[name].lineno-1]) + replacement + '\n' + ''.join(lines[old[name].end_lineno:])
    compile(result,'giotto-encoder-reuse.py','exec')
    return result


def prepare_notebook(notebook: dict, published: str, local: str) -> tuple[dict,dict]:
    patched = scorer_overlay(published,local).encode()
    item = {'filename':'giotto.py', 'original_sha256':PUBLISHED_GIOTTO_SHA256,
            'patched_sha256':hashlib.sha256(patched).hexdigest(),
            'payload':base64.b64encode(gzip.compress(patched,mtime=0)).decode('ascii')}
    result = copy.deepcopy(notebook)
    changed = []
    for index,cell in enumerate(result['cells']):
        if cell.get('cell_type') != 'code':
            continue
        source = ''.join(cell['source'])
        if '# Standalone Giotto storage bootstrap' in source:
            assignment = next(n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                              and any(isinstance(t,ast.Name) and t.id=='_GIOTTO_STORAGE_FILES' for t in n.targets))
            items = ast.literal_eval(assignment.value)
            if [i['filename'] for i in items] != ['pipeline_orchestrator.py','distributed_executor.py']:
                raise ValueError('Expected original two-file storage bootstrap')
            items.append(item)
            lines = source.splitlines(keepends=True)
            source = ''.join(lines[:assignment.lineno-1]) + '_GIOTTO_STORAGE_FILES = ' + repr(items) + '\n' + ''.join(lines[assignment.end_lineno:])
            source = source.replace('"src.modules.distributed_executor",',
                                    '"src.modules.distributed_executor", "src.modules.giotto",',1)
            anchor = '_gs_os.environ["GIOTTO_CLEANUP_AFTER_PERSIST"] = "true"'
            if source.count(anchor)!=1:
                raise ValueError('Storage environment anchor changed')
            source = source.replace(anchor,anchor+'\n_gs_os.environ["GIOTTO_SCORING_ENCODER_REUSE"] = "true"',1)
            cell['source'] = source.splitlines(keepends=True)
            changed.append(index)
        cell['outputs'] = []
        cell['execution_count'] = None
        compile(''.join(cell['source']),f'giotto-smoke-cell-{index}','exec')
    if len(changed)!=1:
        raise ValueError('Expected exactly one launch cell')
    for index,(before,after) in enumerate(zip(notebook['cells'],result['cells'],strict=True)):
        if index not in changed and before['source']!=after['source']:
            raise ValueError('Recipe cells changed')
    receipt = {'changed_cells':changed, 'solver_recipe_changed':False,
               'encoder_reuse':True, 'decoder_batch_size':1,
               'giotto_overlay':{k:v for k,v in item.items() if k!='payload'},
               'competition_submitted':False}
    return result,receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--published-giotto',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    notebook,receipt=prepare_notebook(json.loads(args.source.read_text()),
        args.published_giotto.read_text(),(ROOT/'src/modules/giotto.py').read_text())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(notebook,indent=1)+'\n')
    args.output.with_suffix('.encoder-reuse-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
