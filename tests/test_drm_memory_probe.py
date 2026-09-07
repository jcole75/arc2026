import importlib.util
from pathlib import Path


def test_rank_control_and_recovery():
    path = Path(__file__).resolve().parents[1]/'scripts/drm_renoise_stability_probe.py'
    spec = importlib.util.spec_from_file_location('probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    a = dict(grid=[[1]], repair=[[3]], quality=.8, ce60=2)
    b = dict(grid=[[2]], repair=[[2]], quality=.7, ce60=.1)
    assert module.rank([a,a,b], 'votes')['attempt_1'] == [[1]]
    assert module.rank([a,a,b], 'ce60')['attempt_1'] == [[2]]
    assert module.rank([a,a,b], 'repair_votes')['attempt_1'] == [[3]]


def test_score_requires_generation_freeze(tmp_path):
    import pytest
    path = Path(__file__).resolve().parents[1]/'scripts/drm_renoise_stability_probe.py'
    spec = importlib.util.spec_from_file_location('probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(AssertionError):
        module.score(tmp_path, tmp_path/'absent_labels.json')


def test_tbptt_patch_preserves_gradient_path():
    root=Path('/media/jcole75/8T/arc2026-runs/drm_persistent_memory_curriculum_dev6_20260905/runtime')
    source=(root/'models/recursive_reasoning/rm.py').read_text()
    assert 'torch.is_grad_enabled() and getattr(self, "curriculum_bptt", False)' in source
    assert 'scratchpad_latent if getattr(self, "curriculum_bptt", False)' in source


def test_memory_gradient_reaches_previous_step():
    import subprocess
    import sys
    # Isolate imports from the user's concurrently edited production runtime.
    program = '''
import sys, torch
sys.path.insert(0, "/media/jcole75/8T/arc2026-runs/drm_persistent_memory_curriculum_dev6_retry1_20260905/runtime")
from models.recursive_reasoning.rm import RecursiveReasoningModel, RecurrentState
m=RecursiveReasoningModel(dict(batch_size=1,seq_len=9,num_puzzle_identifiers=1,
 vocab_size=13,mask_token_id=12,H_cycles=2,L_cycles=1,H_layers=0,L_layers=1,
 hidden_size=32,expansion=2,num_heads=2,pos_encodings="rope",halt_max_steps=4,
 halt_exploration_prob=0.,forward_dtype="float32",discrete_diffusion_init=True,puzzle_emb_len=0))
m.train()
m.core.curriculum_bptt=True
b={"inputs":torch.full((1,9),2),"labels":torch.full((1,9),3),"puzzle_identifiers":torch.zeros(1,dtype=torch.long)}
s=m.core.inference_state(b,None)
s.scratchpad_latent.requires_grad_()
n,logits,_,_=m.core(s,b,None)
g=torch.autograd.grad(logits.square().sum(),s.scratchpad_latent)[0]
assert g.abs().sum()>0 and n.scratchpad_latent.requires_grad
assert torch.all(b["inputs"]==2)
'''
    subprocess.run([sys.executable, '-c', program], check=True)


def test_complete_support_context_excludes_target(tmp_path):
    import json
    import numpy as np
    path=Path(__file__).resolve().parents[1]/'scripts/drm_persistent_memory_curriculum_probe.py'
    spec=importlib.util.spec_from_file_location('memory_probe', path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'train').mkdir()
    (tmp_path/'identifiers.json').write_text(json.dumps(['blank','task']))
    for name, data in {'puzzle_identifiers':[1], 'puzzle_indices':[0,3],
                       'inputs':[[2,2],[3,3],[4,4]], 'labels':[[5,5],[6,6],[7,7]]}.items():
        np.save(tmp_path/f'train/all__{name}.npy',np.array(data,dtype=np.uint8))
    batch=module.support_batches(tmp_path,['task'],8)[0]
    assert batch['labels'].tolist()==[[5,5]]
    assert batch['support_labels'][0,:2].tolist()==[[6,6],[7,7]]
    assert int(batch['support_mask'].sum())==2
    import torch
    assert batch['inputs'].dtype==torch.int64
    assert batch['support_inputs'].dtype==torch.int64


def test_stablemax_curriculum_uses_every_demo_without_self_context(tmp_path):
    import json
    import numpy as np
    path=Path(__file__).resolve().parents[1]/'scripts/drm_memory_stablemax_comparison.py'
    spec=importlib.util.spec_from_file_location('stablemax_comparison',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'train').mkdir()
    (tmp_path/'identifiers.json').write_text(json.dumps(['blank','task']))
    for name, data in {'puzzle_identifiers':[1], 'puzzle_indices':[0,3],
                       'inputs':[[2,2],[3,3],[4,4]], 'labels':[[5,5],[6,6],[7,7]]}.items():
        np.save(tmp_path/f'train/all__{name}.npy',np.array(data,dtype=np.uint8))
    batches=module.support_batches(tmp_path,['task'],8)
    assert len(batches)==3
    assert [b['labels'][0,0].item() for b in batches]==[5,6,7]
    for batch in batches:
        peers=batch['support_labels'][0,batch['support_mask'][0]]
        assert len(peers)==2
        assert not any((p==batch['labels'][0]).all() for p in peers)


def test_confirmation_keeps_training_recipe_frozen():
    import ast
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    trees=[ast.parse((scripts/name).read_text()) for name in
           ('drm_memory_stablemax_comparison.py','drm_memory_stablemax_confirmation.py')]
    def training(tree):
        return next(n for n in ast.walk(tree) if isinstance(n,ast.If)
                    and ast.unparse(n.test)=="arm != 'frozen'")
    assert ast.dump(training(trees[0]))==ast.dump(training(trees[1]))
    for name in ('support_batches','_support_batch','check_gpu'):
        nodes=[next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name) for t in trees]
        assert ast.dump(nodes[0])==ast.dump(nodes[1])
