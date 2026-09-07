"""Static gates supplement actual GPU learning and terminal artifact audits."""
import ast
from pathlib import Path


def test_six_arms_and_paired_seed_contract():
    text=(Path(__file__).resolve().parents[1]/'scripts/drm_memory_definitive_group.py').read_text()
    tree=ast.parse(text)
    arms=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='arms' for t in n.targets)
              and isinstance(n.value,ast.List))
    assert ast.literal_eval(arms)==['base_frozen','base_reset','base_memory',
                                    'ttt_frozen','ttt_reset','ttt_memory']
    assert 'torch.manual_seed(seed+update*4+inner)' in text
    assert "cfg.load_checkpoint=job['starting_points'][start_name]['checkpoint']" in text
    assert "data_manifest['num_aug']==128" in text
    assert 'global_batch_size=32' in text
    assert "'solutions.json'" not in text
    assert "assert any(v > 0 for v in changes.values())" in text


def test_all_demonstration_support_builder_unchanged():
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    trees=[ast.parse((scripts/name).read_text()) for name in
           ('drm_memory_stablemax_confirmation.py','drm_memory_definitive_group.py')]
    for name in ('support_batches','_support_batch'):
        nodes=[next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name) for t in trees]
        assert ast.dump(nodes[0])==ast.dump(nodes[1])
