import copy
import json
import pytest

from standalone.qwen27_compact_ttt.extended_protocol import (
    GEOMETRIES, build_extended_rows, canonical_prediction, color_map, row_key, transform,
)


class TinyTokenizer:
    eos_token_id = 999

    def apply_chat_template(self, messages, **kwargs):
        # Compact test tokenizer preserves grid/prompt differences in IDs.
        return messages[-1]['content']

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


def fixture_challenges():
    pairs = [{'input': [[1, 2], [3, 0]], 'output': [[2, 1], [0, 3]]},
             {'input': [[4, 0], [2, 1]], 'output': [[0, 4], [1, 2]]},
             {'input': [[5, 6], [1, 0]], 'output': [[6, 5], [0, 1]]}]
    return {f'{i:08x}': {'train': copy.deepcopy(pairs), 'test': [{'input': [[2, 0], [1, 3]]}]}
            for i in range(16)}


def test_all_view_inverses_on_rectangular_grid():
    grid = [[0, 1, 2], [3, 4, 9]]
    for geometry in GEOMETRIES:
        for seed in (None, 42, 77):
            colors = color_map(seed)
            assert canonical_prediction(transform(grid, geometry, colors), geometry, colors) == grid


def test_fixed_budgets_disjoint_unique_and_label_free():
    challenges = fixture_challenges()
    original = json.dumps(challenges, sort_keys=True)
    rows, inference = build_extended_rows(TinyTokenizer(), challenges, '00000000',
        4096, 128, 42, pretrain_max_length=4096)
    assert len(rows) == 628 and len(inference) == 32
    assert all(r['task_id'] != '00000000' for r in rows[:500])
    assert all(r['task_id'] == '00000000' for r in rows[500:])
    assert len({row_key(r) for r in rows[:500]}) == 500
    assert len({row_key(r) for r in rows[500:]}) == 128
    assert len({r['view'] for r in inference}) == 32
    assert all('labels' not in r and 'target' not in r for r in inference)
    assert json.dumps(challenges, sort_keys=True) == original
    assert (rows, inference) == build_extended_rows(TinyTokenizer(), challenges, '00000000',
        4096, 128, 42, pretrain_max_length=4096)


def test_refuse_test_output_in_any_pretraining_task():
    challenges = fixture_challenges()
    challenges['00000001']['test'][0]['output'] = [[1]]
    with pytest.raises(ValueError, match='input only'):
        build_extended_rows(TinyTokenizer(), challenges, '00000000', 4096, 128, 42)


def test_score_votes_after_both_inverse_transforms():
    from standalone.qwen27_compact_ttt.score_extended import score_arm
    target = [[0, 1, 2], [3, 4, 9]]
    rows = []
    for geometry in GEOMETRIES:
        colors = color_map(42)
        rows.append({'prediction': transform(target, geometry, colors),
                     'geometry': geometry, 'color_map': colors, 'test_index': 0,
                     'completion_tokens': 15})
    score = score_arm({'records': rows, 'seconds': 1}, [target])
    assert score['top1_query_hits'] == 1 and score['pixel_accuracy'] == 1
    assert score['queries'][0]['top1_votes'] == 8
