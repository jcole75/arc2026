import numpy as np
import pytest

from scripts.budget_policy.data import Response, features, fold_tasks, frozen_grid, predict
from scripts.budget_policy.sim import CAPS, Policy, score, simulate


def fixture():
    ch = {'a': {'train': [], 'test': [{'input': [[1]]}, {'input': [[2]]}]},
          'b': {'train': [], 'test': [{'input': [[3]]}]}}
    raw = {(t, j): {'prompt_tokens': 100} for t in ch for j in range(len(ch[t]['test']))}
    pred = {key: {'cost': 100., 'p': {cap: .5 for cap in CAPS}, 'c': {cap: 100. for cap in CAPS}}
            for key in raw}
    arm = {key: Response(100, frozen_grid([[1]]), 'stop', key[1]) for key in raw}
    return ch, raw, pred, arm


def replay(ch, raw, pred, arm, policy=Policy(retry='none'), budget=10000, **kwargs):
    return simulate(list(ch), ch, arm, pred, raw, policy, budget, streams=1,
                    seconds=1000000, launch_reserve=0, min_useful_tokens=1, **kwargs)


def test_budget_spends_unfinished_tokens_and_banks_only_returned_answers():
    ch, raw, pred, arm = fixture()
    arm = {key: Response(6000, value.grid, 'stop', key[1]) for key, value in arm.items()}
    result = replay(ch, raw, pred, arm)
    assert result['outputs_started'] == 2
    assert result['outputs_reached'] == 1
    assert result['tokens'] == pytest.approx(9999.4)
    assert len(result['bank']) == 1


def test_caps_do_not_credit_a_long_response_and_chain_drop_is_separate():
    ch, raw, pred, arm = fixture()
    arm['a', 0] = Response(120000, frozen_grid([[1]]), 'stop')
    frozen = replay(ch, raw, pred, arm, Policy(cap=49152, retry='none'), budget=200000)
    dropped = replay(ch, raw, pred, arm, Policy(cap=49152, retry='none'), budget=200000, chain_mode='drop')
    assert frozen['tokens'] == dropped['tokens'] == 49352
    assert (0, 0) not in frozen['bank']
    assert len(frozen['bank']) == 2 and len(dropped['bank']) == 1


def test_scheduling_and_observable_retry_eligibility_ignore_gold_labels():
    ch, raw, pred, arm = fixture()
    result = replay(ch, raw, pred, arm, Policy(retry='full_all'),
                    second={key: Response(100, frozen_grid([[2]]), 'stop') for key in arm})
    assert result['retries'] == 3
    assert all(len(grids) == 2 for grids in result['bank'].values())
    one = score(list(ch), ch, {'a': [[[1]], [[1]]], 'b': [[[1]]]}, result)
    two = score(list(ch), ch, {'a': [[[9]], [[9]]], 'b': [[[9]]]}, result)
    assert one['task_equivalent_solves'] == 2 and two['task_equivalent_solves'] == 0
    assert one['tokens'] == two['tokens']


def test_missing_retry_does_not_become_a_free_success():
    ch, raw, pred, arm = fixture()
    result = replay(ch, raw, pred, arm, Policy(retry='full_all'), second={})
    assert result['retries'] == 0
    assert result['tokens'] == 300


def test_full_retry_uses_100k_even_after_49k_first_pass():
    ch, raw, pred, arm = fixture()
    arm = {key: Response(60000, response.grid, 'stop', key[1]) for key, response in arm.items()}
    result = replay(ch, raw, pred, arm, Policy(cap=49152, retry='full_unparsed'), budget=500000,
                    second={key: Response(80000, frozen_grid([[2]]), 'stop') for key in arm})
    assert result['retries'] == 3
    assert result['outputs_answered'] == 3  # full restart can finish beyond the first-turn cap
    assert result['tokens'] == 3 * (49152 + 80000)


def test_predictions_exclude_every_output_of_heldout_task():
    ch, raw, _, arm = fixture()
    keys = list(raw)
    x = np.array([[1, 1], [1, 2], [2, 1]], dtype=float)
    solutions = {'a': [[[1]], [[1]]], 'b': [[[1]]]}
    first = predict(keys, x, arm, solutions, ['a'], ['b'], CAPS)
    solutions['b'] = [[[9]]]
    arm['b', 0] = Response(999999, frozen_grid([[9]]), 'stop')
    second = predict(keys, x, arm, solutions, ['a'], ['b'], CAPS)
    assert first == second
    with pytest.raises(ValueError, match='leakage'):
        predict(keys, x, arm, solutions, ['a'], ['a'], CAPS)


def test_features_never_read_test_output():
    ch, _, _, _ = fixture()
    class Tokenizer:
        def encode(self, text):
            return type('Encoding', (), {'ids': list(range(len(text)))})()
    first = features(ch, '{training_examples}{test_input}', Tokenizer())
    ch['a']['test'][0]['output'] = [[9] * 30] * 30
    second = features(ch, '{training_examples}{test_input}', Tokenizer())
    assert first[0] == second[0] and first[2] == second[2]
    np.testing.assert_array_equal(first[1], second[1])


def test_fold_assignment_is_task_level_complete_reproducible():
    tasks = [f't{i}' for i in range(120)]
    folds = fold_tasks(tasks)
    assert sorted(sum(folds, [])) == sorted(tasks)
    assert len(set(sum(folds, []))) == 120
    assert folds == fold_tasks(tasks)


def test_bootstrap_clusters_both_virtual_copies_of_each_source_task():
    from collections import Counter
    from scripts.budget_policy.run import draw_tasks
    draws = draw_tasks(['a', 'b', 'c'], 5, count=40)
    assert all(len(draw) == 40 for draw in draws)
    assert all(count % 2 == 0 for draw in draws for count in Counter(draw).values())
    assert draws == draw_tasks(['a', 'b', 'c'], 5, count=40)
