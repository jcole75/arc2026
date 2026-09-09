import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_arc_training_feedback_correction import correction_prompt, merge_correction


def test_prompt_uses_only_training_feedback():
    task = {'train': [{'input': [[1]], 'output': [[2]]}],
            'test': [{'input': [[8]], 'output': [[9]]}]}
    record = {'source': 'def transform(grid): return grid', 'error': 'training mismatch',
              'candidates': [[[7]]], 'top2': 1, 'reasoning': 'SECRET_QUERY_TRACE'}
    prompt = correction_prompt(task, record)
    assert '[[2]]' in prompt and 'training mismatch' in prompt
    assert all(text not in prompt for text in ('[[8]]', '[[9]]', '[[7]]', 'SECRET_QUERY_TRACE', 'top2'))


def test_failed_or_late_correction_retains_candidate_and_accounts_cost():
    original = {'candidates': [[[1]]], 'seconds': 10, 'stages': ['original']}
    for passed, on_time in [(False, True), (True, False), (True, True)]:
        repair = {'candidates': [[[2]]], 'seconds': 3, 'stages': ['repair'],
                  'training_ok': passed, 'finished_within_budget': on_time}
        result = merge_correction(original, repair)
        assert result['candidates'] == ([[[2]]] if passed and on_time else [[[1]]])
        assert result['seconds'] == 13 and result['stages'] == ['original', 'repair']
