import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('encoding_assessment', Path(__file__).parents[1] / 'scripts/assess_opencode_board_encodings.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def rows(scores, seconds=100, clean=True):
    return [{'score': value, 'seconds': seconds, 'clean': clean} for value in scores]


def test_pooled_gain_cannot_hide_replicate_regression():
    assert not module.assess(rows([1, .7]), rows([.8, .8]))['eligible']


def test_tied_accuracy_requires_fifteen_percent_time_gain_and_clean_protocol():
    base = rows([.8, .8])
    assert module.assess(rows([.8, .8], 85), base)['eligible']
    assert not module.assess(rows([.8, .8], 86), base)['eligible']
    assert not module.assess(rows([.9, .9], 80, False), base)['eligible']


def test_both_string_and_structured_message_text_is_audited():
    assert module.text_content([{'content': 'one'}, {'content': [{'type': 'text', 'text': 'two'}]}]) == 'one\ntwo'


def test_opencode_and_existing_host_seed_scopes_are_checked_separately():
    assert module.request_seed_clean({'stream': True, 'seed': 20260906}, 1, set())
    assert not module.request_seed_clean({'stream': True, 'seed': 1}, 1, {'task'})
    body = {'stream': False, 'seed': 1, 'temperature': 1.0, 'top_p': .95,
            'top_k': 20, 'max_tokens': 12288, 'messages': [{'role': 'user',
            'content': 'Produce a coherent second-best ARC answer for this task.'}]}
    assert module.request_seed_clean(body, 0, {'task'})
    assert module.request_seed_clean(body, 1, {'task'})
    assert not module.request_seed_clean(body, 0, set())
    body['seed'] = 2
    assert not module.request_seed_clean(body, 0, {'task'})
    body['messages'][0]['content'] = 'Unknown direct request'
    assert not module.request_seed_clean(body, 0, {'task'})
