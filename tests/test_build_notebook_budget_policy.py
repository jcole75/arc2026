import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_notebook as builder


@pytest.fixture(scope='module')
def notebook():
    return builder.build_notebook(builder.Options(no_nvarc=True, streams=24, tier=32,
                                                  fp8_kv=True, task_order='prompt_tokens'))[0]


def test_order_option_preserves_serving_caps_fallback_and_hash_guards(notebook):
    original, _ = builder.build_notebook(builder.Options(no_nvarc=True, streams=24, tier=32, fp8_kv=True))
    report = builder.check_notebook(notebook, original)
    assert set(report['settings_diff']) == {'run_id', 'direct_task_order'}
    before, after = builder.literal(original, 'SETTINGS'), builder.literal(notebook, 'SETTINGS')
    assert after['direct_max_tokens'] == before['direct_max_tokens'] == 102400
    assert after['direct_min_useful_tokens'] == before['direct_min_useful_tokens'] == 49152
    assert after['direct_second_guess'] is True and after['direct_chain_tests'] is True
    assert after['direct_attempts'] == 1
    assert builder.source(notebook['cells'][1]) == builder.source(original['cells'][1])
    assert builder.literal(notebook, 'expected_direct_settings')['direct_task_order'] == 'prompt_tokens'
    runtime, inline = builder.inline_files(notebook)
    assert runtime == {} and set(inline) == {'scripts/direct_arm.py', 'scripts/arcprize_system_prompt.txt'}
    assert 'STATE["model"]["root"]' in builder.source(notebook['cells'][35])


def test_exact_dispatch_matches_simulator_features_and_ignores_test_labels(notebook):
    _, inline = builder.inline_files(notebook)
    tree = ast.parse(inline['scripts/direct_arm.py'].decode())
    names = {'fmt', '_build_prompt', 'build_prompt', 'task_prompt_tokens'}
    functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                                and node.name in names], type_ignores=[])
    scope = {'json': json, 'GRID_FORMAT': 'json', 'EXTRA_INSTRUCTION': ''}
    exec(compile(functions, 'embedded-cost-helper', 'exec'), scope)
    from scripts.budget_policy.data import features
    class Tokenizer:
        def encode(self, text):
            return type('Encoding', (), {'ids': list(range(len(text)))})()
    tokenizer = Tokenizer()
    ch = {'multi': {'train': [{'input': [[1]], 'output': [[2]]}],
                    'test': [{'input': [[3]]}, {'input': [[4]]}]},
          'single': {'train': [{'input': [[1] * 20], 'output': [[2] * 20]}],
                     'test': [{'input': [[3]]}]}}
    template = inline['scripts/arcprize_system_prompt.txt'].decode()
    _, _, raw = features(ch, template, tokenizer)
    helper = scope['task_prompt_tokens']
    for task in ch:
        assert helper(template, ch[task], tokenizer) == sum(raw[task, j]['prompt_tokens'] for j in range(len(ch[task]['test'])))
    before = helper(template, ch['multi'], tokenizer)
    ch['multi']['test'][0]['output'] = [[9] * 30] * 30
    assert helper(template, ch['multi'], tokenizer) == before
    assert len(json.dumps(ch['multi'])) > len(json.dumps(ch['single']))  # label cannot influence helper


def test_cap_option_changes_hidden_cap_only():
    notebook, _ = builder.build_notebook(builder.Options(no_nvarc=True, direct_max_tokens=81920))
    settings = builder.literal(notebook, 'SETTINGS')
    assert settings['direct_max_tokens'] == 81920 and settings['direct_visible_max_tokens'] == 24576
    assert settings['direct_min_useful_tokens'] == 49152 and settings['direct_attempts'] == 1
    assert settings['direct_second_guess'] is True
    assert builder.literal(notebook, 'expected_direct_settings')['direct_max_tokens'] == 81920


def test_embedded_client_dispatches_whole_task_chains_by_prompt_cost(notebook, tmp_path, monkeypatch):
    _, inline = builder.inline_files(notebook)
    scope = {'__name__': 'unit_embedded_client'}
    exec(compile(inline['scripts/direct_arm.py'], 'embedded-client', 'exec'), scope)
    class Tokenizer:
        @staticmethod
        def from_file(path):
            assert path == 'unit-tokenizer.json'
            return Tokenizer()
        def encode(self, text):
            return SimpleNamespace(ids=list(range(len(text))))
    monkeypatch.setitem(sys.modules, 'tokenizers', SimpleNamespace(Tokenizer=Tokenizer))
    ch = {'multi': {'train': [{'input': [[1]], 'output': [[2]]}],
                    'test': [{'input': [[3]]}, {'input': [[4]]}]},
          'single': {'train': [{'input': [[1] * 20], 'output': [[2] * 20]}],
                     'test': [{'input': [[7]]}]}}
    assert len(json.dumps(ch['multi'])) < len(json.dumps(ch['single']))
    challenge = tmp_path / 'challenges.json'
    challenge.write_text(json.dumps(ch))
    template = tmp_path / 'template.txt'
    template.write_bytes(inline['scripts/arcprize_system_prompt.txt'])
    requests = []
    class Reply:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            return json.dumps({'choices': [{'message': {'content': '[[9]]'}, 'finish_reason': 'stop'}],
                               'usage': {'prompt_tokens': 100, 'completion_tokens': 10}}).encode()
    def urlopen(request, **kwargs):
        requests.append(json.loads(request.data))
        return Reply()
    monkeypatch.setattr(scope['urllib'].request, 'urlopen', urlopen)
    monkeypatch.setattr(sys, 'argv', ['client', '--challenges', str(challenge), '--out', str(tmp_path / 'out'),
        '--model', 'unit', '--template', str(template), '--concurrency', '1', '--chain-tests',
        '--task-order', 'prompt_tokens', '--prompt-tokenizer', 'unit-tokenizer.json'])
    scope['main']()
    records = [json.loads(line) for line in (tmp_path / 'out/records.jsonl').read_text().splitlines()]
    assert [row['task'] for row in records] == ['single', 'multi', 'multi']
    assert len(requests[2]['messages']) == 3  # second input retains first input's complete turn
    assert all(row['attempt'] == 1 and row['format_version'] == 1 for row in records)


@pytest.mark.parametrize('options', [builder.Options(task_order='prompt_tokens'),
    builder.Options(no_nvarc=True, task_order='oracle'), builder.Options(direct_max_tokens=16000),
    builder.Options(direct_max_tokens=True), builder.Options(direct_max_tokens=300000)])
def test_invalid_policy_options_fail_closed(options):
    with pytest.raises(ValueError):
        options.validate()
