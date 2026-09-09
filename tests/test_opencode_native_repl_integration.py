"""The native REPL opt-in must preserve host verification and resume identity."""
from types import SimpleNamespace

import pytest

from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator


def test_disabled_identity_needs_no_tool_runtime():
    assert evaluator.native_repl_tool_identity(SimpleNamespace()) == {}


def test_nested_protected_tool_is_restored_and_mutation_recorded(tmp_path):
    workspace = tmp_path / 'task'
    workspace.mkdir()
    name = '.opencode/tools/training_repl.ts'
    source = evaluator._protected_path(workspace, name, create_parents=True)
    source.write_text('original tool')
    fixture = tmp_path / 'fixture'
    fixture.mkdir()
    saved = evaluator._protected_path(fixture, name, create_parents=True)
    saved.write_bytes(source.read_bytes())
    receipt = {'host_fixture_dir': str(fixture), 'protected_files': [name],
               'sha256': {name: evaluator._sha256_file(saved)}}
    source.write_text('changed tool')
    result = evaluator.restore_host_fixture(workspace, receipt)
    assert result['mutations_detected'][0]['file'] == name
    assert source.read_text() == 'original tool'
    assert evaluator.protected_fixture_mutations(workspace, receipt) == []


def test_nested_restore_refuses_agent_parent_symlink(tmp_path):
    workspace = tmp_path / 'task'
    workspace.mkdir()
    external = tmp_path / 'outside'
    external.mkdir()
    (workspace / '.opencode').symlink_to(external, target_is_directory=True)
    receipt = {'protected_files': ['.opencode/tools/training_repl.ts'], 'sha256': {}}
    assert evaluator.protected_fixture_mutations(workspace, receipt)[0]['reason'] == 'unsafe_parent'
    with pytest.raises(RuntimeError, match='unsafe protected fixture parent'):
        evaluator._protected_path(workspace, '.opencode/tools/training_repl.ts', create_parents=True)
    assert list(external.iterdir()) == []


@pytest.mark.parametrize('name', ['../outside', '/tmp/outside'])
def test_fixture_paths_cannot_escape_root(tmp_path, name):
    with pytest.raises(RuntimeError, match='unsafe protected fixture member'):
        evaluator._protected_path(tmp_path, name, create_parents=True)


def test_native_repl_source_and_instruction_are_part_of_identity():
    enabled = evaluator.native_repl_tool_identity(SimpleNamespace(rlm_native_repl_tool=True))
    assert enabled['rlm_native_repl_tool'] is True
    assert len(enabled['rlm_native_repl_tool_sha256']) == 64
    assert len(enabled['rlm_native_repl_instruction_sha256']) == 64


def test_native_python_network_actions_are_audited_without_shell_false_positive():
    assert evaluator.tool_call_has_network_access('arc_training_repl', {
        'code': "import urllib.request\nurllib.request.urlopen('https://example.com')"})
    assert not evaluator.tool_call_has_network_access('arc_training_repl', {
        'code': 'nc = len(train[0]["input"][0])\nprint(nc)'})


def test_native_query_execution_is_reported_in_protocol_audit(tmp_path):
    result = evaluator.audit_precommit_protocol([{'name': 'solver', 'tool_trace': [{
        'name': 'arc_training_repl', 'status': 'completed',
        'arguments': {'code': 'from solver import transform\ntransform(test_input)'},
    }]}], allowed_workspace=tmp_path, filesystem_sandboxed=True, network_isolated=True)
    assert result['solver_output_inspection_attempts']


def test_direct_cell_example_preserves_helper_and_verification_contract():
    from scripts.arc_rlm_support import RLM_PROMPT, RLM_STATE_PROMPT
    from scripts.arc_opencode_repl_tool import direct_native_repl_prompt
    prompt = direct_native_repl_prompt(RLM_PROMPT + '\n\n' + RLM_STATE_PROMPT)
    assert 'python3 arc_training_repl.py' not in prompt
    assert 'operation="cell"' in prompt
    assert 'operation="state"' in prompt
    # All helper limits and the host-only query execution boundary stay verbatim.
    contract = RLM_PROMPT.split('You can call `llm_query', 1)[1]
    assert 'You can call `llm_query' + contract in prompt
    assert 'training-data schema, solver.py hash, and last cell status' in prompt


def test_direct_prompt_rejects_missing_or_ambiguous_interface_example():
    from scripts.arc_rlm_support import RLM_PROMPT
    from scripts.arc_opencode_repl_tool import direct_native_repl_prompt
    for prompt in ('Unrelated instructions', RLM_PROMPT + RLM_PROMPT):
        with pytest.raises(ValueError, match='exactly one'):
            direct_native_repl_prompt(prompt)


def test_direct_prompt_is_a_distinct_resume_identity_without_changing_defaults():
    base = dict(rlm_native_repl_tool=True, _native_repl_runtime_sha256='frozen-runtime')
    legacy = evaluator.native_repl_tool_identity(SimpleNamespace(**base))
    explicit_legacy = evaluator.native_repl_tool_identity(SimpleNamespace(**base, rlm_native_repl_prompt='append'))
    direct = evaluator.native_repl_tool_identity(SimpleNamespace(**base, rlm_native_repl_prompt='direct'))
    assert legacy == explicit_legacy
    assert all(direct[k] == v for k, v in legacy.items())
    assert direct['rlm_native_repl_prompt'] == 'direct'
    assert len(direct['rlm_native_repl_cell_prompt_sha256']) == 64
