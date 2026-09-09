from pathlib import Path

from scripts.validate_rlm_bundle_imports import validate_bundle


def _bundle(tmp_path: Path, *, state_prompt: bool, deferred: bool = False,
            ledger: bool = False) -> Path:
    root = tmp_path / 'bundle'
    scripts = root / 'scripts'
    scripts.mkdir(parents=True)
    support = "CONFIG_NAME = 'rlm_config.json'\nRLM_PROMPT = 'prompt'\n"
    if state_prompt:
        support += "RLM_STATE_PROMPT = 'state'\n"
    support += "def external_context_readme(): return RLM_PROMPT\n"
    (scripts / 'arc_rlm_support.py').write_text(support)
    (scripts / 'arc_training_repl.py').write_text(
        'from arc_rlm_support import CONFIG_NAME, external_context_readme\n'
    )
    import_line = 'from arc_rlm_support import CONFIG_NAME, RLM_PROMPT, RLM_STATE_PROMPT\n'
    if deferred:
        import_line = 'if rlm_state_ledger:\n    ' + import_line
    (scripts / 'eval.py').write_text(
        ('rlm_state_ledger = ' + repr(ledger) + '\n' if deferred else '') + import_line
    )
    (root / 'PLAN.json').write_text('{"rlm_state_ledger": ' + ('true' if ledger else 'false') + '}\n')
    return root


def test_reports_missing_support_export_without_executing_bundle(tmp_path):
    result = validate_bundle(_bundle(tmp_path, state_prompt=False))

    assert result['valid'] is False
    assert result['state_prompt_dependency']['missing'] is True
    assert result['state_prompt_dependency']['plan_ledger_enabled'] is False
    assert result['missing_support_exports'][0]['name'] == 'RLM_STATE_PROMPT'


def test_matching_support_export_passes_static_import_smoke(tmp_path):
    result = validate_bundle(_bundle(tmp_path, state_prompt=True))

    assert result['valid'] is True
    assert result['missing_support_exports'] == []
    assert result['state_prompt_dependency']['missing'] is False


def test_deferred_missing_state_prompt_is_allowed_when_plan_disables_ledger(tmp_path):
    result = validate_bundle(_bundle(tmp_path, state_prompt=False, deferred=True, ledger=False))

    assert result['valid'] is True
    assert result['missing_support_exports'] == []
    item = result['arc_rlm_support_imports'][-1]
    assert item['guarded_by_state_ledger'] is True
    assert item['suppressed_by_ledger_off_plan'] is True


def test_deferred_missing_state_prompt_fails_when_plan_enables_ledger(tmp_path):
    result = validate_bundle(_bundle(tmp_path, state_prompt=False, deferred=True, ledger=True))

    assert result['valid'] is False
    assert result['state_prompt_dependency']['plan_ledger_enabled'] is True
    assert result['missing_support_exports'][0]['name'] == 'RLM_STATE_PROMPT'
