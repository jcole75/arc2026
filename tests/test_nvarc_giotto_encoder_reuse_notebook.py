import json
import runpy
import sys
import types

import pytest

from scripts.create_nvarc_giotto_encoder_reuse_notebook import (
    BOOTSTRAP, EXPECTED, OUTPUT, SMOKE_IDS, build_notebook, frozen_overlay,
)


def settings_scope(notebook):
    source = ''.join(notebook['cells'][2]['source']).split('\n', 1)[1]
    scope = {}
    exec(source, scope)
    return scope


@pytest.mark.parametrize('rerun', ['true', 'false', ''])
def test_visible_panel_and_hidden_budget(monkeypatch, rerun):
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', rerun)
    nb = build_notebook()
    cfg = settings_scope(nb)
    assert len(cfg['EVAL_ONLY_KEYS']) == 8
    assert cfg['EVAL_ONLY_KEYS'] == SMOKE_IDS
    assert [cfg[k]() for k in ('train_aug_count', 'inference_aug_count', 'rescore_aug_count')] == [32, 16, 8]
    assert cfg['KGMON_RESCORING_MODE'] == 'both'
    assert cfg['TOTAL_RUN_SECONDS'] == (30600 if rerun == 'true' else 3600)
    assert cfg['ENSEMBLE_TOTAL_SECONDS'] == (43200 if rerun == 'true' else 7200)
    handoff = next(''.join(c['source']) for c in nb['cells'] if 'stage_hard_stop = hard_stop - drm_reserve' in ''.join(c['source']))
    assert 'allowed = None if CFG.is_rerun()' in handoff
    assert '- CFG.ENSEMBLE_FINAL_BUFFER_SECONDS' in handoff


def test_bootstrap_revalidates_isolated_runtime_and_suppresses_second_copy(tmp_path, monkeypatch):
    path = tmp_path / 'run_verified_giotto.py'
    path.write_text(BOOTSTRAP)
    calls = []
    overlay = types.ModuleType('giotto_verified_overlay')
    overlay.install_ensemble_giotto_storage = lambda root: calls.append(('verify', root))
    src = types.ModuleType('src')
    modules = types.ModuleType('src.modules')
    utils = types.ModuleType('src.modules.utils')
    def original_copy():
        raise AssertionError('Must not recopy unpatched dataset over runtime')
    utils.copy_code_from_dataset = original_copy
    modules.utils = utils
    main = types.ModuleType('src.main')
    main.__file__ = str(tmp_path / 'src/main.py')
    def run():
        assert utils.copy_code_from_dataset() is True
        calls.append(('main', tmp_path))
    main.main = run
    src.main = main
    src.modules = modules
    for name, module in [('giotto_verified_overlay', overlay), ('src', src),
                         ('src.modules', modules), ('src.modules.utils', utils), ('src.main', main)]:
        monkeypatch.setitem(sys.modules, name, module)
    for name in ['src.modules.pipeline_orchestrator', 'src.modules.distributed_executor']:
        monkeypatch.delitem(sys.modules, name, raising=False)
    runpy.run_path(str(path), run_name='__main__')
    assert calls == [('verify', tmp_path), ('verify', tmp_path), ('main', tmp_path)]
    assert utils.copy_code_from_dataset is original_copy


def test_frozen_payload_and_reproducible_notebook():
    scope = {}
    exec(frozen_overlay(), scope)
    assert {i['filename']: i['patched_sha256'] for i in scope['_GIOTTO_STORAGE_FILES']} == EXPECTED
    nb = build_notebook()
    assert json.loads(OUTPUT.read_text()) == nb
    supervisor = next(''.join(c['source']) for c in nb['cells'] if 'Starting giotto phase:' in ''.join(c['source']))
    assert '"GIOTTO_SCORING_ENCODER_REUSE": "true"' in supervisor
    assert '"GIOTTO_MAX_TRAIN_BATCH_SIZE": "2"' in supervisor
    assert '"GIOTTO_RERANK_POLICY": "score_first"' in supervisor
    assert 'str(runtime_root / "run_verified_giotto.py")' in supervisor


@pytest.mark.parametrize('rerun, total', [('false', 7200), ('true', 43200)])
def test_launch_persists_effective_clock_before_primary(tmp_path, monkeypatch, rerun, total):
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', rerun)
    monkeypatch.setenv('ARC_ENSEMBLE_START_UNIX', '1000')
    monkeypatch.chdir(tmp_path)
    nb = build_notebook()
    settings = types.ModuleType('settings')
    source = ''.join(nb['cells'][2]['source']).split('\n', 1)[1]
    exec(source, settings.__dict__)
    clock_path = tmp_path / 'ensemble_clock.json'
    settings.ENSEMBLE_CLOCK_PATH = str(clock_path)
    monkeypatch.setitem(sys.modules, 'settings', settings)
    def primary(*args, **kwargs):
        clock = json.loads(clock_path.read_text())
        assert clock['total_seconds'] == total
        assert clock['hard_stop'] - clock['start'] == pytest.approx(total, abs=0.01)
        assert clock['drm_reserve_seconds'] == (3600 if rerun == 'false' else 12600)
        assert clock['start'] == 1000
        assert kwargs['deadline'] == 1000 + settings.TOTAL_RUN_SECONDS
        # Subsequent primary imports must keep the same persisted clock.
        assert settings.persist_ensemble_clock() == clock
        return {'returncode': 0}
    deadline_module = types.ModuleType('ensemble_deadline')
    deadline_module.run_bounded_stage = primary
    monkeypatch.setitem(sys.modules, 'ensemble_deadline', deadline_module)
    launch = next(''.join(c['source']) for c in nb['cells']
                  if 'Starting Qwen 93k primary solver...' in ''.join(c['source']))
    exec(launch, {})


def test_giotto_deadline_still_publishes_committed_predictions(tmp_path, monkeypatch):
    import time
    from src.modules import qwen_drm_ensemble as merge
    from scripts import kaggle_ensemble_deadline as deadline
    challenges = {'task': {'train': [{'input': [[1]], 'output': [[2]]}],
                           'test': [{'input': [[3]]}]}}
    primary = {'task': [{'attempt_1': [[4]], 'attempt_2': [[0]]}]}
    slots = merge.classify_qwen_slots(primary, challenges)
    targets = merge.prioritize_fallback_items(slots)['core']
    manifest = merge.write_itemized_fallback_challenges(
        challenges, targets, tmp_path/'remaining/challenges.json',
        manifest_destination=tmp_path/'remaining/manifest.json', synthetic_prefix='giotto')
    runtime = tmp_path/'runtime'
    (runtime/'src').mkdir(parents=True)
    (runtime/'src/main.py').write_text('# runtime existence probe\n')
    # This simulates a solver which commits once and then hangs indefinitely.
    candidate = {manifest['order'][0]: [{'attempt_1': [[5]], 'attempt_2': [[6]]}]}
    (runtime/'run_verified_giotto.py').write_text(
        'from pathlib import Path\nimport time\n'
        f'Path("submission.json").write_text({json.dumps(candidate)!r})\n'
        'while True: time.sleep(.1)\n')
    phase = {'name':'core', 'output_dir':str(tmp_path/'phase'),
             'manifest_path':str(tmp_path/'remaining/manifest.json'),
             'challenge_path':str(tmp_path/'remaining/challenges.json'),
             'task_count':1,'target_count':1}
    plan = {'phases':[phase], 'stage_hard_stop':time.time()+2,
            'min_start_seconds':0,'invalid_min_seconds':0,'code_runtime_root':str(runtime)}
    for name,value in [('secondary_fallback_plan.json',plan),('qwen_submission.json',primary),
                       ('qwen_slot_report.json',{'slots':slots}),('challenges.json',challenges)]:
        (tmp_path/name).write_text(json.dumps(value))
    settings = types.ModuleType('settings')
    settings.challenges_path = lambda: str(tmp_path/'challenges.json')
    settings.ENSEMBLE_SECONDARY_PROGRESS_POLL_SECONDS = .05
    monkeypatch.setitem(sys.modules,'settings',settings)
    monkeypatch.setitem(sys.modules,'qwen_drm_ensemble',merge)
    monkeypatch.setitem(sys.modules,'ensemble_deadline',deadline)
    nb=build_notebook()
    supervisor=next(''.join(c['source']) for c in nb['cells'] if 'Starting giotto phase:' in ''.join(c['source']))
    supervisor=supervisor.replace('WORKING = Path("/kaggle/working")',f'WORKING = Path({str(tmp_path)!r})')
    exec(supervisor,{})
    output=json.loads((tmp_path/'submission.json').read_text())
    assert output == {'task':[{'attempt_1':[[4]],'attempt_2':[[5]]}]}
    receipt=json.loads((tmp_path/'phase/deadline_receipt.json').read_text())
    assert receipt['timed_out'] is True
    assert receipt['survivors'] == []
    assert json.loads((tmp_path/'secondary_merge_stats.json').read_text())['trigger']=='secondary_finished'
