import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import time

import pytest

from run_rlm_vision_pair import wait_for_model


def test_passive_flags_use_controller_started_clock_and_match_prompt(tmp_path):
    from run_rlm_vision_pair import _append_passive_candidate_flags
    started = time.time()
    (tmp_path/'STARTED').write_text(str(started))
    common = {'public_eval_single_arm': True, 'remote_output': str(tmp_path),
              'external_budget_seconds': 3600, 'passive_candidate_prompt': True}
    control = _append_passive_candidate_flags(['python'], dict(common))
    assert control == ['python', '--passive-candidate-prompt']
    treatment = _append_passive_candidate_flags(['python'], {
        **common, 'passive_candidate_capture': {
            'workers': 2, 'max_events': 100,
            'verifier_timeout_seconds': 120, 'cleanup_reserve_seconds': 20,
        },
    })
    assert treatment[:2] == control
    flag = treatment.index('--passive-candidate-cutoff-unix')
    assert float(treatment[flag+1]) == started + 3580
    assert treatment[-2:] == ['--passive-candidate-verifier-timeout', '120']
    with pytest.raises(ValueError, match='cleanup reserve'):
        _append_passive_candidate_flags(['python'], {
            **common, 'passive_candidate_capture': {
                'workers': 2, 'max_events': 100,
                'verifier_timeout_seconds': 120, 'cleanup_reserve_seconds': 0,
            },
        })


def test_inline_training_feedback_is_one_opt_in_generation_change(tmp_path):
    from run_rlm_vision_pair import generation_command

    plan = _runnable_hypothesis_command_plan()
    arm = plan['arms'][0]
    baseline = generation_command(plan, arm, tmp_path / 'arm', tmp_path / 'bundle')
    treatment = dict(plan, inline_training_feedback=True, inline_training_feedback_timeout=30.0)
    actual = generation_command(treatment, arm, tmp_path / 'arm', tmp_path / 'bundle')
    assert actual == baseline + ['--inline-training-feedback', '--inline-training-feedback-timeout', '30.0']
    with pytest.raises(ValueError, match='timeout'):
        generation_command(dict(treatment, inline_training_feedback_timeout=0), arm,
                           tmp_path / 'arm', tmp_path / 'bundle')


def test_unused_tool_pruning_is_opt_in_and_preserves_other_policy(tmp_path):
    from run_rlm_vision_pair import _append_prompt_treatment_flags
    from src.modules.opencode_arc_efficiency import prune_observed_unused_tools

    argv = ['python3', '--detailed-training-feedback', '--concurrency', '15']
    assert _append_prompt_treatment_flags(argv.copy(), {}) == argv
    assert _append_prompt_treatment_flags(argv.copy(), {'prune_unused_opencode_tools': True}) == [
        'python3', '--prune-unused-opencode-tools', '--detailed-training-feedback', '--concurrency', '15'
    ]
    with pytest.raises(ValueError, match='prune_unused_opencode_tools'):
        _append_prompt_treatment_flags(argv.copy(), {'prune_unused_opencode_tools': 'true'})
    assert _append_prompt_treatment_flags(argv.copy(), {'rlm_inline_training_prompt': True}) == [
        'python3', '--rlm-inline-training-prompt', '--detailed-training-feedback', '--concurrency', '15'
    ]
    with pytest.raises(ValueError, match='rlm_inline_training_prompt'):
        _append_prompt_treatment_flags(argv.copy(), {'rlm_inline_training_prompt': 'true'})

    config = {'agent': {'build': {'prompt': 'fixed ARC system prompt'}},
              'permission': {'*': 'allow', 'webfetch': 'deny', 'task': 'allow', 'glob': 'allow'}}
    (tmp_path / 'opencode.json').write_text(json.dumps(config))
    receipt = prune_observed_unused_tools(tmp_path)
    changed = json.loads((tmp_path / 'opencode.json').read_text())
    assert changed['agent'] == config['agent']
    assert {name for name, value in changed['permission'].items() if value == 'deny'} == {
        'webfetch', 'skill', 'todowrite', 'todoread', 'grep'
    }
    assert changed['permission']['task'] == 'allow'
    assert changed['permission']['glob'] == 'allow'
    assert receipt['config_sha256'] == hashlib.sha256((tmp_path / 'opencode.json').read_bytes()).hexdigest()


@pytest.mark.parametrize('fault', ['ids', 'query_count', 'answer', 'query_label', 'plan_count', None])
def test_public_input_preflight_rejects_mismatched_or_nonempty_baseline(tmp_path, fault):
    from run_rlm_vision_pair import validate_public_inputs
    tasks = {'public_task': {'train': [], 'test': [{'input': [[1]]}, {'input': [[2]]}]}}
    baseline = {'public_task': [{'attempt_1': [[0]], 'attempt_2': [[0]]} for _ in range(2)]}
    if fault == 'ids':
        baseline['old_training_task'] = baseline.pop('public_task')
    elif fault == 'query_count':
        baseline['public_task'].pop()
    elif fault == 'answer':
        baseline['public_task'][0]['attempt_1'] = [[1]]
    elif fault == 'query_label':
        tasks['public_task']['test'][0]['output'] = [[1]]
    raw = json.dumps(tasks).encode()
    (tmp_path / 'challenges.json').write_bytes(raw)
    (tmp_path / 'empty_baseline.json').write_text(json.dumps(baseline))
    plan = {'public_eval_single_arm': True, 'challenge_sha256': hashlib.sha256(raw).hexdigest(),
            'task_ids': ['public_task'], 'task_count': 1, 'query_count': 3 if fault == 'plan_count' else 2}
    if fault:
        with pytest.raises(ValueError, match='Public'):
            validate_public_inputs(plan, tmp_path)
    else:
        validate_public_inputs(plan, tmp_path)


def test_pair_queue_requires_successful_terminal_predecessor(tmp_path):
    from run_rlm_vision_pair import predecessor_succeeded
    (tmp_path / 'COMPLETED').write_text('1')
    assert not predecessor_succeeded(tmp_path, 'COMPLETED')
    (tmp_path / 'TERMINAL').write_text('2')
    assert predecessor_succeeded(tmp_path, 'COMPLETED')
    (tmp_path / 'FAILED').write_text('error')
    assert not predecessor_succeeded(tmp_path, 'COMPLETED')
    (tmp_path / 'GENERATION_EXIT_CODE').write_text('1')
    assert not predecessor_succeeded(tmp_path)


def test_independent_work_requires_explicit_terminal_policy(tmp_path):
    from run_rlm_vision_pair import predecessor_succeeded
    assert not predecessor_succeeded(tmp_path, 'TERMINAL', independent=True)
    (tmp_path / 'TERMINAL').write_text('2')
    (tmp_path / 'FAILED').write_text('Unrelated co-residency failure')
    with pytest.raises(ValueError):
        predecessor_succeeded(tmp_path, 'TERMINAL')
    assert predecessor_succeeded(tmp_path, 'TERMINAL', independent=True)


def test_empty_gpu_gate_retries_busy_and_unknown_observations(tmp_path):
    from run_rlm_vision_pair import wait_for_empty_gpu
    responses = iter(['123\n', 'N/A\n', ''])
    waits = []
    wait_for_empty_gpu(tmp_path, query=lambda: next(responses), sleep=waits.append)
    assert waits == [5, 5]


def test_long_admission_preserves_native_output_budget(monkeypatch, tmp_path):
    import io
    import run_rlm_vision_pair as runner
    requests = []

    def open_request(request, *, timeout):
        requests.append((json.loads(request.data), timeout))
        return io.StringIO(json.dumps({'model': 'fixture-model', 'usage': {'prompt_tokens': 40001},
            'choices': [{'finish_reason': 'stop', 'message': {'content': 'OK'}}]}))

    monkeypatch.setattr(runner.urllib.request, 'urlopen', open_request)
    runner.text_admission_preflight('http://synthetic', 'fixture-model', tmp_path)
    assert requests[0][1] is None
    assert requests[0][0]['max_tokens'] == 32000
    receipt = json.loads((tmp_path / 'text_admission_receipt.json').read_text())
    assert receipt['prompt_tokens'] + receipt['requested_output_tokens'] > 65536


def test_long_admission_rejects_truncated_completion(monkeypatch, tmp_path):
    import io
    import run_rlm_vision_pair as runner
    monkeypatch.setattr(runner.urllib.request, 'urlopen', lambda *args, **kwargs:
        io.StringIO(json.dumps({'model': 'fixture-model', 'usage': {'prompt_tokens': 40001},
            'choices': [{'finish_reason': 'length', 'message': {'content': 'OK'}}]})))
    with pytest.raises(RuntimeError, match='naturally completed'):
        runner.text_admission_preflight('http://synthetic', 'fixture-model', tmp_path)


def test_only_explicit_summary_treatment_changes_command():
    from run_rlm_vision_pair import arm_policy_arguments
    assert arm_policy_arguments({'vision': True}) == []
    assert arm_policy_arguments({'compaction_policy': 'qwen27_nonthinking'}) == [
        '--rlm-compaction-policy', 'qwen27_nonthinking']
    assert arm_policy_arguments({'compaction_policy': 'qwen27_nonthinking_matched'}) == [
        '--rlm-compaction-policy', 'qwen27_nonthinking_matched']
    with pytest.raises(ValueError, match='Unknown'):
        arm_policy_arguments({'compaction_policy': 'typo'})


def _runnable_hypothesis_command_plan():
    return {
        'python': '/opt/python/bin/python',
        'model_id': 'synthetic-model',
        'opencode': '/opt/opencode',
        'capture_port': 8085,
        'arms': [{'name': 'text', 'vision': False}],
    }


def test_early_runnable_hypothesis_plan_is_opt_in_and_changes_only_two_flags(tmp_path):
    from run_rlm_vision_pair import generation_command

    plan = _runnable_hypothesis_command_plan()
    baseline = generation_command(plan, plan['arms'][0], tmp_path / 'arm', tmp_path / 'bundle')
    explicit_legacy = dict(plan, autonomous_artifact_contract=False, early_runnable_hypothesis=False)
    assert generation_command(
        explicit_legacy, explicit_legacy['arms'][0], tmp_path / 'arm', tmp_path / 'bundle'
    ) == baseline

    treatment = dict(
        plan,
        autonomous_artifact_contract=True,
        early_runnable_hypothesis=True,
    )
    command = generation_command(
        treatment, treatment['arms'][0], tmp_path / 'treatment', tmp_path / 'bundle'
    )
    assert command.count('--autonomous-artifact-contract') == 1
    assert command.count('--early-runnable-hypothesis') == 1
    anchor = command.index('--detailed-training-feedback')
    assert command[anchor - 2:anchor] == [
        '--autonomous-artifact-contract', '--early-runnable-hypothesis'
    ]


def test_early_runnable_hypothesis_plan_requires_autonomous_contract(tmp_path):
    from run_rlm_vision_pair import generation_command

    plan = dict(_runnable_hypothesis_command_plan(), early_runnable_hypothesis=True)
    with pytest.raises(ValueError, match='requires autonomous_artifact_contract=true'):
        generation_command(plan, plan['arms'][0], tmp_path / 'arm', tmp_path / 'bundle')


def test_generic_arc_dsl_command_is_opt_in_and_bundle_local(tmp_path):
    from run_rlm_vision_pair import generation_command

    source = Path('/media/jcole75/8T/arc2026-cache/arc-dsl-generic-635de490')
    if not source.is_dir():
        pytest.skip('Pinned generic ARC-DSL cache unavailable')
    bundle = tmp_path / 'bundle'
    generic = bundle / 'third_party/arc_dsl_generic'
    generic.mkdir(parents=True)
    for name in ('SOURCE_RECEIPT.json', 'LICENSE', 'arc_types.py', 'constants.py', 'dsl.py'):
        shutil.copyfile(source / name, generic / name)
    plan = _runnable_hypothesis_command_plan()
    baseline = generation_command(plan, plan['arms'][0], tmp_path / 'arm', bundle)
    treatment = dict(plan, generic_arc_dsl_bundle_subdir='third_party/arc_dsl_generic')
    command = generation_command(treatment, treatment['arms'][0], tmp_path / 'arm', bundle)
    assert command == baseline + ['--generic-arc-dsl-source', str(generic)]
    (generic / 'solvers.py').write_text('# task-indexed solver must not be bundled')
    with pytest.raises(ValueError, match='exactly the pinned generic files'):
        generation_command(treatment, treatment['arms'][0], tmp_path / 'arm', bundle)
    (generic / 'solvers.py').unlink()
    (generic / 'dsl.py').write_text((generic / 'dsl.py').read_text() + '\n# altered')
    with pytest.raises(ValueError, match='source content mismatch: dsl.py'):
        generation_command(treatment, treatment['arms'][0], tmp_path / 'arm', bundle)


def test_compact_arc_skill_changes_only_one_generation_flag(tmp_path):
    from run_rlm_vision_pair import generation_command

    plan = _runnable_hypothesis_command_plan()
    bundle = tmp_path / 'bundle'
    baseline = generation_command(plan, plan['arms'][0], tmp_path / 'arm', bundle)
    treatment = dict(plan, compact_arc_skill=True)
    command = generation_command(treatment, treatment['arms'][0], tmp_path / 'arm', bundle)
    assert command.count('--compact-arc-skill') == 1
    assert [arg for arg in command if arg != '--compact-arc-skill'] == baseline
    with pytest.raises(ValueError, match='must be a boolean'):
        generation_command(dict(plan, compact_arc_skill='yes'), plan['arms'][0],
                           tmp_path / 'arm', bundle)


def test_visible_size_order_changes_only_runner_job_order(tmp_path):
    from run_rlm_vision_pair import generation_command

    plan = _runnable_hypothesis_command_plan()
    bundle = tmp_path / 'bundle'
    baseline = generation_command(plan, plan['arms'][0], tmp_path / 'arm', bundle)
    treatment = dict(plan, job_order='visible-sjf')
    command = generation_command(treatment, treatment['arms'][0], tmp_path / 'arm', bundle)
    assert command == baseline + ['--job-order', 'visible-sjf']
    with pytest.raises(ValueError, match='must use visible-sjf or explicit'):
        generation_command(dict(plan, job_order='random'), plan['arms'][0],
                           tmp_path / 'arm', bundle)


def test_explicit_order_replaces_default_and_forwards_manifest(tmp_path):
    from run_rlm_vision_pair import generation_command

    plan = _runnable_hypothesis_command_plan()
    plan.update(job_order='explicit', job_order_manifest='task_order_manifest.json')
    bundle = tmp_path / 'bundle'
    command = generation_command(plan, plan['arms'][0], tmp_path / 'arm', bundle)
    assert command.count('--job-order') == 1
    index = command.index('--job-order')
    assert command[index:index + 2] == ['--job-order', 'explicit']
    assert command[-2:] == [
        '--job-order-manifest', str(bundle / 'task_order_manifest.json')
    ]
    with pytest.raises(ValueError, match='frozen task-order manifest'):
        generation_command(dict(plan, job_order_manifest='other.json'), plan['arms'][0],
                           tmp_path / 'arm', bundle)


def _early_pair_plan():
    return {
        'run_id': 'early-pair',
        'python': '/opt/python/bin/python',
        'early_source_capture': True,
        'arms': [
            {'name': 'baseline', 'vision': False, 'early_source_prompt': False},
            {'name': 'prompted', 'vision': False, 'early_source_prompt': True},
        ],
    }


def test_early_source_pair_requires_capture_and_distinct_prompt_flags():
    from run_rlm_vision_pair import validate_early_source_capture

    invalid = {
        'arms': [
            {'name': 'baseline', 'early_source_prompt': True},
            {'name': 'other'},
        ],
    }
    with pytest.raises(ValueError, match='requires early_source_capture'):
        validate_early_source_capture(invalid)

    same = {
        'early_source_capture': True,
        'arms': [{'name': 'a'}, {'name': 'b'}],
    }
    with pytest.raises(ValueError, match='one prompted and one baseline'):
        validate_early_source_capture(same)

    changed_vision = {
        'early_source_capture': True,
        'arms': [
            {'name': 'text', 'vision': False, 'early_source_prompt': False},
            {'name': 'vision', 'vision': True, 'early_source_prompt': True},
        ],
    }
    with pytest.raises(ValueError, match='differ only in early_source_prompt'):
        validate_early_source_capture(changed_vision)

    assert validate_early_source_capture({
        'arms': [{'name': 'text'}, {'name': 'vision', 'vision': True}],
    }) is False


def test_early_source_pair_commands_share_consumer_and_differ_only_prompt(tmp_path):
    from run_rlm_vision_pair import early_source_capture_commands

    plan = _early_pair_plan()
    folder = tmp_path / 'arm'
    baseline = early_source_capture_commands(
        plan, plan['arms'][0], folder, tmp_path / 'bundle', 123.0
    )
    prompted = early_source_capture_commands(
        plan, plan['arms'][1], folder, tmp_path / 'bundle', 123.0
    )
    assert prompted['consumer'] == baseline['consumer']
    assert prompted['generation_args'] == baseline['generation_args'] + [
        '--early-source-prompt'
    ]
    consumer = baseline['consumer']
    backend_index = consumer.index('--worker-sandbox-backend')
    assert consumer[backend_index + 1] == 'bubblewrap'
    assert '--checkpoint-root' in consumer
    assert '--terminal-marker' in consumer


def test_early_source_bundle_manifest_requires_producer_consumer_chain(tmp_path):
    from run_rlm_vision_pair import EARLY_SOURCE_BUNDLE_FILES, validate_early_source_bundle

    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    lines = [f'{"0" * 64}  {name}' for name in sorted(EARLY_SOURCE_BUNDLE_FILES)]
    (bundle / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    validate_early_source_bundle(bundle)
    (bundle / 'SHA256SUMS').write_text('\n'.join(lines[:-1]) + '\n')
    with pytest.raises(ValueError, match='missing manifest entries'):
        validate_early_source_bundle(bundle)


def test_early_source_pair_rejects_prompt_when_capture_disabled(tmp_path):
    from run_rlm_vision_pair import early_source_capture_commands

    plan = {
        'run_id': 'legacy', 'python': 'python', 'early_source_capture': False,
        'arms': [{'name': 'baseline', 'early_source_prompt': True}, {'name': 'other'}],
    }
    with pytest.raises(ValueError, match='requires early_source_capture'):
        early_source_capture_commands(
            plan, plan['arms'][0], tmp_path / 'arm', tmp_path / 'bundle', 1.0
        )


def test_initial_checkpoint_wait_requires_durable_empty_snapshot(tmp_path):
    from run_rlm_vision_pair import wait_for_initial_checkpoint

    class Consumer:
        def __init__(self):
            self.calls = 0

        def poll(self):
            return None

    consumer = Consumer()
    checkpoint = tmp_path / 'checkpoints'
    output = tmp_path / 'arm'
    output.mkdir()
    waits = []

    def sleep(_seconds):
        waits.append(True)
        snapshot = checkpoint / 'snapshots' / 'empty'
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / 'receipt.json').write_text(json.dumps({'available_queries': 0}))
        (snapshot / 'COMPLETE.json').write_text('{}')

    marker = wait_for_initial_checkpoint(consumer, checkpoint, output, sleep=sleep)
    assert marker.name == 'COMPLETE.json'
    assert waits == [True]
    assert json.loads((output / 'EARLY_CAPTURE_STATUS.json').read_text())['status'] == (
        'initial_empty_checkpoint_ready'
    )


def test_initial_checkpoint_failure_is_visible():
    from run_rlm_vision_pair import wait_for_initial_checkpoint

    class Consumer:
        def poll(self):
            return 17

    with pytest.raises(RuntimeError, match='before initial checkpoint'):
        wait_for_initial_checkpoint(Consumer(), '/tmp/no-checkpoint', Path('/tmp'))


def test_generation_terminal_marker_drains_consumer_and_preserves_failure(tmp_path):
    import io
    from run_rlm_vision_pair import run_generation_with_capture

    class Generation:
        def __init__(self):
            self.polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 3

        def terminate(self):
            raise AssertionError('terminal generation should not be terminated')

        def wait(self, **_kwargs):
            return 3

    class Consumer:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True
            return 0

        def poll(self):
            return 0 if self.waited else None

    generation = Generation()
    consumer = Consumer()
    waits = []
    process, generation_exit, consumer_exit = run_generation_with_capture(
        ['solver'], {}, io.StringIO(), tmp_path, 'http://synthetic', consumer,
        popen=lambda *args, **kwargs: generation,
        probe=lambda _base: True, sleep=waits.append,
    )
    assert process is generation
    assert generation_exit == 3
    assert consumer_exit == 0
    assert consumer.waited is True
    assert (tmp_path / 'GENERATION_TERMINAL').is_file()
    assert (tmp_path / 'GENERATION_EXIT_CODE').read_text() == '3'
    assert json.loads((tmp_path / 'EARLY_CAPTURE_STATUS.json').read_text())['status'] == 'drained'


def test_generation_detects_consumer_exit_before_terminal(tmp_path):
    from run_rlm_vision_pair import wait_for_generation_health

    class Generation:
        def poll(self):
            return None

    class Consumer:
        def poll(self):
            return 9

    with pytest.raises(RuntimeError, match='consumer terminated before generation terminal'):
        wait_for_generation_health(
            Generation(), 'http://synthetic', tmp_path,
            consumer=Consumer(), probe=lambda _base: True,
        )
    status = json.loads((tmp_path / 'GENERATION_STATUS.json').read_text())
    assert status['status'] == 'consumer_terminated_during_generation'
    assert status['consumer_exit_code'] == 9


def test_generation_retries_transient_consumer_observation_error(tmp_path):
    from run_rlm_vision_pair import wait_for_generation_health

    class Generation:
        def __init__(self):
            self.calls = 0

        def poll(self):
            self.calls += 1
            return None if self.calls < 3 else 0

    class Consumer:
        def __init__(self):
            self.calls = 0

        def poll(self):
            self.calls += 1
            if self.calls == 1:
                raise OSError('temporary process observation failure')
            return None

    generation = Generation()
    consumer = Consumer()
    waits = []
    result = wait_for_generation_health(
        generation, 'http://synthetic', tmp_path, consumer=consumer,
        probe=lambda _base: True, sleep=waits.append,
    )
    assert result == 0
    assert consumer.calls == 2
    assert waits == [5, 5]
    assert json.loads((tmp_path / 'GENERATION_STATUS.json').read_text())['status'] == 'terminal'


def test_slow_live_startup_survives_observation_errors(tmp_path):
    times = iter([601, 900, 1200])
    calls = []

    def probe(_):
        calls.append('probe')
        if len(calls) < 3:
            raise TimeoutError('health not ready')
        return True

    observations = iter([subprocess.TimeoutExpired('docker inspect', 10),
                         {'Status': 'running', 'Running': True}])

    def inspect(_):
        state = next(observations)
        if isinstance(state, Exception):
            raise state
        return state

    waits = []
    wait_for_model('http://example', 'owned-server', tmp_path, 0,
                   probe=probe, inspect=inspect, clock=lambda: next(times),
                   sleep=waits.append)
    assert len(calls) == 3
    assert waits == [3, 3]
    assert json.loads((tmp_path / 'STARTUP_STATUS.json').read_text()) == {
        'status': 'ready', 'elapsed_seconds': 1200}


def test_authoritative_server_exit_fails_without_waiting(tmp_path):
    def no_wait(_):
        pytest.fail('Terminal server must not be polled indefinitely')

    with pytest.raises(RuntimeError, match='terminated during startup'):
        wait_for_model('http://example', 'owned-server', tmp_path, 0,
                       probe=lambda _: False,
                       inspect=lambda _: {'Status': 'exited', 'ExitCode': 1},
                       clock=lambda: 10, sleep=no_wait)
    status = json.loads((tmp_path / 'STARTUP_STATUS.json').read_text())
    assert status['container_state']['ExitCode'] == 1


def test_image_admission_has_no_wall_deadline(monkeypatch, tmp_path):
    import io
    import run_rlm_vision_pair as runner

    requests = []

    def open_request(request, *, timeout):
        requests.append((json.loads(request.data), timeout))
        return io.StringIO(json.dumps({'model': 'fixture-model',
            'choices': [{'message': {'content': 'Red and blue cells.'}}]}))

    monkeypatch.setattr(runner.urllib.request, 'urlopen', open_request)
    runner.vision_preflight('http://synthetic', 'fixture-model', tmp_path)
    assert requests[0][1] is None
    assert requests[0][0]['max_tokens'] == 256  # synthetic image-admission only
    receipt = json.loads((tmp_path / 'vision_preflight_receipt.json').read_text())
    assert receipt['status'] == 'passed'
    assert receipt['synthetic_only'] is True
