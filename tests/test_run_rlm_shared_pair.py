import json
from pathlib import Path

import pytest

from run_rlm_shared_pair import generation_command, validate_shared_plan


def plan():
    return {'shared_task_slots': 15, 'concurrency': 15, 'model_port': 8004,
        'shared_capture_ports': {'default': 8014, 'summary': 8015},
        'arms': [{'name': 'default', 'vision': False},
                 {'name': 'summary', 'vision': False, 'compaction_policy': 'qwen27_nonthinking_matched'}],
        'python': '/python', 'model_id': 'model', 'opencode': '/opencode',
        'root_context_size': 65536, 'root_output_limit': 32768,
        'remote_output': '/run', 'experiment': 'shared'}


def test_shared_pair_capacity_and_ports_fail_closed():
    p = plan()
    assert validate_shared_plan(p)
    for update in ({'shared_task_slots': 30}, {'concurrency': 30},
                   {'shared_capture_ports': {'default': 8004, 'summary': 8005}},
                   {'early_source_capture': True}):
        invalid = {**p, **update}
        with pytest.raises(ValueError): validate_shared_plan(invalid)


def test_policy_pair_keeps_reasoning_and_only_request_level_treatment():
    p = plan()
    commands = [generation_command(p, arm, Path('/run')/arm['name'], Path('/bundle'), 'a'*64)
                for arm in p['arms']]
    for command in commands:
        assert command[command.index('--output-limit') + 1] == '32768'
        assert command[command.index('--context-size') + 1] == '65536'
        assert '--no-task-timeout' in command
        assert command[command.index('--shared-slot-capacity') + 1] == '15'
        assert command[command.index('--deadline-seconds') + 1] == '0'
    assert '--rlm-compaction-policy' not in commands[0]
    assert commands[1][-2:] == ['--rlm-compaction-policy', 'qwen27_nonthinking_matched']


@pytest.mark.parametrize('generation_exit', [0, 1])
def test_shared_lifecycle_starts_server_once_and_preserves_peer_isolation(monkeypatch, tmp_path, generation_exit):
    import run_rlm_shared_pair as runner
    import run_rlm_vision_pair as parent
    p = {**plan(), 'remote_output': str(tmp_path), 'container': 'owned',
         'challenge_sha256': 'c'*64, 'seed': 123}
    calls, processes = [], []
    (tmp_path/'container_id.txt').write_text('container-id')
    monkeypatch.setattr(parent, 'wait_for_model', lambda *_: None)
    monkeypatch.setattr(parent, 'vision_preflight', lambda *_: None)
    monkeypatch.setattr(runner, '_track_descendants', lambda *_: None)
    monkeypatch.setattr(runner.time, 'sleep', lambda *_: None)
    def run(cmd, **kwargs):
        calls.append(cmd)
    def inspect(*args, **kwargs):
        return json.dumps([{'Id': 'container-id', 'Image': 'image-id', 'Config': {'Cmd': ['serve']},
                            'Mounts': [], 'State': {'StartedAt': 'now', 'Status': 'running'}}])
    class Process:
        def __init__(self, cmd, **kwargs):
            self.generator = 'run_nvarc_opencode_fallback.py' in cmd[2]
            self.pid = len(processes) + 100
            self.exit = generation_exit if self.generator else None
            if not self.generator:
                kwargs['stdout'].write('capture_proxy_ready\n'); kwargs['stdout'].flush()
            processes.append(self)
        def poll(self): return self.exit
        def terminate(self): self.exit = -15
        def wait(self, **kwargs): return self.exit
    monkeypatch.setattr(runner.subprocess, 'run', run)
    monkeypatch.setattr(runner.subprocess, 'check_output', inspect)
    monkeypatch.setattr(runner.subprocess, 'Popen', Process)
    if generation_exit:
        with pytest.raises(RuntimeError, match='exited 1'):
            runner.run_shared_pair(p, tmp_path, Path('/bundle'))
        assert (tmp_path/'FAILED').is_file()
        assert (tmp_path/'summary/ABORTED.json').is_file()
    else:
        runner.run_shared_pair(p, tmp_path, Path('/bundle'))
        assert (tmp_path/'default/COMPLETED').exists()
        assert (tmp_path/'summary/COMPLETED').exists()
    assert len([c for c in calls if c[:3] == ['sudo', 'docker', 'start']]) == 1
    assert len([c for c in calls if c[:3] == ['sudo', 'docker', 'stop']]) == 1
    assert sum(proc.generator for proc in processes) == 2
    assert all(proc.poll() is not None for proc in processes)
    for arm in ['default', 'summary']:
        receipt = json.loads((tmp_path/arm/'DISPATCH_RECEIPT.json').read_text())
        assert receipt['arm'] == arm
        assert receipt['global_task_slots'] == 15
