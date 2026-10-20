import ast
import concurrent.futures
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from q38_safety import atomic_json, competition_rerun, initial_submission, supervise, validate_submission

HERE = Path(__file__).parent
TASKS = {'a': {'train': [], 'test': [{'input': [[1]]}, {'input': [[2, 3]]}]}}


class SafetyTests(unittest.TestCase):
    def test_false_flag_does_not_run_hidden_workload(self):
        self.assertFalse(competition_rerun('false', ['hidden'], ['train']))
        self.assertFalse(competition_rerun('0', [], []))
        self.assertTrue(competition_rerun('true', [], []))
        self.assertTrue(competition_rerun(None, ['hidden'], ['train']))
        with self.assertRaises(ValueError):
            competition_rerun('typo', [], [])

    def test_reject_malformed_grids(self):
        for grid in ([], [[]], [[10]], [[True]], [[1.0]], [[1], [2, 3]], [[0]] * 31):
            sub = initial_submission(TASKS)
            sub['a'][0]['attempt_1'] = grid
            with self.assertRaises(ValueError):
                validate_submission(sub, TASKS)

    def test_atomic_write_keeps_previous_on_interruption(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'submission.json'
            original = initial_submission(TASKS)
            atomic_json(original, path)
            with patch('q38_safety.os.replace', side_effect=OSError('injected write failure')):
                with self.assertRaises(OSError):
                    atomic_json({'broken': True}, path)
            self.assertEqual(json.loads(path.read_text()), original)
            self.assertEqual(list(Path(root).glob('*.tmp')), [])

    def test_crash_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'submission.json'
            atomic_json(initial_submission(TASKS), path)
            result = supervise("raise RuntimeError('injected setup crash')", root, 2)
            self.assertNotEqual(result['returncode'], 0)
            self.assertFalse(result['timed_out'])
            validate_submission(json.loads(path.read_text()), TASKS)

    def test_deadline_kills_worker_and_descendant_preserving_answer(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'submission.json'
            improved = initial_submission(TASKS)
            improved['a'][0]['attempt_1'] = [[9]]
            atomic_json(improved, path)
            child = 'import time; from pathlib import Path; time.sleep(2); Path("escaped").touch()'
            source = f'import subprocess, sys, time\nsubprocess.Popen([sys.executable,"-c",{child!r}])\ntime.sleep(99)'
            started = time.monotonic()
            result = supervise(source, root, .3)
            self.assertTrue(result['timed_out'])
            self.assertLess(time.monotonic() - started, 2)
            time.sleep(2)
            self.assertFalse((Path(root) / 'escaped').exists())
            self.assertEqual(json.loads(path.read_text()), improved)

    def test_built_worker_and_driver_parse_and_match_hash(self):
        import hashlib
        nb = json.loads((HERE / 'arc2-qwen38-xhigh.ipynb').read_text())
        source = ''.join(nb['cells'][1]['source'])
        tree = ast.parse(source)
        values = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id in ('WORKER_SOURCE', 'WORKER_SHA256')}
        worker = values['WORKER_SOURCE']
        ast.parse(worker)
        self.assertEqual(hashlib.sha256(worker.encode()).hexdigest(), values['WORKER_SHA256'])
        # No server or executor may leave the supervised process group.
        self.assertEqual(worker.count('start_new_session=True'), 1)  # supervisor definition only
        self.assertIn('max_tokens=65536', worker)
        self.assertIn('run(mode=RUN_MODE, n=4)', worker)

    def pipeline_scope(self, root):
        import q38_safety
        nb = json.loads((HERE / 'arc2-qwen38-xhigh.ipynb').read_text())
        tree = ast.parse(''.join(nb['cells'][1]['source']))
        worker = next(ast.literal_eval(n.value) for n in tree.body
                      if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                      and n.targets[0].id == 'WORKER_SOURCE')
        a = worker.index("atomic_json({'phase': 'pipeline'")
        b = worker.index("atomic_json({'phase': 'inference'")
        pipeline = worker[worker.index('\n', a) + 1:b]
        scope = {**vars(q38_safety), 'CHALLENGES_PATH': str(Path(root) / 'tasks.json'),
                 'SOLUTIONS_PATH': '', 'RUN_MODE': 'submit', 'DEADLINE_MIN': 1,
                 'RUN_START_TS': time.time()}
        exec(pipeline, scope)
        scope.update(OUTPUT_DIR=str(Path(root) / 'output'),
                     SUBMISSION_FILE=str(Path(root) / 'submission.json'), PROGRESS_REFRESH=0)
        return scope

    def test_pipeline_continues_after_one_task_throws(self):
        with tempfile.TemporaryDirectory() as root:
            scope = self.pipeline_scope(root)
            tasks = {name: TASKS['a'] for name in ('good', 'broken')}
            def prompt(tid, task):
                if tid == 'broken':
                    raise RuntimeError('injected task failure')
                return tid
            scope['build_prompt'] = prompt
            scope['_chat_with_recovery'] = lambda text: json.dumps({text: {'attempt_1': [[9]], 'attempt_2': [[8]]}})
            with contextlib.redirect_stdout(io.StringIO()):
                submission = scope['aggregate_to_submission'](challenges=tasks)
                stats = scope['solve_challenges'](challenges=tasks, n_parallel=2, submission=submission)
            result = json.loads(Path(scope['SUBMISSION_FILE']).read_text())
            validate_submission(result, tasks)
            self.assertEqual(stats['ok'], 1)
            self.assertEqual(len(stats['fail']), 1)
            self.assertEqual(result['good'][0]['attempt_1'], [[9]])
            self.assertEqual(result['good'][1]['attempt_1'], [[8]])

    def test_all_public_eval_and_placeholder_outputs_validate(self):
        data = Path('/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/data/unpacked')
        for name in ('evaluation', 'test'):
            source = data / f'arc-agi_{name}_challenges.json'
            if not source.exists():
                self.skipTest('Official data is not mounted')
            tasks = json.loads(source.read_text())
            with tempfile.TemporaryDirectory() as root:
                scope = self.pipeline_scope(root)
                with contextlib.redirect_stdout(io.StringIO()):
                    scope['aggregate_to_submission'](challenges=tasks)
                validate_submission(json.loads(Path(scope['SUBMISSION_FILE']).read_text()), tasks)

    def check_fixture(self, public_answer, canary=True):
        source = (HERE / 'q38_additions.py').read_text()
        func = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'commit_check')
        writes = []
        scope = {'ThreadPoolExecutor': concurrent.futures.ThreadPoolExecutor, 'ARC_DATA': '/fake',
                 'CHALLENGES_PATH': '/fake/test', 'SUBMISSION_FILE': '/fake/submission',
                 'load_json': lambda path: {str(i): TASKS['a'] for i in range(4)},
                 'build_prompt': lambda tid, task: tid, 'chat': lambda prompt: prompt,
                 'normalize_response': lambda tid, task, txt: ({tid: {'attempt_1': [[0, 2], [4, 0]]}}
                     if tid == 'rotation_canary' and canary else public_answer),
                 'save_json': lambda obj, path: writes.append(dict(obj)),
                 'aggregate_to_submission': lambda **kw: {}, 'validate_kaggle': lambda *args: []}
        exec(compile(ast.Module(body=[func], type_ignores=[]), 'commit_check', 'exec'), scope)
        return scope['commit_check'], writes

    def test_zero_parsed_answers_cannot_pass(self):
        check, writes = self.check_fixture(None)
        with self.assertRaises(AssertionError):
            check()
        self.assertFalse(writes[-1]['passed'])
        self.assertEqual(writes[-1]['public_parsed'], 0)

    def test_wrong_canary_cannot_pass_even_with_public_answers(self):
        check, writes = self.check_fixture({'wrong': {'attempt_1': [[9]]}}, canary=False)
        with self.assertRaises(AssertionError):
            check()
        self.assertFalse(writes[-1]['passed'])

    def test_valid_model_answers_can_pass(self):
        check, writes = self.check_fixture({'public': {'attempt_1': [[3]]}})
        check()
        self.assertTrue(writes[-1]['passed'])


if __name__ == '__main__':
    unittest.main()
