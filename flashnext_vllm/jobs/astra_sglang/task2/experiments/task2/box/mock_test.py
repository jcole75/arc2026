"""CPU-only rehearsal of driver.py: fake model server, fake checkpoint, real arcsolver code paths.

Exercises calibration (recorder endpoints, keep-map), the pruned model view, kaggle_main.main with an
installed environment, unlimited attempts, fault injection + crash recovery and postprocessing. It cannot test
SGLang, GPU kernels or model quality.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

FAKE = r'''
import json, sys, threading, time, os, random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
port = int(sys.argv[1]); outdir = os.environ.get('SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR', '/tmp')
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self.reply({'data': [{'id': 'arc-model'}]})
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        if self.path.startswith('/dump_expert'):
            torch.manual_seed(0)
            torch.save({'logical_count': torch.randint(0, 100, (3, 48, 512))}, outdir + f'/expert_distribution_recorder_{time.time()}.pt')
            body = b'Dump expert distribution record.\n'
            self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers()
            return self.wfile.write(body)
        if 'expert' in self.path:
            body = b'Start recording the expert distribution.\n'
            self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers()
            return self.wfile.write(body)
        time.sleep(0.05)
        last = data['messages'][-1]
        text = json.dumps(last.get('content'))
        if 'reverses every row' in text or random.random() < 0.5:
            program = 'def transform(grid):\n    return [row[::-1] for row in grid]'
            msg = {'content': '', 'reasoning_content': 'reflect', 'tool_calls': [{'id': 'x', 'type': 'function',
                   'function': {'name': 'submit', 'arguments': json.dumps({'code': program})}}]}
        else:
            msg = {'content': '', 'reasoning_content': 'look', 'tool_calls': [{'id': 'y', 'type': 'function',
                   'function': {'name': 'python', 'arguments': json.dumps({'code': 'print(len(train))'})}}]}
        self.reply({'choices': [{'message': msg, 'finish_reason': 'tool_calls'}],
                    'usage': {'completion_tokens': 300, 'prompt_tokens': 1000}})
ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
'''


def main():
    tmp = Path(tempfile.mkdtemp(dir=ROOT / 'experiments/task2'))
    job = tmp / 'job'
    sys.path.insert(0, str(ROOT / 'experiments/task2'))
    import make_job
    make_job.JOBS = tmp
    make_job.build('job', HERE.parent / 'specs/mock.json', 1.0)
    inp = tmp / 'input'
    model = inp / 'models/x/intel-qwen3.8-flash-next-w4a16-autoround/t/1'
    draft = inp / 'models/x/albucino-qwen3-8-flash-next-drafter/t/1'
    wheels = inp / 'datasets/pennyroyal-v253/wheels'
    for d in (model, draft, wheels):
        d.mkdir(parents=True)
    (model / 'config.json').write_text(json.dumps({'text_config': {'num_experts': 512, 'num_experts_per_tok': 10}}))
    for i in range(3):
        (model / f'model-0000{i}.safetensors').write_bytes(os.urandom(1 << 20))
    (model / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {f'w{i}': f'model-0000{i}.safetensors' for i in range(3)}}))
    (draft / 'config.json').write_text('{}')
    (draft / 'd.safetensors').write_bytes(os.urandom(1 << 20))
    fake = tmp / 'fake_server.py'
    fake.write_text(FAKE)
    work = tmp / 'working'
    work.mkdir()
    patch = tmp / 'patch_driver.py'
    patch.write_text(f'''
import runpy, sys, os
import arcsolver.serving as s
s.install_flash = lambda cfg, work: (sys.executable, dict(os.environ))
s.patch_expert_prune = lambda site, work: None
s.patch_forced_tool_prompt = lambda site, work: None
from pathlib import Path as _P
s.one = (lambda orig: (lambda p: orig(p) if 'site-packages' not in str(p) else _P('.')))(s.one)
real_commands = s.commands
def commands(cfg, work, python, env):
    keep = s.expert_keep_map(cfg)
    if keep:
        view, path = s.pruned_model_view(s.one(cfg['model_glob']).parent, keep, work, work)
        assert json.load(open(view / 'config.json'))['text_config']['num_experts'] == keep['num_experts']
    yield [sys.executable, {str(fake)!r}, '8000'], dict(env), 8000
import json
s.commands = commands
import arcsolver.kaggle_main as km
km.probe_inference = lambda *a, **k: None
sys.argv = ['driver.py']
runpy.run_path({str(job / 'driver.py')!r}, run_name='__main__')
''')
    env = dict(os.environ, ARC_INPUT_ROOT=str(inp), ARC_WORKDIR=str(work), ARC_BOX_END_EPOCH=str(time.time() + 900),
               PYTHONPATH=str(job))
    t = time.time()
    proc = subprocess.run([sys.executable, str(patch)], env=env, cwd=job, capture_output=True, text=True, timeout=900)
    print(proc.stdout[-6000:], proc.stderr[-6000:])
    print('seconds', round(time.time() - t, 1), 'returncode', proc.returncode)
    for line in (work / 'driver-events.jsonl').read_text().splitlines():
        print(line[:400])
    print(json.loads((work / 'solve/runtime-status.json').read_text()).get('server_restarts'))
    print(tmp)


if __name__ == '__main__':
    main()
