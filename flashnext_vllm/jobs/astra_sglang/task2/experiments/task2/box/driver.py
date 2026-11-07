"""Box experiment driver (runs under the notebook's CP312 interpreter after assets are prepared).

Phases, all optional via spec.json:
  1. install the pinned serving wheel and run Astra's numerical checks, with the page-cache warm-up running
  2. calibrate: unpruned server with SGLang's expert-distribution recorder; replay this solution's own native
     traces (non-holdout tasks only) as prefill-only requests; keep the K most-routed experts per layer
  3. solve: arcsolver.kaggle_main.main (the notebook's entry point) on the holdout task ids with the keep map,
     optional fault injection (SIGKILL of one TP scheduler) to measure crash recovery
Evaluation solutions never reach the box; score locally from the returned submission.json.
"""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
WORK = Path(os.environ.get('ARC_WORKDIR', '/kaggle/working'))
INPUT = Path(os.environ.get('ARC_INPUT_ROOT', '/tmp/arc-evaluation-assets/input'))
SPEC = json.loads((JOB / 'spec.json').read_text())
END = float(os.environ['ARC_BOX_END_EPOCH'])
EVENTS = WORK / 'driver-events.jsonl'
# A Spot preemption restarts the box with the synced /kaggle/working (resume=True).
# Keep the first attempt's clock so a resumed run keeps its original deadline,
# and let arcsolver.run reuse every finished search record.
FIRST = WORK / 'driver-first-start.json'
RESUMED = FIRST.exists()
DRIVER_T0 = json.loads(FIRST.read_text())['t0'] if RESUMED else time.time()
if not RESUMED:
    WORK.mkdir(parents=True, exist_ok=True)
    FIRST.write_text(json.dumps({'t0': DRIVER_T0}))


def event(kind, **kw):
    row = {'t': round(time.time(), 1), 'event': kind, **kw}
    print('DRIVER', json.dumps(row)[:3000], flush=True)
    with EVENTS.open('a') as h:
        h.write(json.dumps(row) + '\n')


def config(overrides):
    cfg = json.loads((JOB / 'config.json').read_text())
    cfg.update(overrides)
    for key, value in list(cfg.items()):
        if key.endswith('_glob'):
            cfg[key] = value.replace('/kaggle/input/', str(INPUT) + '/', 1)
    return cfg


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw or b'{}')
    except ValueError:
        return {'text': raw.decode(errors='replace')}


def monitor(stop):
    """Host memory and GPU samples for the whole box run."""
    while not stop.wait(30):
        row = {'t': round(time.time(), 1)}
        try:
            info = {}
            for line in Path('/proc/meminfo').read_text().splitlines():
                k, v = line.split(':', 1)
                info[k] = int(v.split()[0]) * 1024
            row.update({k: round(info.get(k, 0) / 1e9, 2) for k in ('MemTotal', 'MemAvailable', 'Cached', 'MemFree')})
            row['gpu'] = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                                  '--format=csv,noheader,nounits'], text=True, timeout=20).split('\n')[:4]
        except Exception as e:
            row['error'] = type(e).__name__
        with (WORK / 'host-memory.jsonl').open('a') as h:
            h.write(json.dumps(row) + '\n')


def calibrate(spec, python, env):
    from arcsolver.serving import ServerGroup, commands, make_prefetch, stop
    from arcsolver.agent import TOOLS
    work = WORK / 'calibration'
    work.mkdir(exist_ok=True)
    cfg = config(dict(spec['server'], expert_distribution_record=True))
    env = dict(env, SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=str(work))
    group = ServerGroup(list(commands(cfg, work, python, env)), work, END - 600,
                        startup_seconds=cfg.get('startup_seconds', 3000), prefetch=make_prefetch(cfg, work))
    t0 = time.time()
    group.launch(END - 600)
    event('calibration_server_ready', seconds=round(time.time() - t0, 1))
    try:
        base = 'http://127.0.0.1:8000'
        post(base + '/start_expert_distribution_record', {})
        rows = json.loads((JOB / spec['replay']).read_text())
        stop_at = time.time() + spec.get('max_seconds', 900)
        done = {'requests': 0, 'prompt_tokens': 0, 'errors': 0}
        lock = threading.Lock()

        def one(row):
            if time.time() > stop_at:
                return
            body = {'model': 'arc-model', 'messages': row['messages'], 'tools': TOOLS, 'max_tokens': 1,
                    'temperature': 0, 'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True}}
            try:
                out = post(base + '/v1/chat/completions', body, timeout=900)
                with lock:
                    done['requests'] += 1
                    done['prompt_tokens'] += out.get('usage', {}).get('prompt_tokens', 0)
            except Exception as e:
                with lock:
                    done['errors'] += 1
                event('replay_error', error=str(e)[:300])

        t1 = time.time()
        with concurrent.futures.ThreadPoolExecutor(spec.get('replay_concurrency', 2)) as pool:
            list(pool.map(one, rows))
        done['seconds'] = round(time.time() - t1, 1)
        done['prefill_tokens_per_second'] = round(done['prompt_tokens'] / max(done['seconds'], 1), 1)
        event('replay_done', **done)
        post(base + '/stop_expert_distribution_record', {})
        post(base + '/dump_expert_distribution_record', {})
        time.sleep(5)
    finally:
        stop(group)
        from arcsolver.serving import wait_for_gpu_release
        event('gpu_released', used_mib=wait_for_gpu_release(work, 240, 1024))
    dumps = sorted(work.glob('expert_distribution_recorder_*.pt'))
    if not dumps:
        raise RuntimeError('No expert distribution dump was written')
    script = r'''
import json, sys, torch
data = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
count = data["logical_count"].double()
while count.dim() > 2: count = count.sum(0)
json.dump(count.tolist(), open(sys.argv[2], "w"))
'''
    subprocess.run([python, '-c', script, str(dumps[-1]), str(work / 'expert-counts.json')], env=env, check=True)
    counts = json.loads((work / 'expert-counts.json').read_text())
    keep_n = spec['keep']
    layers, shares = {}, []
    for layer, row in enumerate(counts):
        total = sum(row)
        if total <= 0:
            raise RuntimeError(f'Layer {layer} has no routed tokens in the calibration replay')
        order = sorted(range(len(row)), key=lambda e: (-row[e], e))[:keep_n]
        layers[str(layer)] = sorted(order)
        shares.append(sum(row[e] for e in order) / total)
    keep = {'original_experts': len(counts[0]), 'num_experts': keep_n, 'layers': layers,
            'calibration': {'tokens': done['prompt_tokens'], 'requests': done['requests'],
                            'retained_share_mean': sum(shares) / len(shares), 'retained_share_min': min(shares),
                            'retained_share_by_layer': shares,
                            'source': 'Kaggle v13 native traces, 48 non-holdout evaluation tasks, prefill replay'}}
    (WORK / 'expert-keep.json').write_text(json.dumps(keep))
    event('keep_map', num_experts=keep_n, share_mean=round(keep['calibration']['retained_share_mean'], 4),
          share_min=round(keep['calibration']['retained_share_min'], 4))
    return keep


def fault_injector(work, seconds, pattern='sglang::scheduler_TP2'):
    """SIGKILL the TP rank 2 scheduler once, `seconds` after solving starts (recovery measurement)."""
    def run():
        status = work / 'runtime-status.json'
        while time.time() < END:
            time.sleep(10)
            try:
                if json.loads(status.read_text()).get('status') == 'running':
                    break
            except Exception:
                pass
        time.sleep(seconds)
        try:
            out = subprocess.check_output(['pgrep', '-f', pattern], text=True).split()
        except subprocess.CalledProcessError:
            out = []
        if not out:
            try:
                out = [l.split()[0] for l in subprocess.check_output(['ps', '-eo', 'pid,args'], text=True).splitlines()
                       if 'TP2' in l and 'scheduler' in l]
            except Exception:
                out = []
        event('fault_injection', pids=out)
        for pid in out[:1]:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except Exception as e:
                event('fault_injection_error', error=str(e))
    threading.Thread(target=run, daemon=True).start()


def main():
    stop_monitor = threading.Event()
    threading.Thread(target=monitor, args=(stop_monitor,), daemon=True).start()
    event('driver_start', end_epoch=END, resumed=RESUMED, first_start=DRIVER_T0,
          spec={k: v for k, v in SPEC.items() if k != 'solve'})
    from arcsolver.serving import install_flash, make_prefetch
    base = config(SPEC.get('install_overrides', {}))
    t0 = time.time()
    early = make_prefetch(base, WORK)
    early = early(None, 'prefetch-setup.json') if early else None
    python, env = install_flash(base, WORK)
    if early is not None:
        early.stop()
    event('install_done', seconds=round(time.time() - t0, 1))
    keep = None
    if SPEC.get('keep_map'):
        # A keep map calibrated in an earlier run (shipped with the job, like the notebook's inline copy).
        keep = json.loads((JOB / SPEC['keep_map']).read_text())
        (WORK / 'expert-keep.json').write_text(json.dumps(keep))
        event('keep_map_loaded', num_experts=keep['num_experts'])
    cal = SPEC.get('calibrate')
    if RESUMED and (WORK / 'expert-keep.json').exists():
        keep = json.loads((WORK / 'expert-keep.json').read_text())
        cal = None
    if cal and cal.get('enabled'):
        try:
            keep = calibrate(cal, python, env)
        except Exception:
            event('calibration_failed', error=traceback.format_exc()[-3000:])
    solve = SPEC['solve']
    from arcsolver import kaggle_main
    options = [solve['pruned']] + solve.get('pruned_fallbacks', []) if keep else [solve['unpruned']]
    for number, option in enumerate(options):
        status = run_solve(solve, option, keep, python, env, number)
        if status.get('setup_seconds') is not None or time.time() > END - 3600:
            break
        event('solve_setup_failed_trying_fallback', option=number)
    stop_monitor.set()


def run_solve(solve, option, keep, python, env, number):
    from arcsolver import kaggle_main
    overrides = dict(option)
    if keep:
        overrides['expert_keep'] = str(WORK / 'expert-keep.json')
    cfg = config(overrides)
    work = WORK / ('solve' if number == 0 else f'solve-{number}')
    work.mkdir(exist_ok=True)
    cfg.update(challenges=str(JOB / 'data/arc-agi-2_evaluation_challenges.json'), work=str(work),
               task_ids=SPEC['task_ids'], deadline_epoch=min(END - solve.get('margin_seconds', 600),
               (DRIVER_T0 if solve.get('from_driver_start') else time.time()) + solve['hours'] * 3600))
    (work / 'run-config.json').write_text(json.dumps(cfg, indent=2))
    event('solve_start', pruned=bool(keep), deadline_epoch=cfg['deadline_epoch'],
          settings={k: cfg.get(k) for k in ('max_num_seqs', 'concurrency', 'mamba_cache', 'chunked_prefill_size',
                                            'max_prefill_tokens', 'attempts', 'max_model_len')})
    if solve.get('kill_after_seconds'):
        fault_injector(work, solve['kill_after_seconds'], solve.get('kill_pattern', 'sglang::scheduler_TP2'))
    status = kaggle_main.main(cfg, installed=(python, env))
    event('solve_done', status=status.get('status'), restarts=status.get('server_restarts'),
          setup_seconds=status.get('setup_seconds'), error=(status.get('error') or '')[-1500:],
          summary={k: v for k, v in (status.get('summary') or {}).items() if k != 'score'})
    return status


if __name__ == '__main__':
    try:
        main()
    except Exception:
        event('driver_failed', error=traceback.format_exc()[-4000:])
        raise
