#!/usr/bin/env python3
"""Postprocess the compaction pair only after the queued Arcgentica pilot releases."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time


ROOT = Path('/home/jcole75/arc2026')
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
MATCHED_UNIT = 'arc-c15-matched-compaction-seed20260910-20260914.service'
ARCGENTICA_WATCHER = 'arcgentica-qwen38-after-compaction-v3.service'
ARCGENTICA_UNIT = 'arcgentica-qwen38-pilot-v3.service'
ARCGENTICA_TERMINAL = (
    '/tmp/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v3/output/terminal.json')
OBSERVERS = (
    'arc-c15-default-compaction-seed20260910-20260914.service',
    'arc-c15-matched-compaction-seed20260910-20260914.service',
)
RUN_IDS = (
    'opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1',
)
STATUS = ROOT / 'eval_out/opencode_c15_compaction_pair_postprocess_status.json'


def write(status: str, **extra) -> None:
    value = {'status': status, 'updated_unix': time.time(), **extra}
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(STATUS)


def remote_state() -> dict[str, str | bool]:
    script = f'''terminal=false
test -f {ARCGENTICA_TERMINAL} && terminal=true
printf 'terminal=%s\\n' "$terminal"
for u in {MATCHED_UNIT} {ARCGENTICA_WATCHER} {ARCGENTICA_UNIT}; do
  printf '%s=' "$u"
  systemctl --user show "$u" -p LoadState -p ActiveState --value 2>/dev/null | paste -sd : -
done'''
    raw = subprocess.check_output(
        ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST, script],
        text=True, timeout=20)
    return {key: (value == 'true' if key == 'terminal' else value)
            for key, value in (line.split('=', 1) for line in raw.splitlines() if '=' in line)}


def pilot_released(state: dict[str, str | bool]) -> bool:
    if state.get('terminal') is True:
        return True
    matched = str(state.get(MATCHED_UNIT, ''))
    watcher = str(state.get(ARCGENTICA_WATCHER, ''))
    actual = str(state.get(ARCGENTICA_UNIT, ''))
    return ('inactive' in matched and 'inactive' in watcher and
            ('inactive' in actual or 'not-found' in actual or 'failed' in actual))


def main() -> None:
    write('waiting_for_arcgentica_resource_release')
    failures = 0
    while True:
        try:
            state = remote_state()
            failures = 0
            write('waiting_for_arcgentica_resource_release', remote=state)
            if pilot_released(state):
                break
        except (OSError, subprocess.SubprocessError) as exc:
            failures += 1
            write('remote_observation_retry', failures=failures, error=repr(exc))
        time.sleep(min(60, max(5, failures * 10)))

    write('collecting_postrun_evidence', remote=state)
    for run_id, unit in zip(RUN_IDS, OBSERVERS):
        if not (ROOT / 'eval_out' / run_id / 'TOKEN_SUMMARY.json').exists():
            subprocess.run([
                str(ROOT / '.venv/bin/python'),
                str(ROOT / 'scripts/observe_opencode_prompt_ablation_20260913.py'),
                '--run-id', run_id,
                '--unit', unit,
            ], check=True, cwd=ROOT, timeout=300)
    deadline = time.time() + 900
    while time.time() < deadline:
        if all((ROOT / 'eval_out' / run_id / 'TOKEN_SUMMARY.json').exists()
               for run_id in RUN_IDS):
            break
        time.sleep(10)
    else:
        write('postrun_evidence_timeout')
        raise TimeoutError('Compaction token summaries were not produced within 15 minutes')
    subprocess.run([
        str(ROOT / '.venv/bin/python'),
        str(ROOT / 'scripts/audit_opencode_compaction_effective_payload_20260914.py'),
    ], check=True, cwd=ROOT)
    subprocess.run([
        str(ROOT / '.venv/bin/python'),
        str(ROOT / 'scripts/report_opencode_compaction_pair_20260914.py'),
    ], check=True, cwd=ROOT)
    arc_status = ROOT / 'eval_out/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v3/DASHBOARD_STATUS.json'
    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            if json.loads(arc_status.read_text()).get('status') in {'complete', 'infrastructure_failure'}:
                break
        except (OSError, ValueError):
            pass
        time.sleep(5)
    else:
        write('arcgentica_host_observer_timeout')
        raise TimeoutError('Arcgentica host observer did not publish a terminal state')
    subprocess.run([
        str(ROOT / '.venv/bin/python'),
        str(ROOT / 'scripts/prepare_gpt6_pro_compaction_arcgentica_results_packet_20260914.py'),
    ], check=True, cwd=ROOT)
    subprocess.run([
        'systemctl', '--user', 'restart', 'arc-opencode-encoding-dashboard-20260905.service'
    ], check=True)
    write('complete', report=str(
        ROOT / 'docs/experiments/opencode_c15_compaction_pair_result_20260914.json'))


if __name__ == '__main__':
    main()
