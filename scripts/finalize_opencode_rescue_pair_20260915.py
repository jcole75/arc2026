#!/usr/bin/env python3
"""Run the frozen rescue comparison report after both observers seal evidence."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time


ROOT = Path('/home/jcole75/arc2026')
RUN_IDS = (
    'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1',
    'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1',
)
STATUS = ROOT / 'eval_out/opencode_c15_rescue_pair_postprocess_status.json'


def write(status: str, **extra) -> None:
    value = {'status': status, 'updated_unix': time.time(), **extra}
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(STATUS)


def main() -> None:
    write('waiting_for_both_host_observers')
    while not all((ROOT / 'eval_out' / run_id / 'OBSERVER_TERMINAL.json').is_file()
                  for run_id in RUN_IDS):
        time.sleep(15)
    write('building_terminal_comparison')
    subprocess.run([
        str(ROOT / '.venv/bin/python'),
        str(ROOT / 'scripts/report_opencode_rescue_pair_20260915.py'),
    ], check=True, cwd=ROOT)
    write('building_preregistered_trace_batch')
    subprocess.run([
        str(ROOT / '.venv/bin/python'),
        str(ROOT / 'scripts/prepare_opencode_rescue_pair_trace_batch_20260915.py'),
    ], check=True, cwd=ROOT)
    write('building_gpt6_pro_results_packet')
    subprocess.run([
        str(ROOT / '.venv/bin/python'),
        str(ROOT / 'scripts/prepare_opencode_rescue_pair_pro_results_packet_20260915.py'),
    ], check=True, cwd=ROOT)
    subprocess.run([
        'systemctl', '--user', 'restart', 'arc-opencode-encoding-dashboard-20260905.service',
    ], check=True)
    write(
        'complete',
        result='docs/experiments/opencode_c15_rescue_on_off_pair_result_20260915.json',
        trace_batch='docs/experiments/pro_reviews/20260915_rescue_pair_source_batch/manifest.json',
        pro_results_packet='docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication/receipt.json',
        next_action='GPT-6 Pro results adjudication',
    )


if __name__ == '__main__':
    main()
