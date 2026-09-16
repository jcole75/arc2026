#!/usr/bin/env python3
"""Freeze a third paired admission-order seed without dispatching inference."""
from __future__ import annotations

import json
from pathlib import Path

import prepare_opencode_c15_sjf_seed2_pair_20260914 as prior


ROOT = Path(__file__).resolve().parents[1]
SEED = 20260912
CHALLENGE = f'opencode_rlm27_ctx65k_n30_c15_challenge_seed{SEED}_20260914_v1'
SJF = f'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed{SEED}_20260914_v1'
PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1'


def main() -> None:
    # The first pair ran challenge -> SJF and the second SJF -> challenge.
    # Predeclare the third pair before reading the terminal second-pair result.
    prior.SECOND_SEED = SEED
    pairs = (
        ('challenge', prior.CONTROL, CHALLENGE, PREDECESSOR),
        ('visible_sjf', prior.TREATMENT, SJF, CHALLENGE),
    )
    rows = [prior.prepare_one(*row) for row in pairs]
    if rows[0]['challenge_sha256'] != rows[1]['challenge_sha256']:
        raise ValueError('third-seed arms use different challenge bytes')
    if rows[0]['seed'] != rows[1]['seed'] or rows[0]['task_order_seed'] != rows[1]['task_order_seed']:
        raise ValueError('third-seed arms are not seed matched')
    commands = [prior.generation_command(Path(row['bundle']), f'seed3_pair_{i}')
                for i, row in enumerate(rows)]
    normalized = [[word.replace(row['run_id'], 'RUN_ID') for word in command]
                  for row, command in zip(rows, commands)]
    if normalized[0] != normalized[1][:-2] or normalized[1][-2:] != ['--job-order', 'visible-sjf']:
        raise ValueError('third-seed generation argv differs beyond job order')
    receipt = {
        'schema': 'opencode-c15-visible-sjf-seed3-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'order': 'challenge_then_visible_sjf',
        'sampling_seed': SEED,
        'task_order_seed': rows[0]['task_order_seed'],
        'predecessor': PREDECESSOR,
        'rows': rows,
        'generation_commands': commands,
        'command_diff_only_job_order': True,
        'interpretation_limit': (
            'This is a third paired execution on an already exposed public30 development panel. '
            'It cannot serve as independent confirmation or an L4 result.'
        ),
    }
    destination = ROOT / 'docs/experiments/opencode_c15_visible_sjf_seed3_pair_preparation_20260914.json'
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(destination)


if __name__ == '__main__':
    main()
