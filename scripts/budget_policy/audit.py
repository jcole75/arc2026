"""Archive label-pairing, chain-stratum and final provenance receipts on CPU."""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

from .data import digest, frozen_grid, load_arm
from .run import draw_tasks, summarize, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    remote = args.out / 'remote'
    ch = json.loads(Path('data/arc-agi-2_evaluation_challenges.json').read_text())
    sol = json.loads(Path('data/arc-agi-2_evaluation_solutions.json').read_text())
    chain = load_arm(remote / 'direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008')
    reference_path = remote / 'direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008'
    original = Path('/media/jcole75/8T/arc2026-runs/opsd_c1f_h100_20261012/h100_run/reference_arm_e')
    reference = load_arm(reference_path)
    pairs, strata = [], []
    for name in ('second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008',
                 'second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009'):
        rows = [json.loads(line) for line in (remote / name / 'records.jsonl').read_text().splitlines()]
        compared = [row for row in rows if 'first' in row]
        mismatches = [(row['task'], row['test_index']) for row in compared
                      if frozen_grid(row['first']) != chain[row['task'], row['test_index']].grid]
        if mismatches:
            raise ValueError('followup/primary mismatch')
        pairs.append({'arm': name, 'compared': len(compared), 'mismatches': len(mismatches)})
    for label, head in [('head', True), ('later', False)]:
        keys = [key for key in chain if (key[1] == 0) == head]
        for name, arm in [('chain3', chain), ('reference', reference)]:
            strata.append({'stratum': label, 'arm': name, 'outputs': len(keys),
                'tokens': sum(min(arm[key].tokens if arm[key].tokens is not None else 102400, 102400) for key in keys),
                'correct': sum(arm[key].tokens is not None and arm[key].tokens <= 102400
                               and arm[key].grid == frozen_grid(sol[key[0]][key[1]]) for key in keys)})
    for filename in ('records.jsonl', 'submission.json'):
        if digest(original / filename) != digest(reference_path / filename):
            raise ValueError(f'duplicated reference identity mismatch: {filename}')
    payload = {'completed_ct': datetime.now(ZoneInfo('America/Chicago')).isoformat(),
               'branch': subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip(),
               'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               'paired_followups': pairs, 'chain_strata': strata,
               'expected_proxy_outputs': summarize([sum(len(ch[t]['test']) for t in draw)
                                                    for draw in draw_tasks(ch, 400)]),
               'package_versions': {package: importlib.metadata.version(package)
                                    for package in ('numpy', 'tokenizers', 'pytest')}}
    write_json(args.out / 'audit.json', payload)
    # Keep the simulation-time manifest intact. A final manifest adds supplements,
    # builder/tests/reproduction sources, and all delivered external artifacts.
    sources = sorted(Path('scripts/budget_policy').glob('*'))
    sources += [Path('scripts/build_notebook.py'), Path('scripts/notebook_27b_only.py'),
                Path('tests/test_budget_policy.py'), Path('tests/test_build_notebook_budget_policy.py'),
                Path('docs/experiments/task_c11_20261012.md')]
    old = json.loads((args.out / 'manifest.json').read_text())
    write_json(args.out / 'final_manifest.json', {
        'completed_ct': payload['completed_ct'], 'simulation_inputs_and_code': old['inputs_and_code'],
        'final_code': {str(p): digest(p) for p in sources if p.is_file()},
        'artifacts': {p.name: digest(p) for p in args.out.iterdir()
                      if p.is_file() and p.name != 'final_manifest.json'}})
    print(json.dumps({'completed_ct': payload['completed_ct'], 'pairing': pairs, 'branch': payload['branch']}))


if __name__ == '__main__':
    main()
