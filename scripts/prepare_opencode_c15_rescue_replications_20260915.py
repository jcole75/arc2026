#!/usr/bin/env python3
"""Pre-register and freeze both possible two-seed rescue replication branches.

The same-seed rescue-only isolation is still live.  This script deliberately
does not read its score.  It prepares both decision-contingent branches so the
choice made after terminal scoring cannot change seeds, arm order, panel, or
runtime contracts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_opencode_c15_tool_visibility_pair_20260914 import generation, manifest


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
CURRENT = 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1'
SOURCES = {
    'off': 'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1',
    'on': 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1',
    'rescue_only': CURRENT,
}
SEEDS = (20260915, 20260916)
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_replication_preregistration_20260915.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_id(branch: str, arm: str, seed: int) -> str:
    branch_tag = 'r0on' if branch == 'rescue_only_vs_on' else 'onoff'
    return f'opencode_rlm27_ctx65k_n30_c15_{branch_tag}_{arm}_seed{seed}_replication_20260915_v1'


def normalized(argv: list[str], rid: str) -> list[str]:
    root = str(REMOTE / rid)
    return [value.replace(root, '<RUN>') for value in argv]


def set_frozen_sampling_seed(bundle: Path, seed: int) -> None:
    """Change the policy's exact seed gate together with the frozen plan seed."""
    policy = bundle / 'scripts/opencode_matched_eval_policy.py'
    text = policy.read_text()
    marker = '_PUBLIC_SEED = 20260910'
    if text.count(marker) != 1:
        raise ValueError(f'{policy}: expected one frozen seed gate, found {text.count(marker)}')
    policy.write_text(text.replace(marker, f'_PUBLIC_SEED = {seed}', 1))
    compile(policy.read_text(), str(policy), 'exec')


def clone(arm: str, seed: int, predecessor: str, container: str,
          branch: str, pair_position: int) -> dict:
    source_id = SOURCES[arm]
    source = RUNS / f'{source_id}_prepared/bundle'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    rid = run_id(branch, arm, seed)
    target = RUNS / f'{rid}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    set_frozen_sampling_seed(target, seed)
    plan = json.loads((target / 'PLAN.json').read_text())
    plan.update({
        'run_id': rid,
        'experiment': rid,
        'remote_output': str(REMOTE / rid),
        'remote_bundle': str(REMOTE / rid / 'bundle'),
        'container': container,
        'predecessor': str(REMOTE / predecessor),
        'source_run_id': source_id,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'seed': seed,
        'replication_branch': branch,
        'replication_pair_seed': seed,
        'replication_pair_position': pair_position,
        'purpose': ('Fresh-seed matched replication of the consequential rescue policy comparison '
                    'selected by the terminal same-seed component isolation.'),
        'comparison_scope': ('Frozen exposed public30/43, task order seed 20260912, Qwen3.8-27B '
                             'NVFP4/vLLM, c15 continuous admission, default compaction, prompts/tools, '
                             '65K root context, repair policy for this arm, and 3600-second '
                             'startup-through-cleanup clock. Only the preregistered policy contrast and '
                             'matched sampling seed vary.'),
        'comparison_limit': ('Exposed-panel replication tests seed sensitivity. It does not establish '
                             'task generalization or authorize promotion without unexposed confirmation.'),
    })
    (target / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    # The frozen runner imports this policy by module name.  Each seed bundle
    # carries its own exact seed gate, so do not reuse the prior bundle's module
    # from this preparation process.
    sys.modules.pop('opencode_matched_eval_policy', None)
    argv = generation(target, plan)
    return {
        'arm': arm,
        'seed': seed,
        'run_id': rid,
        'predecessor': predecessor,
        'container': container,
        'bundle': str(target),
        'manifest_sha256': sha(target / 'SHA256SUMS'),
        'argv': argv,
    }


def assert_pair(left: dict, right: dict, expected: str) -> None:
    a = normalized(left['argv'], left['run_id'])
    b = normalized(right['argv'], right['run_id'])
    if expected == 'repair_gate':
        flag = '--disable-first-candidate-thinking-repair'
        if (a.count(flag), b.count(flag)) not in ((0, 1), (1, 0)):
            raise ValueError('repair-gate pair does not differ by exactly one repair-disable flag')
        if [x for x in a if x != flag] != [x for x in b if x != flag]:
            raise ValueError('repair-gate pair differs beyond the repair-disable flag')
    elif expected == 'rescue_timeout':
        marker = '--no-write-rescue-timeout'
        ia, ib = a.index(marker) + 1, b.index(marker) + 1
        if {a[ia], b[ib]} != {'0', 'inf'}:
            raise ValueError('rescue-timeout pair lacks the frozen zero/inf contrast')
        aa, bb = list(a), list(b)
        aa[ia] = bb[ib] = '<RESCUE_TIMEOUT>'
        if aa != bb:
            raise ValueError('rescue-timeout pair differs beyond zero versus inf')
    else:
        raise ValueError(expected)


def prepare_branch(name: str, orders: dict[int, tuple[str, str]], contrast: str) -> dict:
    rows = []
    predecessor = CURRENT
    short = 'r0on' if name == 'rescue_only_vs_on' else 'onoff'
    for seed in SEEDS:
        pair = []
        for position, arm in enumerate(orders[seed], start=1):
            suffix = 'a' if position == 1 else 'b'
            item = clone(arm, seed, predecessor,
                         f'arc-c15-{short}-s{str(seed)[-2:]}-{suffix}', name, position)
            rows.append(item)
            pair.append(item)
            predecessor = item['run_id']
        assert_pair(pair[0], pair[1], contrast)
    return {
        'branch': name,
        'selection_condition': (
            'same-seed rescue-only scores at least 10.5/30; equality requires lower charged time '
            'and is interpreted as an efficiency hypothesis'
            if name == 'rescue_only_vs_on' else
            'same-seed rescue-only scores below 10.5/30 after a mechanically valid isolation'
        ),
        'pair_orders': {str(seed): list(orders[seed]) for seed in SEEDS},
        'contrast': contrast,
        'runs_in_dispatch_order': rows,
        'terminal_predecessor': predecessor,
    }


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    for source_id in SOURCES.values():
        source = RUNS / f'{source_id}_prepared/bundle'
        if not source.is_dir():
            raise FileNotFoundError(source)

    branches = [
        prepare_branch(
            'rescue_only_vs_on',
            {20260915: ('on', 'rescue_only'), 20260916: ('rescue_only', 'on')},
            'repair_gate',
        ),
        prepare_branch(
            'on_vs_off',
            {20260915: ('off', 'on'), 20260916: ('on', 'off')},
            'rescue_timeout',
        ),
    ]
    manifests = [
        run['manifest_sha256']
        for branch in branches for run in branch['runs_in_dispatch_order']
    ]
    receipt = {
        'schema': 'opencode-c15-rescue-replication-preregistration-v1',
        'status': 'both_conditional_branches_prepared_not_dispatched_or_scored',
        'prepared_unix': time.time(),
        'same_seed_isolation_run_id': CURRENT,
        'same_seed_terminal_score_read_by_this_script': False,
        'fresh_sampling_seeds': list(SEEDS),
        'task_order_seed': 20260912,
        'panel_sha256': sha(RUNS / f'{SOURCES["on"]}_prepared/bundle/challenges.json'),
        'task_count': 30,
        'query_count': 43,
        'concurrency': 15,
        'budget_seconds_each': 3600,
        'arm_order_balanced_across_seeds': True,
        'branches': branches,
        'all_bundle_manifest_sha256': manifests,
        'dispatch_rule': ('After terminal scoring and mechanical-isolation validation, dispatch exactly '
                          'one branch in its recorded order. Do not dispatch or inspect outcomes from the '
                          'other branch. Commit both fresh matched pairs before inspecting either result.'),
        'primary_endpoint': ('official-equivalent top-2 points over all 30 tasks, unfinished tasks zero; '
                             'also report correct query outputs and actual startup-through-cleanup time'),
        'query_labels_deployed': False,
        'promotion_authorized': False,
        'unexposed_confirmation_required': True,
        'limit': ('Prepared exposed-panel replication identity only. No bundle has been uploaded, queued, '
                  'run, scored, or promoted.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
