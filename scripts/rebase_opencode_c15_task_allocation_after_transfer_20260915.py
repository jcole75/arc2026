#!/usr/bin/env python3
"""Rebase the never-dispatched allocation block behind the transfer block."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_preparation_20260915.json'
TRANSFER = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_preregistration_20260915.json'
OLD_PREDECESSOR = 'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260916_replication_20260915_v1'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    receipt = json.loads(RECEIPT.read_text())
    transfer = json.loads(TRANSFER.read_text())
    if receipt.get('schema') == 'opencode-c15-task-allocation-pair-preparation-v2':
        print(RECEIPT)
        return
    if (receipt.get('schema') != 'opencode-c15-task-allocation-pair-preparation-v1'
            or receipt.get('status') != 'conditional_prepared_not_uploaded_queued_or_scored'
            or receipt.get('promotion_authorized') is not False
            or receipt.get('query_labels_deployed') is not False
            or len(receipt.get('runs') or []) != 4):
        raise RuntimeError('allocation preparation is not the never-dispatched v1 block')
    if (transfer.get('schema') != 'opencode-c15-rescue-transfer30-pair-preregistration-v1'
            or transfer.get('execution_order')[-1] !=
            'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1'):
        raise RuntimeError('transfer predecessor identity changed')
    old_receipt_sha = sha(RECEIPT)
    predecessor = transfer['execution_order'][-1]
    if receipt['runs'][0].get('predecessor') != OLD_PREDECESSOR:
        raise RuntimeError('old first predecessor differs')
    for row in receipt['runs']:
        bundle = Path(row['bundle'])
        plan_path = bundle / 'PLAN.json'
        plan = json.loads(plan_path.read_text())
        if plan.get('run_id') != row['run_id'] or plan.get('dispatch_status') != \
                'conditional_prepared_not_dispatched':
            raise RuntimeError(f'prepared allocation plan changed: {row["run_id"]}')
        row['predecessor'] = predecessor
        plan['predecessor'] = f'{REMOTE_ROOT}/{predecessor}'
        plan['dispatch_status'] = 'conditional_prepared_waiting_for_transfer_gate'
        plan['prerequisite_result'] = \
            'docs/experiments/opencode_c15_rescue_transfer30_pair_result_20260915.json'
        plan['prerequisite_gate'] = transfer['promotion_gate']
        plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
        manifest(bundle)
        row['manifest_sha256'] = sha(bundle / 'SHA256SUMS')
        predecessor = row['run_id']
    receipt.update({
        'schema': 'opencode-c15-task-allocation-pair-preparation-v2',
        'status': 'conditional_prepared_waiting_for_transfer_gate',
        'updated_unix': time.time(),
        'initial_predecessor': transfer['execution_order'][-1],
        'prerequisite_result':
            'docs/experiments/opencode_c15_rescue_transfer30_pair_result_20260915.json',
        'prerequisite_gate': transfer['promotion_gate'],
        'v1_receipt_sha256_before_rebase': old_receipt_sha,
        'rebase_changes': [
            'first predecessor moved from the terminal rescue replication to the final transfer arm',
            'all four immutable bundle manifests regenerated after predecessor metadata update',
            'solver source, task panel, task-order manifests, seeds, arms and endpoints unchanged',
        ],
    })
    temporary = RECEIPT.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    temporary.replace(RECEIPT)
    print(RECEIPT)


if __name__ == '__main__':
    main()
