#!/usr/bin/env python3
"""Compare the selected complete fence with the frozen host verifier, label-safe."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time

from scripts import eval_opencode_precommit_reconcile_arc2 as protocol
from scripts.opencode_early_answer_worker import WorkerConfig
from scripts.opencode_passive_candidate_verification import verify_candidate, verify_candidate_frozen
from src.modules.opencode_reasoning_candidates import completed_candidates, disposable_database


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
SCRATCH = RUNS / ('opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_'
                  '20260914_v1_trace_archive/recovery_scratch/scratch_58f5dbd5')
BUNDLE = RUNS / ('opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_'
                 '20260914_v1_prepared/bundle')
OUTPUT = ROOT / 'docs/experiments/opencode_passive_verifier_equivalence_selected_20260914.json'
EXPECTED_SOURCE = '815f0dda9f51d52fc8ac4197ebd8310b946628519b6c21249279bc987b94db38'


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                      separators=(',', ':')).encode()).hexdigest()


def main() -> None:
    database = SCRATCH / '.local/share/opencode/opencode.db'
    with disposable_database(database) as connection:
        candidates = completed_candidates(connection,
            session_ids={'ses_f60694b64ffeeUG6k4tCzeZA0s'},
            message_ids={'msg_09fa44b90001u06VEyD39qokL7'},
            observed_unix=1789385419.85, cutoff_unix=1789385722.2001443)
    if len(candidates) != 1 or candidates[0]['source_sha256'] != EXPECTED_SOURCE:
        raise ValueError('selected saved source changed')
    source = candidates[0]['source'].encode()
    task = json.loads((BUNDLE / 'challenges.json').read_text())['58f5dbd5']
    if any('output' in query for query in task['test']):
        raise ValueError('test labels reached the verifier comparison')
    with tempfile.TemporaryDirectory(prefix='passive-verifier-equivalence-') as temporary:
        work = Path(temporary)
        early = verify_candidate(source, source_sha256=EXPECTED_SOURCE, task=task,
            scratch_parent=work, cutoff_unix=time.time()+60,
            config=WorkerConfig(timeout_seconds=30))
        candidate_frozen = verify_candidate_frozen(
            source, source_sha256=EXPECTED_SOURCE, task=task,
            scratch_parent=work, cutoff_unix=time.time()+60,
            timeout_seconds=30,
        )
        fixture = work / 'frozen_fixture'
        protocol.harness.seed_task_code_workspace(task, fixture,
            base_url='http://127.0.0.1:1', model_id='offline-verifier',
            include_test_inputs=False)
        (fixture / 'solver.py').write_bytes(source)
        (fixture / 'tests.py').write_text(protocol.DETAILED_TRAIN_ONLY_TESTS.replace(
            '__ARC_ROOT__', str(protocol.ROOT)))
        frozen = protocol.execute_task_solver(fixture, bwrap_bin='/usr/bin/bwrap',
            sandbox=True, sandbox_network_mode='isolated',
            test_inputs=[item['input'] for item in task['test']], timeout_s=30)
    early_values = early.get('candidates')
    frozen_values = frozen.get('candidates')
    receipt = {
        'schema': 'opencode-passive-verifier-equivalence-selected-v1',
        'task_id': '58f5dbd5', 'source_sha256': EXPECTED_SOURCE,
        'task_sha256': early['task_sha256'], 'selection': 'prior known completed-fence feasibility case',
        'early_status': early['status'], 'early_training_ok': early['training_ok'],
        'candidate_frozen_status': candidate_frozen['status'],
        'candidate_frozen_training_ok': candidate_frozen['training_ok'],
        'candidate_frozen_seconds': candidate_frozen['seconds'],
        'candidate_frozen_verifier_sha256': candidate_frozen['verifier_sha256'],
        'frozen_training_ok': frozen.get('training_ok'),
        'early_candidate_count': len(early_values) if isinstance(early_values, list) else None,
        'frozen_candidate_count': len(frozen_values) if isinstance(frozen_values, list) else None,
        'candidate_grids_equal': early_values == frozen_values,
        'candidate_frozen_grids_equal': candidate_frozen.get('candidates') == frozen_values,
        'early_output_sha256': digest(early_values) if early_values is not None else None,
        'frozen_output_sha256': digest(frozen_values) if frozen_values is not None else None,
        'early_training_pair_statuses': [row['status'] for row in early['training']],
        'frozen_error': frozen.get('error'),
        'query_labels_loaded': False, 'model_calls': 0,
        'limit': 'One selected source/task on local CPU. Equality does not prove verifier equivalence across arbitrary programs or GH200 runtime.',
    }
    OUTPUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: receipt[k] for k in ('early_status', 'early_training_ok',
        'candidate_frozen_status', 'candidate_frozen_training_ok',
        'candidate_frozen_seconds', 'frozen_training_ok',
        'candidate_grids_equal', 'candidate_frozen_grids_equal', 'frozen_error')}))


if __name__ == '__main__':
    main()
