#!/usr/bin/env python3
"""Measure a completed-boundary extractor and training-only sandbox replay."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modules.opencode_reasoning_candidates import completed_candidates, disposable_database
from scripts.opencode_early_answer_worker import WorkerConfig, _execute_query

RUNS = Path('/media/jcole75/8T/arc2026-runs')
SCRATCH = RUNS / ('opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_'
                  '20260914_v1_trace_archive/recovery_scratch/scratch_58f5dbd5')
OUTPUT = ROOT / 'docs/experiments/opencode_completed_candidate_feasibility_20260914.json'


def main():
    database = SCRATCH / '.local/share/opencode/opencode.db'
    evidence = [database.with_name(database.name + suffix) for suffix in ('', '-wal', '-shm')]
    hashes = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence if p.exists()}
    before = hashes()
    started = time.perf_counter()
    with disposable_database(database) as connection:
        candidates = completed_candidates(connection,
            session_ids={'ses_f60694b64ffeeUG6k4tCzeZA0s'},
            message_ids={'msg_09fa44b90001u06VEyD39qokL7'},
            observed_unix=1789385419.85, cutoff_unix=1789385722.2001443)
    elapsed = time.perf_counter() - started
    if len(candidates) != 1:
        raise ValueError('known complete boundary did not produce exactly one source')
    candidate = candidates[0]
    if candidate['source_sha256'] != '815f0dda9f51d52fc8ac4197ebd8310b946628519b6c21249279bc987b94db38':
        raise ValueError('source bytes changed')
    data = json.loads((SCRATCH / 'arc_data.json').read_text())
    if set(data) != {'train'}:
        raise ValueError('training fixture contains additional keys')
    config = WorkerConfig(timeout_seconds=30)
    trials = []
    work = RUNS / 'completed_candidate_cpu_20260914'
    work.mkdir(exist_ok=True)
    for repetition in range(3):
        with tempfile.TemporaryDirectory(prefix='train-', dir=work) as temporary:
            rows = []
            trial_started = time.perf_counter()
            for index, pair in enumerate(data['train']):
                t = time.perf_counter()
                result = _execute_query(candidate['source'].encode(),
                    {'test_index': index, 'input': pair['input']}, Path(temporary), config)
                rows.append({'pair_index': index, 'seconds': time.perf_counter()-t,
                             'status': result['status'],
                             'exact_training_pair': result.get('grid') == pair['output'],
                             'error': result.get('error')})
            trials.append({'repetition': repetition, 'seconds': time.perf_counter()-trial_started,
                           'pairs': rows})
    after = hashes()
    if before != after:
        raise ValueError('original evidence changed')
    receipt = {'schema': 'opencode-completed-candidate-feasibility-v1',
        'candidate': {k: v for k,v in candidate.items() if k != 'source'},
        'extract_seconds_including_disposable_copy': elapsed,
        'sandbox_policy': config.policy_record(), 'trials': trials,
        'source_evidence_hashes': before, 'source_evidence_unchanged': True,
        'model_calls': 0, 'query_inputs_executed': False, 'query_answers_loaded': False,
        'limit': 'Selected known candidate, local CPU mechanism test; not an online solve, prevalence estimate, or GH200 throughput result. Thirty seconds is a diagnostic safety limit, not a proposed competition cap.'}
    OUTPUT.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({'receipt': str(OUTPUT), 'extract_seconds': elapsed,
                     'trial_seconds': [t['seconds'] for t in trials],
                     'all_training_pairs_passed': all(p['exact_training_pair'] for t in trials for p in t['pairs'])}))


if __name__ == '__main__':
    main()
