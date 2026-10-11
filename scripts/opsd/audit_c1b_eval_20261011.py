#!/usr/bin/env python3
"""Host-only audit of the frozen C1b run; never feeds labels to generation."""
from pathlib import Path
import sys
import json
import hashlib
import gzip
import statistics
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/home/ubuntu/runs/opsd_c1b_teacher147_20261011')
sys.path.insert(0, str(ROOT / 'source_r4'))
from scripts.opsd.compare import score_run, paired
from scripts.opsd.common import grid_ok
from scripts.direct_arm import parse_grid


def main():
    challenges = json.loads(Path('/home/ubuntu/arc2026-staged/eval120_challenges.json').read_text())
    solution_path = Path('/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json')
    solutions = json.loads(solution_path.read_text())
    assert hashlib.sha256(solution_path.read_bytes()).hexdigest() == (
        '84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1')
    paths = {'base': ROOT / 'reference_arm_e', 'candidate': ROOT / 'gate4_restart/run/direct'}
    raw, completeness, integrity = {}, {}, {}
    for role, path in paths.items():
        raw[role], completeness[role] = score_run(path, challenges, solutions, 245760)
        records = [json.loads(line) for line in (path / 'records.jsonl').read_text().splitlines() if line.strip()]
        submission = json.loads((path / 'submission.json').read_text())
        valid = [r for r in records if not r.get('error')
                 and type((r.get('usage') or {}).get('completion_tokens')) is int]
        lengths = [r['usage']['completion_tokens'] for r in valid]
        correct = {(t, j): submission[t][j]['attempt_1'] == solutions[t][j] for t, j in raw[role]}
        independent = sum(bool(r.get('parsed') and r.get('finish') == 'stop'
                               and grid_ok(submission[r['task']][r['test_index']]['attempt_1'])
                               and correct[(r['task'], r['test_index'])]) for r in valid)
        assert sum(x['correct'] for x in raw[role].values()) == independent
        integrity[role] = {
            'exact_stopped_solves': independent,
            'parsed': sum(r.get('parsed') is True for r in valid),
            'unparsed': sum(r.get('parsed') is not True for r in valid),
            'grid_valid_parsed': sum(r.get('parsed') is True
                and grid_ok(submission[r['task']][r['test_index']]['attempt_1']) for r in valid),
            'stop': sum(r.get('finish') == 'stop' for r in valid),
            'length': sum(r.get('finish') == 'length' for r in valid),
            'min_tokens': min(lengths), 'max_tokens': max(lengths),
            'median_tokens': statistics.median(lengths), 'mean_tokens': statistics.mean(lengths),
            'all_expected_tasks_fully_solved': sum(all((t, j) in raw[role] and raw[role][(t, j)]['correct']
                for j in range(len(task['test']))) for t, task in challenges.items()),
        }
        if role == 'candidate':
            matches = checked = 0
            for record in valid:
                task, index = record['task'], record['test_index']
                trace = json.loads(gzip.open(path / 'traces' / f'{task}_{index}_a1.json.gz', 'rt').read())
                parsed = parse_grid(trace.get('content') or '')
                assert (parsed is not None) == record['parsed']
                if record['parsed']:
                    checked += 1
                    matches += parsed == submission[task][index]['attempt_1']
            integrity[role]['parsed_trace_submission_matches'] = matches
            integrity[role]['parsed_trace_submission_checked'] = checked
    capped = json.loads((ROOT / 'eval120_comparison.json').read_text())['paired']
    passed = bool(capped['shared_outputs'] == len(raw['base'])
                  and capped['paired_new_solves'] > 0
                  and capped['base_tokens_per_solve'] is not None
                  and capped['candidate_tokens_per_solve'] is not None
                  and capped['candidate_tokens_per_solve'] <= capped['base_tokens_per_solve'])
    result = {
        'created_ct': datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),
        'uncapped_completeness': completeness, 'uncapped_paired': paired(raw['base'], raw['candidate']),
        'integrity': integrity, 'solutions_sha256': hashlib.sha256(solution_path.read_bytes()).hexdigest(),
        'candidate_screen_passed': passed, 'first_failed_gate': None if passed else 4,
        'verdict': 'GO' if passed else 'NO-GO',
    }
    output = ROOT / 'eval120_additional_audit.json'
    if output.exists():
        raise ValueError('Refusing to overwrite the frozen audit')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
