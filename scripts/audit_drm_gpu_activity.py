"""Verify simultaneous multi-device process/utilization evidence, without labels."""
import argparse
import csv
import json
from pathlib import Path


def audit_activity(path, expected=4):
    samples = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    overlaps = []
    for sample in samples:
        if 'devices' not in sample or 'processes' not in sample:
            continue
        busy = set()
        for row in csv.reader(sample['devices'].splitlines(), skipinitialspace=True):
            if len(row) == 4 and float(row[2].strip().removesuffix('%').strip()) > 0:
                busy.add(row[1].strip())
        owned = set()
        for row in csv.reader(sample['processes'].splitlines(), skipinitialspace=True):
            if len(row) == 3 and row[1].strip().isdigit():
                owned.add(row[0].strip())
        if len(busy & owned) == expected:
            overlaps.append(sample['time'])
    if len(overlaps) < 2:
        raise ValueError('Insufficient repeated simultaneous GPU process/utilization evidence')
    return {'status': 'PASS_CONCURRENT_ACTIVITY', 'sample_count': len(samples),
            'overlap_samples': len(overlaps), 'first_overlap': min(overlaps),
            'last_overlap': max(overlaps), 'not_a_correctness_score': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_activity(args.path), indent=2))
