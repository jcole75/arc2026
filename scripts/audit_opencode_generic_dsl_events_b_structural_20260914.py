#!/usr/bin/env python3
"""Reproduce the Group B structural receipt with the shared event classifier."""
from __future__ import annotations

import json
from pathlib import Path

import audit_opencode_generic_dsl_events_a_20260914 as shared


ROOT = Path(__file__).resolve().parents[1]
TASK_IDS = (
    '62593bfd', '71e489b6', '7666fa5d', '78332cb0', '7b5033c1',
    '80a900e0', '89565ca0', '8b7bacbf', 'a395ee82', 'c7f57c3e',
    'cbebaa4b', 'd35bdbdc', 'da515329',
)
OUTPUT = ROOT / 'docs/experiments/opencode_generic_dsl_events_b_structural_interim_20260914.json'


def main() -> None:
    shared.TASK_IDS = TASK_IDS
    shared.OUTPUT = OUTPUT
    shared.main()
    receipt = json.loads(OUTPUT.read_text())
    receipt['schema'] = 'opencode-generic-dsl-events-b-structural-interim-v1'
    receipt['status'] = 'complete_structural_scan_semantic_review_incomplete'
    receipt['source_script'] = 'scripts/audit_opencode_generic_dsl_events_a_20260914.py'
    OUTPUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
