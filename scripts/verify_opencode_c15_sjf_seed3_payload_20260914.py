#!/usr/bin/env python3
"""Compare first captured root requests for the live seed-3 order pair."""
from __future__ import annotations

import json
from pathlib import Path

from verify_opencode_c15_tool_visibility_payload_20260914 import remote_first


ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1',
)
OUTPUT = ROOT / 'docs/experiments/opencode_visible_sjf_seed3_forwarded_payload_20260914.json'


def main() -> None:
    captures = {run_id: remote_first(run_id) for run_id in RUNS}
    identities = {run_id: json.loads((ROOT / 'eval_out' / run_id /
                                     'server_identity.json').read_text()) for run_id in RUNS}
    first, second = (captures[run_id] for run_id in RUNS)
    if (first['system_sha256'] != second['system_sha256']
            or first['tool_schema_sha256'] != second['tool_schema_sha256']
            or first['settings'] != second['settings']
            or identities[RUNS[0]] != identities[RUNS[1]]):
        raise ValueError('model-facing interface or server identity differs')
    result = {
        'schema': 'opencode-visible-sjf-seed3-forwarded-payload-v1',
        'status': 'first_root_request_interface_matched_not_terminal_score',
        'run_ids': RUNS,
        'system_sha256': first['system_sha256'],
        'system_characters': first['system_characters'],
        'tool_names': first['tools'],
        'tool_schema_sha256': first['tool_schema_sha256'],
        'settings': first['settings'],
        'server_identity': identities[RUNS[0]],
        'first_request_sources': {
            run_id: {'path': captures[run_id]['request_path'],
                     'sha256': captures[run_id]['request_sha256'],
                     'first_user_sha256': captures[run_id]['first_user_sha256']}
            for run_id in RUNS
        },
        'scope_limit': ('First captured root request at the OpenCode-to-proxy boundary. '
                        'Different task order changes first user content. Full run traffic '
                        'and terminal scores require separate review.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
