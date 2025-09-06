#!/usr/bin/env python3
"""
Extract the full legacy MODEL_SETTINGS dict from the last monolithic config.py
and save it as standalone reference files:

- docs/LEGACY_MODEL_SETTINGS.py  (Python dict)
- docs/LEGACY_MODEL_SETTINGS.json (JSON)

Usage:
  python docs/extract_legacy_model_settings.py

Notes:
- This script reads the legacy file content from git history. If you've rebased
  heavily and the commit hash changes, it will fall back to searching history
  for the most recent commit that touched src/modules/config.py.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_PATH = REPO_ROOT / 'src' / 'modules' / 'config.py'
OUT_PY_LEGACY = Path(__file__).parent / 'LEGACY_MODEL_SETTINGS.py'
OUT_JSON_LEGACY = Path(__file__).parent / 'LEGACY_MODEL_SETTINGS.json'
OUT_PY_LIBRARY = Path(__file__).parent / 'MODEL_SETTINGS_LIBRARY.py'
OUT_JSON_LIBRARY = Path(__file__).parent / 'MODEL_SETTINGS_LIBRARY.json'


def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, cwd=str(REPO_ROOT)).decode('utf-8', errors='replace')


def find_last_commit_for_file(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).as_posix()
    out = run(['git', 'log', '--pretty=format:%H', '--', rel])
    return out.strip().splitlines()[0]


def get_file_at_commit(commit: str, path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).as_posix()
    return run(['git', 'show', f'{commit}:{rel}'])


def extract_model_settings_block(text: str) -> str:
    # Find start of MODEL_SETTINGS = {
    start_match = re.search(r'^MODEL_SETTINGS\s*=\s*\{', text, flags=re.M)
    if not start_match:
        raise RuntimeError('MODEL_SETTINGS dict start not found')
    start = start_match.start()

    # Heuristic: end before the HELPER FUNCTIONS header (preserves full dict)
    helper_match = re.search(r'^#\s+=+\n#\s+HELPER FUNCTIONS', text, flags=re.M)
    end = helper_match.start() if helper_match else len(text)

    block = text[start:end].rstrip()
    return block


def main():
    try:
        commit = find_last_commit_for_file(TARGET_PATH)
    except Exception as e:
        raise SystemExit(f'Failed to find commit for {TARGET_PATH}: {e}')

    try:
        content = get_file_at_commit(commit, TARGET_PATH)
    except Exception as e:
        raise SystemExit(f'Failed to read legacy file at {commit}: {e}')

    block = extract_model_settings_block(content)

    # Write Python files (legacy and library names)
    py_text = (
        "# Auto-generated from legacy config at commit " + commit + "\n\n" +
        block + "\n"
    )
    OUT_PY_LEGACY.write_text(py_text)
    OUT_PY_LIBRARY.write_text(py_text)

    # Also write JSON for convenience by evaluating the dict with safe stubs
    # Warning: uses exec in a controlled context. Values are simple literals and
    # comments in the legacy file; we set the needed variables to default stubs.
    local_vars = {
        'USE_TPU': False,
        'TEST_MODE': False,
        'TEST_MODE_TTT_ITEMS': 0,
        'TEST_MODE_INFERENCE_ITEMS': 0,
        'Z_SCORE_THRESHOLD': 999999,
        'MIN_VOTES_SINGLE_PRED': 999999,
        'MIN_VOTES_AMBIGUOUS': 999999,
    }
    try:
        exec(py_text, {}, local_vars)
        model_settings = local_vars.get('MODEL_SETTINGS')
        if not isinstance(model_settings, dict):
            raise ValueError('Parsed MODEL_SETTINGS is not a dict')
        OUT_JSON_LEGACY.write_text(json.dumps(model_settings, indent=2))
        OUT_JSON_LIBRARY.write_text(json.dumps(model_settings, indent=2))
        print(f'Wrote {OUT_PY_LEGACY}, {OUT_JSON_LEGACY}, {OUT_PY_LIBRARY}, {OUT_JSON_LIBRARY}')
    except Exception as e:
        print(f'Wrote {OUT_PY_LEGACY} and {OUT_PY_LIBRARY}, but failed to produce JSON: {e}')


if __name__ == '__main__':
    main()
