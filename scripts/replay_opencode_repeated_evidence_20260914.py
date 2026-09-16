#!/usr/bin/env python3
"""Offline diagnostic: compare exact-call guard with substantive repeated results.

Reads frozen local event logs only. Does not use ARC query labels or alter inference.
"""
from __future__ import annotations

from collections import Counter, deque
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
ARCHIVE_NAMES = (
    'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive',
    'opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1_capture_archive',
    'opencode_rlm27_prompt_short_n30_c16_20260913_v1_capture_archive',
    'opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1_capture_archive',
    'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1_capture_archive',
    'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1_capture_archive',
)
GUARD_COPY = RUNS / 'opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1_live_audit'
OUTPUT = ROOT / 'docs/experiments/opencode_repeated_evidence_replay_20260914.json'
MUTATIONS = {'write', 'edit', 'apply_patch', 'commit_solver'}
READ_TOOLS = {'bash', 'read', 'glob', 'grep', 'arc_training_repl'}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_fingerprint(event: dict) -> str | None:
    part = event.get('part') or {}
    state = part.get('state') or {}
    if part.get('type') != 'tool' or part.get('tool') not in READ_TOOLS:
        return None
    if state.get('status') != 'completed':
        return None
    raw = state.get('output')
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and 'stdout' in parsed:
        if parsed.get('error'):
            return None
        raw = parsed.get('stdout')
    if not isinstance(raw, str) or len(raw.strip()) < 80:
        return None
    return hashlib.sha256(raw.strip().encode()).hexdigest()


def replay(path: Path, *, repeats: int = 6, window: int = 24) -> dict:
    history: deque[str] = deque(maxlen=window)
    first = None
    tool_count = 0
    writes = []
    lines = 0
    counts: Counter[str] = Counter()
    with path.open() as stream:
        for lines, line in enumerate(stream, 1):
            event = json.loads(line)
            part = event.get('part') or {}
            state = part.get('state') or {}
            if part.get('type') != 'tool' or state.get('status') not in {'completed', 'error'}:
                continue
            tool_count += 1
            if part.get('tool') in MUTATIONS:
                writes.append({'line': lines, 'completed_tool': tool_count})
                history.clear()
                continue
            if part.get('tool') not in READ_TOOLS:
                history.clear()
                continue
            fingerprint = evidence_fingerprint(event)
            if fingerprint is None:
                # Keep the window measured in completed read observations,
                # not only substantive ones; each ineligible result is unique.
                history.append(f'ineligible:{lines}')
                continue
            counts[fingerprint] += 1
            history.append(fingerprint)
            if first is None and history.count(fingerprint) >= repeats:
                first = {'line': lines, 'completed_tool': tool_count,
                         'evidence_sha256': fingerprint,
                         'occurrences_in_window': history.count(fingerprint)}
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size,
            'lines': lines, 'completed_tools': tool_count,
            'first_substantive_result_repeat': first,
            'writes': writes,
            'writes_after_first_trigger': (
                [w for w in writes if w['line'] > first['line']] if first else []),
            'max_global_substantive_result_copies': max(counts.values(), default=0)}


def main() -> None:
    paths = []
    for name in ARCHIVE_NAMES:
        paths += sorted((RUNS / name).glob('scratch*/scratch_*/.sandbox/no_write_rescue.events.jsonl'))
    paths += sorted(GUARD_COPY.glob('*/no_write_rescue.events.jsonl'))
    paths += sorted(GUARD_COPY.glob('*/no_write_rescue.literal-recovery-1.events.jsonl'))
    rows = [replay(path) for path in paths]
    result = {
        'schema': 'opencode-repeated-evidence-offline-replay-v1',
        'status': 'read_only_diagnostic_not_inference_or_score_result',
        'source_sha256': sha(Path(__file__)),
        'threshold': {'min_stdout_chars': 80, 'repeats': 6, 'window': 24,
                      'same_output_across_commands': True},
        'archives': list(ARCHIVE_NAMES),
        'caveat': ('A repeated result may come from useful distinct probes. '
                   'A write after a trigger is a high-risk case, not proof of causation. '
                   'Missing event logs are outside this replay.'),
        'rows': rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('logs', len(rows))
    for row in rows:
        trigger = row['first_substantive_result_repeat']
        if trigger:
            print(Path(row['path']).parent.parent.name, Path(row['path']).name,
                  trigger['completed_tool'], 'later_writes', len(row['writes_after_first_trigger']))
    print(OUTPUT)


if __name__ == '__main__':
    main()
