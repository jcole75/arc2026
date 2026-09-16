"""Overlay verified passive candidates after the unchanged primary/OpenCode merge.

The baseline submission is rebuilt from ordinary task records at *every*
checkpoint. Captures live in a separate immutable bank, so a later normal task
return cannot erase them and always takes priority over them. This module has
no score or target access and does not execute candidate code.
"""
from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.modules.nvarc_opencode_ensemble import as_arc_grid, is_placeholder_grid
from scripts.opencode_passive_candidate_verification import projected_task_sha256


ATTEMPTS = ('attempt_1', 'attempt_2')
SHA256 = re.compile(r'[0-9a-f]{64}\Z')


def _eligible(event: Mapping[str, Any], task: Mapping[str, Any], cutoff_unix: float) -> bool:
    """Accept only a complete, source-bound, training-verified host receipt."""
    source_hash = event.get('source_sha256')
    if not isinstance(source_hash, str) or SHA256.fullmatch(source_hash) is None:
        return False
    if (not event.get('message_id') or not event.get('session_id') or
            not event.get('part_id') or
            not isinstance(event.get('fence_index'), int) or event['fence_index'] < 0 or
            event.get('boundary_kind') != 'completed_message' or
            event.get('lifecycle_evidence') != 'completed_message_in_live_stage'):
        return False
    receipt = event.get('receipt')
    if not isinstance(receipt, Mapping) or receipt.get('source_sha256') != source_hash:
        return False
    if receipt.get('task_sha256') != projected_task_sha256(dict(task)):
        return False
    if receipt.get('training_ok') is not True or receipt.get('status') not in ('verified', 'verified_partial'):
        return False
    if receipt.get('model_feedback') is not False or receipt.get('query_answers_loaded') is not False:
        return False
    try:
        completed = float(event['message_completed_unix'])
        observed = float(event['observed_unix'])
        verified = float(receipt['finished_unix'])
    except (KeyError, TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in (completed, observed, verified)):
        return False
    if not completed <= observed <= verified <= cutoff_unix:
        return False
    candidates = receipt.get('candidates')
    return isinstance(candidates, list) and len(candidates) == len(task.get('test', []))


def overlay_passive_candidates(
    baseline: Mapping[str, Any],
    bank: Sequence[Mapping[str, Any]],
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Any],
    *,
    cutoff_unix: float,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Fill only baseline-empty slots, in deterministic completed-message order.

    The baseline merge filters normal placeholder ``[[0]]`` grids. For empty
    NVARC slots, that value in the freshly rebuilt baseline is therefore a
    placeholder; the same value supplied by a verified capture is a *valid*
    candidate. A kept NVARC ``[[0]]`` stays valid by slot provenance. The
    caller must use a new baseline merge rather than feeding this overlay's
    previous output back into the function.
    """
    if not math.isfinite(cutoff_unix):
        raise ValueError('passive publication requires a finite cutoff')
    result = copy.deepcopy(dict(baseline))
    occupied: set[tuple[str, int, str]] = set()
    stats = {'bank_events': len(bank), 'eligible_events': 0, 'filled_attempt_1': 0,
             'filled_attempt_2': 0, 'rejected_events': 0}
    def order_key(item: Mapping[str, Any]) -> tuple[str, float, str]:
        try:
            completed = float(item.get('message_completed_unix', math.inf))
        except (TypeError, ValueError):
            completed = math.inf
        return str(item.get('task_id')), completed, str(item.get('source_sha256'))

    ordered = sorted(bank, key=order_key)
    for event in ordered:
        task_id = str(event.get('task_id'))
        task = challenges.get(task_id)
        if not isinstance(task, Mapping) or not _eligible(event, task, cutoff_unix):
            stats['rejected_events'] += 1
            continue
        stats['eligible_events'] += 1
        for index, raw_grid in enumerate(event['receipt']['candidates']):
            grid = as_arc_grid(raw_grid)
            if grid is None:
                continue
            rows = result.get(task_id)
            statuses = slot_report.get(task_id) or []
            if not isinstance(rows, list) or index >= len(rows) or index >= len(statuses):
                continue
            row, status = rows[index], statuses[index]
            if not isinstance(row, dict) or not isinstance(status, Mapping):
                continue
            # A kept slot is valid regardless of its value. For an empty slot,
            # a freshly merged non-placeholder value came from the normal run.
            valid = [row[attempt] for attempt in ATTEMPTS
                     if attempt in status.get('kept', ()) or
                     (task_id, index, attempt) in occupied or
                     (attempt in status.get('empty', ()) and
                      not is_placeholder_grid(row.get(attempt)))]
            if grid in valid:
                continue
            for attempt in ATTEMPTS:
                if (attempt in status.get('empty', ()) and
                        (task_id, index, attempt) not in occupied and
                        is_placeholder_grid(row.get(attempt))):
                    row[attempt] = copy.deepcopy(grid)
                    occupied.add((task_id, index, attempt))
                    stats[f'filled_{attempt}'] += 1
                    break
    return result, stats
