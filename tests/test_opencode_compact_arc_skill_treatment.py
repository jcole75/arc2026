"""The compact procedural skill is an isolated, opt-in prompt treatment."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

from scripts.eval_opencode_precommit_reconcile_arc2 import (
    COMPACT_ARC_SKILL_REQUIREMENT,
    COMPACT_ARC_SKILL_SHA256,
    add_compact_arc_skill,
    compact_arc_skill_identity,
)


def test_compact_guidance_is_optional_hash_recorded_and_has_no_fixed_step_cap():
    baseline = 'Infer a general transform(grid).'
    off = SimpleNamespace(compact_arc_skill=False)
    on = SimpleNamespace(compact_arc_skill=True)
    assert add_compact_arc_skill(baseline, off) == baseline
    assert add_compact_arc_skill(baseline, on) == baseline + '\n\n' + COMPACT_ARC_SKILL_REQUIREMENT
    assert compact_arc_skill_identity(off)['compact_arc_skill_sha256'] is None
    assert compact_arc_skill_identity(on)['compact_arc_skill_sha256'] == hashlib.sha256(
        COMPACT_ARC_SKILL_REQUIREMENT.encode('utf-8')).hexdigest() == COMPACT_ARC_SKILL_SHA256
    assert 'tool call' not in COMPACT_ARC_SKILL_REQUIREMENT.lower()
    assert 'sixth' not in COMPACT_ARC_SKILL_REQUIREMENT.lower()
    assert 'Let the host execute test inputs.' in COMPACT_ARC_SKILL_REQUIREMENT
