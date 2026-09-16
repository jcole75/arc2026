import json

import pytest

from scripts.opencode_second_guess_replace import ReplacementRejected, apply_replacement


PRIMARY = "def transform(grid):\n    value = 1\n    return [[value]]\n"


def response(action="replace", old="value = 1", new="value = 2"):
    return json.dumps({"action": action, "old": old, "new": new})


def test_applies_one_exact_distinct_replacement():
    applied = apply_replacement(PRIMARY, response())
    assert "value = 2" in applied.source
    assert applied.primary_sha256 != applied.alternative_sha256


def test_decline_requires_empty_fields():
    assert apply_replacement(PRIMARY, response("no_alternative", "", "")) is None
    with pytest.raises(ReplacementRejected, match="empty old and new"):
        apply_replacement(PRIMARY, response("no_alternative", "x", ""))


def test_rejects_nonunique_or_missing_old_text():
    with pytest.raises(ReplacementRejected, match="exactly once"):
        apply_replacement(PRIMARY, response(old="missing text", new="yield"))
    duplicated = PRIMARY + "# value = 1\n"
    with pytest.raises(ReplacementRejected, match="exactly once"):
        apply_replacement(duplicated, response())


def test_rejects_extra_keys_and_format_only_change():
    value = json.loads(response())
    value["extra"] = True
    with pytest.raises(ReplacementRejected, match="keys"):
        apply_replacement(PRIMARY, json.dumps(value))
    with pytest.raises(ReplacementRejected, match="formatting-only"):
        apply_replacement(PRIMARY, response(old="value = 1", new="value=1"))
