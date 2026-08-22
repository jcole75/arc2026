import json
from pathlib import Path

import pytest

from scripts.audit_rl_exact_reward_provenance import (
    CONTENT_ONLY,
    DECODED,
    STRICT,
    audit_rl_exact_reward_provenance,
)


def _write(root: Path, name: str, payload: dict) -> None:
    path = root / name / "rl_run.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload))


def test_inventory_distinguishes_decoded_strict_legacy_and_unrecorded(tmp_path: Path) -> None:
    _write(tmp_path, "decoded", {"exact_reward_mode": "decoded", "exact_reward_semantics": DECODED})
    _write(tmp_path, "strict", {"exact_reward_mode": "strict", "exact_reward_semantics": STRICT})
    _write(
        tmp_path,
        "legacy",
        {"exact_reward_mode": "content_only", "exact_reward_semantics": CONTENT_ONLY},
    )
    _write(tmp_path, "old", {"algorithm": "old"})
    result = audit_rl_exact_reward_provenance(tmp_path)
    assert result["metadata_files"] == 4
    assert result["classification_counts"] == {
        "content_only": 1,
        "decoded": 1,
        "strict": 1,
        "unrecorded": 1,
    }


def test_inventory_rejects_inconsistent_claim(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "bad",
        {"exact_reward_mode": "strict", "exact_reward_semantics": CONTENT_ONLY},
    )
    with pytest.raises(ValueError, match="inconsistent"):
        audit_rl_exact_reward_provenance(tmp_path)
