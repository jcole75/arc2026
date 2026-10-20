"""Author: GPT-6 (Codex)
Date: 19-October-2026
PURPOSE: Verify the combined real mask collection and reject identity/schema
damage before comparison. Cover the nonuniform masks the production loader cannot
accept, without changing its deployment constraints.
SRP/DRY check: Pass — uses the production audit and original mask artifacts.
"""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_team_pruning as audit


def registry():
    return json.loads(audit.REGISTRY.read_text())


def test_real_collection_preserves_uniform_and_nonuniform_counts():
    result = audit.audit()
    masks = {row["id"]: row for row in result["masks"]}
    assert len(masks) == 11
    assert masks["jack-prune25"]["mean_kept"] == 384
    son = masks["son-336g"]
    assert (son["min_kept"], son["mean_kept"], son["max_kept"]) == (233, 336, 423)
    assert not son["c23_count_compatible"]
    overlap = next(row for row in result["overlap"] if row["id"] == "son-384")
    assert 332 < overlap["shared_mean"] < 333


def test_checksum_damage_is_rejected():
    entry = registry()["masks"][0]
    entry["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        audit.load_keep(entry)


@pytest.mark.parametrize("damage", ["duplicate", "out_of_range", "missing_layer"])
def test_damaged_recovered_lists_are_rejected(tmp_path, damage):
    entry = next(row for row in registry()["masks"] if row["id"] == "son-336g")
    mask = json.loads((audit.ROOT / entry["path"]).read_text())
    if damage == "duplicate":
        mask["kept"]["0"][1] = mask["kept"]["0"][0]
    elif damage == "out_of_range":
        mask["kept"]["0"][0] = 512
    else:
        del mask["kept"]["47"]
    path = tmp_path / "damaged.json"
    raw = json.dumps(mask).encode()
    path.write_bytes(raw)
    entry.update(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="invalid expert|exactly 48"):
        audit.load_keep(entry)
