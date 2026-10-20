#!/usr/bin/env python3
"""Author: GPT-6 (Codex)
Date: 20-October-2026
PURPOSE: Read the shared pruning registry, verify source identities and expert lists,
and compare retained experts across the team's original mask formats without
converting masks or launching a model. Reuses C23's loader for its native format.
SRP/DRY check: Pass — C23 remains the authority for deployable C23 masks; this
only adds inspection of the recovered and research keep-list formats.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from c23_flashnext_prune import load_plan


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/flashnext/team_pruning_registry.json"


def load_keep(entry):
    path = ROOT / entry["path"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"{entry['id']}: source SHA256 mismatch")
    if entry["format"] == "c23-pruned":
        return load_plan(path, entry["sha256"])["kept"]
    if entry["format"] not in {"keep", "kept"}:
        raise ValueError(f"{entry['id']}: unsupported mask format")
    layers = json.loads(raw)[entry["format"]]
    if set(layers) - {"mtp"} != {str(i) for i in range(48)}:
        raise ValueError(f"{entry['id']}: expected exactly 48 target layers")
    for layer, ids in layers.items():
        if (not isinstance(ids, list) or len(ids) < 10
                or any(type(i) is not int or not 0 <= i < 512 for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"{entry['id']}: invalid expert list in layer {layer}")
    return {i: layers[str(i)] for i in range(48)}


def audit(registry_path=REGISTRY):
    registry = json.loads(Path(registry_path).read_text())
    if registry["schema_version"] != 1:
        raise ValueError("unsupported registry schema")
    entries = registry["masks"]
    if len({entry["id"] for entry in entries}) != len(entries):
        raise ValueError("duplicate registry IDs")
    kept, masks = {}, []
    for entry in entries:
        keep = load_keep(entry)
        counts = [len(keep[i]) for i in range(48)]
        compatible = len(set(counts)) == 1 and counts[0] % 4 == 0
        if compatible != entry["current_c23_loader_compatible"]:
            raise ValueError(f"{entry['id']}: incorrect C23 count compatibility")
        kept[entry["id"]] = keep
        masks.append(dict(id=entry["id"], min_kept=min(counts),
                          mean_kept=statistics.mean(counts), max_kept=max(counts),
                          c23_count_compatible=compatible, status=entry["status"]))
    for entry in entries:
        reference_id = entry.get("same_experts_as")
        if reference_id and kept[entry["id"]] != kept[reference_id]:
            raise ValueError(f"{entry['id']}: target experts differ from {reference_id}")
    reference = kept["jack-prune25"]
    overlap = []
    for name, keep in kept.items():
        if name == "jack-prune25":
            continue
        shared = [len(set(reference[i]) & set(keep[i])) for i in range(48)]
        jaccard = [len(set(reference[i]) & set(keep[i])) /
                   len(set(reference[i]) | set(keep[i])) for i in range(48)]
        overlap.append(dict(id=name, shared_min=min(shared),
                            shared_mean=statistics.mean(shared), shared_max=max(shared),
                            jaccard_mean=statistics.mean(jaccard)))
    return dict(masks=masks, reference="jack-prune25", overlap=overlap,
                interpretation="Overlap measures expert identity, not accuracy or transfer. "
                "Count compatibility does not convert keep lists or qualify a runtime.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = audit(args.registry)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("Verified mask identities and target-layer counts:")
    for mask in result["masks"]:
        print(f"  {mask['id']:<28} kept {mask['min_kept']:3d} / "
              f"{mask['mean_kept']:6.1f} / {mask['max_kept']:3d} (min/mean/max)")
    print("\nOverlap with Jack's ARC2 prune25 (shared experts per layer):")
    for row in result["overlap"]:
        print(f"  {row['id']:<28} {row['shared_mean']:6.1f} mean; "
              f"{row['shared_min']}–{row['shared_max']} range; "
              f"Jaccard {row['jaccard_mean']:.3f}")
    print("\n" + result["interpretation"])


if __name__ == "__main__":
    main()
