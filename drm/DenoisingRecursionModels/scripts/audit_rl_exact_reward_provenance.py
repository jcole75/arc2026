#!/usr/bin/env python3
"""Inventory recorded exact-reward semantics across DRM RL run metadata."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STRICT = "target_content_match_and_bounding_box_match_and_zero_outside_color_emissions"
DECODED = "evaluator_maximum_color_rectangle_at_augmented_output_origin"
CONTENT_ONLY = "historical_target_content_match_ignoring_padded_canvas"


def _classify(metadata: dict[str, Any]) -> str:
    mode = metadata.get("exact_reward_mode")
    semantics = metadata.get("exact_reward_semantics")
    if mode is None and semantics is None:
        return "unrecorded"
    expected = {
        "decoded": DECODED,
        "strict": STRICT,
        "content_only": CONTENT_ONLY,
    }.get(mode)
    if expected is None or semantics != expected:
        raise ValueError("inconsistent exact-reward mode and semantics")
    return str(mode)


def audit_rl_exact_reward_provenance(root: Path) -> dict[str, Any]:
    rows = []
    for path in sorted(root.rglob("rl_run.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        stat = path.stat()
        rows.append(
            {
                "path": str(path),
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
                "classification": _classify(metadata),
                "algorithm": metadata.get("algorithm"),
                "token_objective": metadata.get("token_objective"),
                "exact_reward_mode": metadata.get("exact_reward_mode"),
                "exact_reward_semantics": metadata.get("exact_reward_semantics"),
            }
        )
    counts = Counter(row["classification"] for row in rows)
    return {
        "schema_version": 1,
        "root": str(root),
        "metadata_files": len(rows),
        "classification_counts": dict(sorted(counts.items())),
        "interpretation": (
            "unrecorded means the metadata cannot prove which exact verifier "
            "was used; only decoded is evaluator-faithful, while strict is a "
            "stronger zero-outside-canvas diagnostic"
        ),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit_rl_exact_reward_provenance(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
