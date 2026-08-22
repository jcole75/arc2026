#!/usr/bin/env python3
"""Emit provenance-checked matched sources for conjoint-to-RL transfer.

The selector deliberately returns both the matched-control and practical
annealed-conjoint post-TTT checkpoints.  It never chooses the better checkpoint
from query accuracy, preserving a factorial no-RL/RL comparison rather than a
label-informed winner-selection experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


SOURCE_ARMS = (
    "matched_control",
    "input_denoising_lite_annealed_aux",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_config(checkpoint: Path) -> Path:
    candidates = (
        checkpoint.parent / "all_config.yaml",
        checkpoint.parent / "checkpoints" / "all_config.yaml",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"no all_config.yaml beside transfer source checkpoint: {checkpoint}"
    )


def select_sources(summary: dict[str, Any]) -> dict[str, Any]:  # noqa: PLR0912
    """Validate and return both matched post-TTT source descriptions."""

    protocol = summary.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("conjoint summary lacks protocol")
    if protocol.get("suite") != "ARC-1.5 hard100 plus full ARC-AGI-2 evaluation":
        raise ValueError("conjoint summary has the wrong evaluation suite")
    if protocol.get("matched_control") != "matched_control":
        raise ValueError("conjoint summary has the wrong matched control")
    if protocol.get("practical_treatment") != "input_denoising_lite_annealed_aux":
        raise ValueError("conjoint summary has the wrong practical treatment")
    provenance = summary.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("conjoint summary lacks provenance")
    suite = provenance.get("suite", {})
    endpoint = provenance.get("annealed_ttt_endpoint", {})
    if suite.get("query_labels_used_for_ttt") is not False:
        raise ValueError("conjoint TTT provenance does not exclude query labels")
    if endpoint.get("status") != "pass":
        raise ValueError("annealed conjoint TTT endpoint audit did not pass")
    if int(endpoint.get("optimizer_step", -1)) != 6250:
        raise ValueError("annealed conjoint TTT endpoint is not step 6250")

    rows = summary.get("rows")
    if not isinstance(rows, list):
        raise ValueError("conjoint summary rows must be a list")
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        if (
            isinstance(row, dict)
            and row.get("stage") == "post_ttt"
            and int(row.get("airv_views", -1)) == 32
            and row.get("arm") in SOURCE_ARMS
        ):
            arm = str(row["arm"])
            if arm in indexed:
                raise ValueError(f"duplicate AIRV-32 source row: {arm}")
            indexed[arm] = row
    if set(indexed) != set(SOURCE_ARMS):
        raise ValueError("conjoint summary lacks both matched transfer sources")

    selected = []
    checkpoint_identities = set()
    for arm in SOURCE_ARMS:
        row = indexed[arm]
        if int(row.get("step", -1)) != 6250:
            raise ValueError(f"transfer source {arm} is not TTT step 6250")
        checkpoint = Path(str(row.get("checkpoint", ""))).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing transfer source checkpoint: {checkpoint}")
        config_path = _source_config(checkpoint).resolve()
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        input_denoising = bool(config.get("arch", {}).get("input_denoising", False))
        expected = arm != "matched_control"
        if input_denoising is not expected:
            raise ValueError(f"transfer source architecture mismatch: {arm}")
        checkpoint_sha256 = _sha256(checkpoint)
        if checkpoint_sha256 in checkpoint_identities:
            raise ValueError("matched transfer sources have identical checkpoints")
        checkpoint_identities.add(checkpoint_sha256)
        selected.append(
            {
                "arm": arm,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha256,
                "source_config": str(config_path),
                "source_config_sha256": _sha256(config_path),
                "ttt_step": 6250,
                "input_denoising_architecture": input_denoising,
                "arc15_hard100": row.get("arc15_hard100"),
                "arc2_full120": row.get("arc2_full120"),
                "cell_accuracy": row.get("cell_accuracy"),
            }
        )
    return {
        "schema_version": 1,
        "design": "two-source matched factorial: pretraining arm x identical RL",
        "sources": selected,
        "source_selection_uses_query_labels": False,
        "query_metrics_retained_for_no_rl_baseline_only": True,
        "winner_selected_before_rl": False,
        "required_comparison": (
            "within-source RL-minus-no-RL deltas, then interaction-of-deltas; "
            "do not compare only the two final RL checkpoints"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = select_sources(
        json.loads(args.summary.read_text(encoding="utf-8"))
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
