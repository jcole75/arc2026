#!/usr/bin/env python3
"""Gate an unverified dOPSD diagnostic on full-suite verified-dOPSD evidence.

The unverified objective imitates future states even when the sampled support
trajectory is not exactly correct.  That can provide much denser credit, but it
can also reinforce a model's own mistakes.  This gate therefore requires the
otherwise identical exact-verifier objective to be noninferior at pass@2 and
strictly better on at least one prespecified secondary metric.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping


CONTROL_ARM = "no_rl_noaux_control"
VERIFIED_ARM = "dopsd_symmetric_jsd_step125"
SECONDARY_KEYS = ("pass@1", "pass@5", "pass@10", "pass@32", "cell_accuracy")


def select_unverified_dopsd_gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    protocol = summary.get("protocol")
    if summary.get("status") != "complete" or not isinstance(protocol, Mapping):
        raise ValueError("full-suite dOPSD summary is not complete")
    if protocol.get("suite") != "ARC-1.5 hard100 plus ARC-2 full120":
        raise ValueError("gate requires the prespecified full ARC evaluation suite")
    if protocol.get("full_suite_query_label_selection") is not False:
        raise ValueError("full-suite arm selection provenance is not label-free")

    rows = summary.get("rows")
    if not isinstance(rows, list):
        raise ValueError("full-suite dOPSD summary rows are missing")
    by_arm: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("arm"), str):
            if row["arm"] in by_arm:
                raise ValueError(f"duplicate full-suite row: {row['arm']}")
            by_arm[row["arm"]] = row
    try:
        control = by_arm[CONTROL_ARM]
        verified = by_arm[VERIFIED_ARM]
    except KeyError as exc:
        raise ValueError(f"missing required full-suite arm: {exc.args[0]}") from exc

    keys = ("pass@2", *SECONDARY_KEYS)
    for name, row in (("control", control), ("verified", verified)):
        for key in keys:
            try:
                value = float(row[key])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{name} has invalid {key}") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} has nonfinite {key}")

    deltas = {key: float(verified[key]) - float(control[key]) for key in keys}
    pass2_noninferior = deltas["pass@2"] >= 0.0
    secondary_gain = any(deltas[key] > 0.0 for key in SECONDARY_KEYS)
    run = pass2_noninferior and secondary_gain
    return {
        "schema_version": 1,
        "decision": "run" if run else "skip",
        "run_unverified_dopsd": run,
        "criterion": (
            "verified symmetric-JSD dOPSD is noninferior to the matched no-RL "
            "control at combined pass@2 and strictly improves at least one of "
            "pass@1, pass@5, pass@10, pass@32, or cell accuracy"
        ),
        "control_arm": CONTROL_ARM,
        "verified_arm": VERIFIED_ARM,
        "deltas": deltas,
        "risk": (
            "diagnostic only: removing the exact verifier may densify credit but "
            "can self-reinforce incorrect future states"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = select_unverified_dopsd_gate(
        json.loads(args.full_summary.read_text(encoding="utf-8"))
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
