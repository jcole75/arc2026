#!/usr/bin/env python3
"""Materialize a matched rebuilt-NVARC-v2-only DRM arm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_concept_forge_data_experiment import (  # noqa: E402
    _build_dataset,
    _sample_nvarc,
    _sha256,
)
from scripts.build_forge_mega_mix_followup import (  # noqa: E402
    _canonical_hash,
    _coarse_signature,
    _load_holdout,
)


def _audit(rows: list[tuple[str, dict[str, Any], str]], holdout: dict[tuple[Any, ...], set[str]], concept_root: Path) -> dict[str, Any]:
    coarse = 0
    overlaps: list[str] = []
    for task_id, task, _source in rows:
        signature = _coarse_signature(task)
        if signature not in holdout:
            continue
        coarse += 1
        if _canonical_hash(task_id, task, concept_root) in holdout[signature]:
            overlaps.append(task_id)
    return {"tasks": len(rows), "coarse_candidates": coarse, "canonical_overlap_count": len(overlaps), "canonical_overlaps": overlaps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvarc-jsonl-gz", type=Path, required=True)
    parser.add_argument("--holdout-challenges", type=Path, required=True)
    parser.add_argument("--holdout-solutions", type=Path, required=True)
    parser.add_argument("--concept-code-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--support-pairs", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)
    selected = _sample_nvarc(args.nvarc_jsonl_gz.resolve(), {"nvarc_v2": args.support_pairs}, args.seed)["nvarc_v2"]
    holdout, fingerprint = _load_holdout(args.holdout_challenges.resolve(), args.holdout_solutions.resolve(), args.concept_code_root.resolve())
    audit = _audit(selected, holdout, args.concept_code_root.resolve())
    arm = output / "nvarc_v2"
    stats = _build_dataset(arm, selected, "nvarc_v2", args.seed)
    probe = _build_dataset(output / "nvarc_v2_probe", selected[:64], "nvarc_v2", args.seed)
    manifest = {"format_version": 1, "status": "complete", "seed": args.seed, "requested_support_pairs": args.support_pairs, "source_policy": "rebuilt_v2_balanced nvarc_training; variation_index=0; distinct sources", "source": {"path": str(args.nvarc_jsonl_gz.resolve()), "sha256": _sha256(args.nvarc_jsonl_gz.resolve())}, "holdout_audit": {**audit, "canonical_fingerprint_algorithm": fingerprint}, "arms": {"nvarc_v2": {"path": str(arm), **stats, "probe": probe}}}
    (output / "experiment_dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "holdout30_overlap_audit.json").write_text(json.dumps({"arms": {"nvarc_v2": audit}}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
