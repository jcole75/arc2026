#!/usr/bin/env python3
"""Prepare ONE next shard of at most 16 fresh first attempts. Never dispatch or queue it."""
import argparse
import gzip
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.opsd.common import load_panel, output_path, write_json
from scripts.opsd.dataset import trace_files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", required=True); ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--first-traces", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=16); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not 1 <= a.limit <= 16:
        ap.error("Shard limit must be between 1 and 16 outputs")
    manifest, tasks, _ = load_panel(a.panel)
    ids = manifest["bootstrap_ids"] if a.bootstrap else manifest["roles"]["train"] + manifest["roles"]["validation"]
    done = set()
    for p in trace_files(a.first_traces, "*_a1.json.gz").values():
        if p.name.split("_")[0] not in tasks:
            raise ValueError("Existing traces contain a task outside this panel")
        r = json.loads(gzip.open(p, "rt").read())
        done.add((r["task"], r["test_index"]))
    targets = [[t, j] for t in ids for j in range(len(tasks[t]["test"])) if (t, j) not in done][:a.limit]
    if not targets:
        raise SystemExit("No unattempted outputs in this phase")
    write_json(output_path(a.out), targets); print(json.dumps({"targets": len(targets), "out": a.out}))


if __name__ == "__main__":
    main()
