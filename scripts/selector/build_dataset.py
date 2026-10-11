#!/usr/bin/env python3
"""Build realistic candidate pools; attach gold only after label-free features.

Never pool independent runs or second-guess replay seeds together. The two
disjoint independent baseline panels may be joined as one eval120 scenario.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from score import feature_rows, valid_grid
from collect import protected


CHAIN = "direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008"
H30 = "direct_xhigh_uncapped_a2_modelsampling_gh200_20261006"
E90 = "direct_xhigh_uncapped_a2_eval90_modelsampling_gh200_20261007"


def index_records(run):
    out = {}
    for r in run["records"]:
        if type(r.get("test_index")) is not int:
            raise ValueError("scalar test index required")
        key = r["task"], r["test_index"], r.get("attempt", 1)
        if key in out:
            raise ValueError(f"duplicate record: {key}")
        out[key] = r
    return out


def direct_candidates(run, indexed, task, index, inline_second=False):
    sub = run.get("submission", {}).get(task, [])
    row = sub[index] if index < len(sub) else {}
    candidates = []
    for key in sorted(row, key=lambda k: int(k.split("_")[1])):
        attempt = int(key.split("_")[1])
        r = indexed.get((task, index, attempt))
        source = "direct"
        trace_attempt = attempt
        if r is None and attempt == 2 and inline_second:
            r, source, trace_attempt = indexed.get((task, index, 1)), "followup", 1
        if r is None or not r.get("parsed") or not valid_grid(row[key]):
            continue
        candidates.append({"grid": row[key], "source": source, "rank": attempt, "record": r,
                           "trace_summary": run["traces"].get(f"{task}:{index}:{trace_attempt}", {})})
    return candidates


def build(snapshot, challenges, solutions, include_nvarc=True):
    runs, scenarios = snapshot["runs"], []
    if H30 in runs and E90 in runs:
        htasks = {r["task"] for r in runs[H30]["records"]}
        etasks = {r["task"] for r in runs[E90]["records"]}
        if htasks & etasks:
            raise ValueError("independent panels overlap")
        scenarios.append(("reference_eval120_independent", "independent", [H30, E90], None, sorted(htasks | etasks)))
    for name, run in sorted(runs.items()):
        if name.startswith("second_guess_") or name in (H30, E90):
            continue
        tasks = sorted(challenges) if "eval120" in name else sorted({r["task"] for r in run["records"]})
        scenarios.append((name, "twoanswers" if "twoanswers" in name else "direct", [name], None, tasks))
    for name in sorted(runs):
        if name.startswith("second_guess_"):
            if "chain3_eval120" not in name or CHAIN not in runs:
                raise ValueError(f"follow-up requires explicit first-run binding: {name}")
            scenarios.append((name, "second_guess", [CHAIN], name, sorted(challenges)))
    nv = snapshot.get("nvarc", {}) if include_nvarc else {}
    nvsub = nv.get("submission.json", {})
    kg = {(r["task_id"], r["test_index"]): r for r in nv.get("nvarc_kgmon_admission.json", {}).get("scores", [])}
    pools, source_counts = [], Counter()
    for scenario, family, names, followup, tasks in scenarios:
        by_run = {name: index_records(runs[name]) for name in names}
        sg = {(r["task"], r["test_index"]): r for r in runs[followup]["records"]} if followup else {}
        for task in tasks:
            if task not in challenges or task not in solutions:
                raise ValueError(f"unlabelled task {task}")
            for j, test in enumerate(challenges[task]["test"]):
                candidates = []
                for name in names:
                    candidates.extend(direct_candidates(runs[name], by_run[name], task, j, family == "twoanswers"))
                r = sg.get((task, j))
                if r and valid_grid(r.get("second")) and not r.get("error"):
                    # Older replay records did not save max_tokens; do not invent it.
                    rec = {**r, "parsed": True, "second_guess": True}
                    first = next((c["grid"] for c in candidates if c["source"] == "direct"), None)
                    if first != r.get("first"):
                        raise ValueError("replay first grid disagrees with source submission")
                    candidates.append({"grid": r["second"], "source": "followup", "record": rec})
                nvrow = nvsub.get(task, [])
                if j < len(nvrow):
                    for k in (1, 2):
                        grid = nvrow[j].get(f"attempt_{k}")
                        if not valid_grid(grid) or grid == [[0]]:
                            continue
                        c = {"grid": grid, "source": "nvarc", "rank": k}
                        receipt = kg.get((task, j), {})
                        # Receipt is only for its explicitly bound top1 grid.
                        if receipt.get("baseline_grid") == grid and receipt.get("top1_score") is not None:
                            c["kgmon"] = receipt["top1_score"]
                        candidates.append(c)
                distinct, features = feature_rows(candidates, challenges[task]["train"], test["input"])
                # Gold access starts here, after every inference feature was computed.
                truth = solutions[task][j]
                labels = [int(c["grid"] == truth) for c in distinct]
                if sum(labels) > 1:
                    raise ValueError("candidate deduplication failed")
                source_counts.update(c["source"] for c in candidates)
                pools.append({"task": task, "test_index": j, "scenario": scenario, "family": family,
                              "nvarc_available": j < len(nvrow), "features": features, "labels": labels,
                              "sources": [sorted({m["source"] for m in c["members"]}) for c in distinct]})
    return {"schema": "arc-slot-dataset-v1", "pools": pools, "source_counts": dict(source_counts),
            "excluded": snapshot.get("excluded", {}), "nvarc_tasks": len(nvsub),
            "feature_names": sorted({key for p in pools for r in p["features"] for key in r})}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-nvarc", action="store_true")
    a = ap.parse_args()
    inputs = [protected(p) for p in (a.snapshot, a.challenges, a.solutions)]
    snapshot, ch, sol = (json.loads(p.read_text()) for p in inputs)
    dataset = build(snapshot, ch, sol, not a.no_nvarc)
    dataset["input_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    out = protected(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dataset))
    print(json.dumps({"out": str(out), "pools": len(dataset["pools"]), "tasks": len({p["task"] for p in dataset["pools"]}),
                      "candidates": sum(len(p["labels"]) for p in dataset["pools"]), "features": len(dataset["feature_names"]),
                      "source_counts": dataset["source_counts"]}))


if __name__ == "__main__":
    main()
