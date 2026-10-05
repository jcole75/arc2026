#!/usr/bin/env python3
"""Paired comparison of a 1-attempt direct run against a reference run on the same finished outputs.
usage: paired_vs_ref.py <run_dir> <ref_run_dir>   (each with submission.json + records.jsonl)"""
import json
import sys

SOL = "/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
sol = json.load(open(SOL))
run, ref = sys.argv[1], sys.argv[2]
sub = json.load(open(f"{run}/submission.json")); rsub = json.load(open(f"{ref}/submission.json"))
done = {(r["task"], r["test_index"]) for r in map(json.loads, open(f"{run}/records.jsonl")) if r.get("attempt") == 1}
both = run_only = ref_only = 0
for t, j in sorted(done):
    a = sub.get(t, [{}] * 9)[j].get("attempt_1") == sol[t][j]
    b = rsub.get(t, [{}] * 9)[j].get("attempt_1") == sol[t][j]
    both += a and b; run_only += a and not b; ref_only += b and not a
print(f"{len(done)} outputs finished | run top-1 {both + run_only} | ref top-1 {both + ref_only} | both {both}, "
      f"run only {run_only}, ref only {ref_only}")
