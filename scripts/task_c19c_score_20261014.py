#!/usr/bin/env python3
"""Host-only C19c scoring: actual API returns, censored coverage, all GPU samples.

Do not upload this script or its outputs to the serving machine.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import task_c19b_score_20261014 as prior


def audit(records, submission, solutions, targets, references):
    identities = {(str(t), int(j)) for t, j, *rest in targets}
    if len(identities) != len(targets):
        raise ValueError("duplicate panel identities")
    outcomes, _ = prior.old.outcome(records, submission, solutions)
    outcomes = [r for r in outcomes if (r["task"], r["test_index"]) in identities]
    if len(outcomes) != len(targets):
        raise ValueError("solutions do not cover the frozen panel")
    first = {(r.get("task"), r.get("test_index")): r for r in records
             if isinstance(r.get("test_index"), int) and r.get("attempt") == 1
             and not r.get("skipped")}
    first_rows=[r for r in records if isinstance(r.get('test_index'),int)
                and r.get('attempt')==1 and not r.get('skipped')]
    if len(first)!=len(first_rows):
        raise ValueError('duplicate first-answer records')
    returned = set()
    errors = []
    for identity in identities:
        record = first.get(identity, {})
        usage = record.get("usage") or {}
        if record.get("error"):
            errors.append(identity)
        elif isinstance(usage.get("completion_tokens"), (int, float)):
            returned.add(identity)
    for row in outcomes:
        # Covered comparisons require a real API return, not just an error row.
        row["first_record"] = (row["task"], row["test_index"]) in returned
    covered = [first[i] for i in returned]
    lengths = [(r["usage"] or {})["completion_tokens"] for r in covered]
    exact = sum(r["top1"] for r in outcomes)
    pairs = {}
    for name, reference in references.items():
        indexed = {(r["task"], r["test_index"]): r for r in reference["outcomes"]}
        if not identities.issubset(indexed):
            raise ValueError("reference does not cover the frozen panel")
        pairs[name] = dict(reference_full_exact=sum(indexed[i]["top1"] for i in identities),
                           reference_covered_exact=sum(indexed[i]["top1"] for i in returned),
                           covered=prior.old.paired(outcomes, reference["outcomes"], covered=True))
    return dict(panel_outputs=len(targets), api_returned=len(returned),
                censored_outputs=len(targets)-len(returned), error_records=len(errors),
                exact=exact, complete_panel=len(returned)==len(targets),
                full_panel_exact_bounds=[exact, exact+len(targets)-len(returned)],
                covered_accuracy=exact/len(returned) if returned else None,
                completion_tokens=sum(lengths),
                median_completion_tokens=statistics.median(lengths) if lengths else None,
                cap_hits=sum(x >= prior.old.CAP for x in lengths),
                parse_failures=sum(not r.get("parsed") for r in covered),
                over_cap_returns=sum(x > prior.old.CAP for x in lengths),
                requested_cap_counts={str(cap):sum(r.get('max_tokens')==cap for r in covered)
                                      for cap in sorted({r.get('max_tokens') for r in covered
                                                         if isinstance(r.get('max_tokens'),int)})},
                finish_counts={s:sum(r.get("finish")==s for r in covered) for s in ("stop", "length")},
                paired=pairs, outcomes=outcomes,
                note="Covered accuracy is completion-selected; it is not a full dev40 accuracy estimate.")


def analyze(root):
    result = prior.analyze(root)
    references = json.loads((root/"evidence/frozen_reference_scores.json").read_text())["references"]
    solutions = json.loads((prior.old.BASE/"data/arc-agi-2_evaluation_solutions.json").read_text())
    targets = json.loads((root/"inputs/dev40_targets_20261013.json").read_text())
    result['provenance']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
        root/'inputs/dev40_targets_20261013.json',root/'inputs/eval120_challenges.json',
        root/'inputs/direct_arm.py',root/'evidence/frozen_reference_scores.json',
        prior.old.BASE/'data/arc-agi-2_evaluation_solutions.json')}
    for directory in sorted((root/"evidence/remote/runs").glob("*")):
        if not directory.is_dir():
            continue
        run = result["runs"][directory.name]
        run['records_sha256']={str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in directory.rglob('records.jsonl')}
        fits = [prior.fit(p.parent) for p in directory.rglob("metrics.jsonl")]
        gpu = {}
        for fit in fits:
            for index, row in fit["gpu"].items():
                if row["peak_used_mib"] > gpu.get(index, {}).get("peak_used_mib", -1):
                    gpu[index] = row
        run["all_sampled_gpu_peaks"] = gpu
        if "dev40" in directory.name:
            work = directory/"workload"
            records = prior.rows(work/"records.jsonl")
            submission = json.loads((work/"submission.json").read_text()) if (work/"submission.json").exists() else {}
            run["completion_audit"] = audit(records, submission, solutions, targets, references)
    prior.old.save(root/"scores/c19c_summary.json", result)
    print(json.dumps({"summary":str(root/"scores/c19c_summary.json")}))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    analyze(parser.parse_args().root)
