"""Pool AIRV votes across independent runs and score top-2 exact outputs.

Each run is a cohort_fast_inference.py label. Votes for the same predicted grid (matched by
prediction hash) are summed after normalizing each run's votes per query to sum to 1, so a
run with more views does not dominate. Ties break on the best mean confidence.

usage: pool_votes.py LABEL[+LABEL...] [LABEL[+LABEL...] ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

W = Path("/media/jcole75/8T/arc2026-runs/wsp_weight_space_20261103/cohort_inference")


def load(label):
    queries = {}
    for f in sorted((W / label).glob("cohort_*/step_0/evaluators/ARC/candidate_diagnostics.json")):
        for q in json.load(open(f))["queries"]:
            queries[(q["task_name"].split("::")[-1], q["query_index"])] = q
    return queries


def pooled(labels):
    runs = [load(label) for label in labels]
    keys = set().union(*runs)
    top1 = top2 = covered = 0
    for key in keys:
        votes, score, correct = defaultdict(float), defaultdict(float), {}
        for run in runs:
            q = run.get(key)
            if not q:
                continue
            total = sum(c["vote_count"] for c in q["ranked_candidates"])
            for c in q["ranked_candidates"]:
                h = c["prediction_hash"]
                votes[h] += c["vote_count"] / total
                score[h] = max(score[h], c["mean_score"])
                correct[h] = c["is_correct"]
        ranked = sorted(votes, key=lambda h: (votes[h], score[h]), reverse=True)
        top1 += bool(ranked) and correct[ranked[0]]
        top2 += any(correct[h] for h in ranked[:2])
        covered += any(correct.values())
    return {"queries": len(keys), "top1": top1, "top2": top2, "covered": covered}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(f"{arg:70s}", pooled(arg.split("+")))
