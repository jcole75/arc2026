"""Output-weighted Kaggle-metric scorer for a lean_solver run directory."""

import json
import sys
from pathlib import Path

run, solutions = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
sub = json.loads((run / "submission.json").read_text())
recs = {json.loads(l)["task_id"]: json.loads(l) for l in (run / "tasks.jsonl").read_text().splitlines()}
top1 = top2 = total = verified = verified_right = 0
macro = 0.0  # Kaggle ARC metric: each task worth 1, split evenly over its test outputs
for tid, sols in solutions.items():
    if tid not in sub:
        continue
    for j, sol in enumerate(sols):
        total += 1
        a = sub[tid][j]
        top1 += a["attempt_1"] == sol
        hit = sol in (a["attempt_1"], a["attempt_2"])
        top2 += hit
        macro += hit / len(sols)
        atts = recs.get(tid, {}).get("attempts", [[]] * len(sols))[j]
        if atts:
            verified += 1
            verified_right += any(x["grid"] == sol for x in atts)
summary = json.loads((run / "summary.json").read_text())
hours = summary["wall_seconds"] / 3600
print(json.dumps({"tasks": len([t for t in solutions if t in sub]), "task_macro_top2": round(macro, 3),
                  "task_macro_pct": round(100 * macro / max(1, len([t for t in solutions if t in sub])), 2),
                  "outputs": total, "top1": top1, "top2": top2, "verified_outputs": verified,
                  "verified_correct": verified_right, "wall_seconds": summary["wall_seconds"],
                  "top2_per_hour": round(top2 / hours, 2) if hours else None,
                  "prompt_tokens": summary["prompt_tokens"],
                  "completion_tokens": summary["completion_tokens"]}, indent=1))
