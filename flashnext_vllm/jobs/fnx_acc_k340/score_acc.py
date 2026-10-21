#!/usr/bin/env python3
"""Score a downloaded fnx_acc box (attempt-1 exact match per output, like Jack's fnxacc) and write traces.json for
the trace viewer: one row per output with finish, tokens, parsed grid, correctness, near-miss cells, and the trace.

  python jobs/fnx_acc_k340/score_acc.py <download dir> [--solutions <arc2026>/data/arc-agi-2_evaluation_solutions.json]
"""
import argparse
import gzip
import json
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
# Jack's repo data/: the repo this tree sits in as flashnext_vllm/, else $ARC2026_DIR, else Son's checkout
DATA = Path(os.environ.get("ARC2026_DIR") or (_ROOT.parent if (_ROOT.parent / "data").is_dir()
                                              else r"D:\codex-work\arc2026")) / "data"


def cells_wrong(a, b):
    if not a or not b or len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return None
    return sum(p != q for x, y in zip(a, b) for p, q in zip(x, y))


def score_arm(d: Path, sol: dict, ch: dict) -> dict:
    client = d / "client"
    recs = [json.loads(l) for l in (client / "records.jsonl").read_text().splitlines() if l.strip()] \
        if (client / "records.jsonl").exists() else []
    first = {}
    for r in recs:  # attempt 1 per output; a resumed run may log an output twice, keep the last
        if r.get("attempt", 1) == 1 and not r.get("second_guess"):
            first[(r["task"], r["test_index"])] = r
    targets = [tuple(x) for x in json.loads((d / "targets.json").read_text())]
    rows = []
    for t, i in targets:
        r = first.get((t, i))
        want = sol[t][i]
        row = {"task": t, "test_index": i, "ran": bool(r) and not r.get("error"),
               "test_shape": [len(want), len(want[0])], "train_pairs": len(ch[t]["train"])}
        if r and r.get("error"):
            row["error"] = r["error"][:300]
        if row["ran"]:
            grid = r.get("grid")
            usage = r.get("usage") or {}
            wrong = cells_wrong(grid, want)
            row.update(finish=r.get("finish"), completion_tokens=usage.get("completion_tokens"),
                       prompt_tokens=usage.get("prompt_tokens"), seconds=r.get("seconds"), parsed=grid is not None, grid=grid,
                       correct=grid == want, same_shape=wrong is not None, cells_wrong=wrong,
                       chain_step=r.get("chain_step"), reasoning_chars=r.get("reasoning_chars"))
            tr = client / "traces" / f"{t}_{i}_a1.json.gz"
            if tr.exists():
                with gzip.open(tr, "rt", encoding="utf-8") as fh:
                    row["trace"] = {k: v for k, v in json.load(fh).items() if k in ("reasoning", "content", "messages")}
        rows.append(row)
    ran = [r for r in rows if r["ran"]]
    summ = {"outputs": len(rows), "ran": len(ran), "solved": sum(r["correct"] for r in ran),
            "parsed": sum(r["parsed"] for r in ran), "stop": sum(r["finish"] == "stop" for r in ran),
            "length": sum(r["finish"] == "length" for r in ran),
            "near_miss_le5pct": sum(1 for r in ran if r["same_shape"] and not r["correct"]
                                    and r["cells_wrong"] <= 0.05 * r["test_shape"][0] * r["test_shape"][1])}
    try:
        server = json.loads((d / "summary.json").read_text())
        summ["gen_tok_s"] = (server.get("whole_run") or {}).get("gen_tok_s")
        summ["client_seconds"] = server.get("client_seconds")
    except (OSError, ValueError):
        pass
    return {"summary": summ, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("download", type=Path)
    ap.add_argument("--solutions", type=Path, default=DATA / "arc-agi-2_evaluation_solutions.json")
    ap.add_argument("--challenges", type=Path, default=DATA / "arc-agi-2_evaluation_challenges.json")
    a = ap.parse_args()
    sol, ch = json.loads(a.solutions.read_text()), json.loads(a.challenges.read_text())
    out = {}
    for d in sorted(a.download.glob("acc_*")):
        if (d / "targets.json").exists():
            out[d.name[4:]] = score_arm(d, sol, ch)
            s = out[d.name[4:]]["summary"]
            print(f"{d.name}: solved {s['solved']}/{s['outputs']} (ran {s['ran']}), parsed {s['parsed']}, "
                  f"stop {s['stop']} / length {s['length']}, near-miss {s['near_miss_le5pct']}, tok/s {s.get('gen_tok_s')}")
    (a.download / "traces.json").write_text(json.dumps(out) + "\n")
    print(a.download / "traces.json")


if __name__ == "__main__":
    main()
