"""eval120 (all 120 public eval tasks, 172 outputs) version of score_harness, plus answered / no-grid / capped counts
and a first-pass comparison on the outputs both arms reached.   python -I score_e120.py A=DIR B=DIR"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_harness as sh
sol = json.loads(sh.SOL.read_text())
tasks = sorted(sol)
arms = {}
for a in sys.argv[1:]:
    n, d = a.split("=", 1)
    recs, sub = sh.load(d)
    row, right, f1 = sh.score(n, recs, sub, sol, tasks)
    outs = [(t, j) for t in tasks for j in range(len(sol[t]))]
    def has_grid(k):
        e = (sub.get(k[0]) or [{}] * 9)[k[1]] if k[0] in sub and k[1] < len(sub[k[0]]) else {}
        return any(isinstance(e.get(x), list) and e.get(x) and e.get(x) != [[0]] for x in ("attempt_1", "attempt_2"))
    fp = sh.first_pass(recs)
    row.update(answered=sum(map(has_grid, outs)),
               fp_no_grid=sum(r.get("grid") is None and r.get("finish") == "stop" for r in fp.values()),
               fp_capped=sum(r.get("finish") == "length" for r in fp.values()),
               tail=sum(1 for r in recs if r.get("tail")), second_guess=sum(1 for r in recs if r.get("second_guess")),
               tail_right_new=0)
    arms[n] = (fp, right, row)
    print(json.dumps(row))
names = list(arms)
if len(names) == 2:
    (fa, ra, _), (fb, rb, _) = arms[names[0]], arms[names[1]]
    common = set(fa) & set(fb)
    ok = lambda f, k: f[k].get("grid") == sol[k[0]][k[1]]
    print(json.dumps({"common_first_pass": len(common), names[0]: sum(ok(fa, k) for k in common),
                      names[1]: sum(ok(fb, k) for k in common),
                      "only_" + names[0]: sum(ok(fa, k) and not ok(fb, k) for k in common),
                      "only_" + names[1]: sum(ok(fb, k) and not ok(fa, k) for k in common),
                      "pass2_either": sum(ra[k] or rb[k] for k in ra)}))
