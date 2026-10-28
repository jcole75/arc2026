"""check.py TASK SOLUTION.py [TEST_INDEX]: run transform(grid) from SOLUTION.py on every demonstration of TASK
(tasks/TASK.json next to this file); print PASS/FAIL with wrong cells, then transform(test input)."""
import json, sys, os, signal, io, contextlib, traceback
here = os.path.dirname(os.path.abspath(__file__))
task = json.load(open(os.path.join(here, "tasks", sys.argv[1] + ".json")))
k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ns = {"__name__": "sol"}
signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("over 10 s")))
try:
    exec(compile(open(sys.argv[2]).read(), sys.argv[2], "exec"), ns)
except BaseException:
    print("error loading solution:\n" + traceback.format_exc(limit=3)[-1500:]); sys.exit(0)
fn = ns.get("transform")
if not callable(fn):
    print("transform(grid) is not defined"); sys.exit(0)
def run(g):
    signal.alarm(10)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = fn([r[:] for r in g])
    finally:
        signal.alarm(0)
    if hasattr(out, "tolist"): out = out.tolist()
    return [list(map(int, r)) for r in out]
def diff(got, exp):
    if len(got) != len(exp) or len(got[0]) != len(exp[0]):
        return f"shape {len(got)}x{len(got[0])}, expected {len(exp)}x{len(exp[0])}"
    bad = [(r, c, got[r][c], exp[r][c]) for r in range(len(exp)) for c in range(len(exp[0])) if got[r][c] != exp[r][c]]
    return f"{len(bad)} of {len(exp)*len(exp[0])} cells wrong: " + ", ".join(f"({r},{c}) got {g} want {e}" for r, c, g, e in bad[:12]) + (" ..." if len(bad) > 12 else "")
npass = 0
for i, p in enumerate(task["train"]):
    try:
        got = run(p["input"])
        ok = got == p["output"]
        npass += ok
        print(f"Example {i}: " + ("PASS" if ok else "FAIL - " + diff(got, p["output"])))
    except BaseException as e:
        print(f"Example {i}: FAIL - {type(e).__name__}: {str(e)[:200]}")
print(f"{npass}/{len(task['train'])} demonstrations pass")
try:
    print(f"transform(test input {k}) =", json.dumps(run(task["test"][k]["input"])))
except BaseException as e:
    print(f"transform(test input {k}) raised {type(e).__name__}: {str(e)[:200]}")
