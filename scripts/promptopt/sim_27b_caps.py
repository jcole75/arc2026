#!/usr/bin/env python3
"""Offline token/solve simulation of the 27B production pipeline (chain + second guess) under caps and gates, from saved
runs: the chain3 eval120 attempt-1 run (records + traces) and the second-guess replays of its conversations.
A cap C on a turn is exact for that turn: a turn that generated more than C tokens would have been cut at C with no
answer (cost C, wrong); a turn within C is unchanged. Turn interactions are approximated: a capped first input also
loses its second guess, and later chain inputs are kept as they were.
usage: sim_27b_caps.py CHAIN_RUN_DIR SG_REPLAY_DIR [SG_REPLAY_DIR ...]
"""
import glob, gzip, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from direct_arm import parse_grid  # noqa: E402

SOL = json.load(open(os.path.join(ROOT, "data/arc-agi-2_evaluation_solutions.json")))
run, sg_dirs = sys.argv[1], sys.argv[2:]
A = {}  # (task, idx) -> (attempt-1 tokens, attempt-1 correct)
for r in map(json.loads, open(os.path.join(run, "records.jsonl"))):
    if r.get("usage"):
        A[(r["task"], r["test_index"])] = [r["usage"]["completion_tokens"], False]
for p in glob.glob(os.path.join(run, "traces", "*_a1.json.gz")):
    t = json.load(gzip.open(p, "rt"))
    k = (t["task"], t["test_index"])
    if k in A:
        A[k][1] = parse_grid(t.get("content") or "") == SOL[k[0]][k[1]]
N = sum(len(v) for v in SOL.values() if True) if False else 172  # eval120 outputs (errored outputs count as wrong)


def sg_load(d):
    S = {}
    for r in map(json.loads, open(os.path.join(d, "records.jsonl"))):
        if r.get("usage"):
            S[(r["task"], r["test_index"])] = (r["usage"]["completion_tokens"],
                                              r.get("second") == SOL[r["task"]][r["test_index"]] and r.get("second") is not None)
    return S


SGS = [sg_load(d) for d in sg_dirs]


def sim(cap1, sg_cap, sg_gate=None):
    """cap1: attempt-1 cap per output; sg_cap: second-guess cap (0 = no second guess); sg_gate(first_tokens) -> ask?"""
    res = []
    for S in SGS:
        sol = tok = 0
        for k, (t1, ok1) in A.items():
            capped = t1 > cap1
            tok += min(t1, cap1)
            ok = ok1 and not capped
            if sg_cap and not capped and not ok1 and k in S and (sg_gate is None or sg_gate(t1)):
                t2, ok2 = S[k]
                tok += min(t2, sg_cap)
                ok = ok2 and t2 <= sg_cap
            elif sg_cap and not capped and ok1 and k in S and (sg_gate is None or sg_gate(t1)):
                tok += min(S[k][0], sg_cap)  # the second guess is also asked when the first answer is right
            sol += ok
        res.append((sol, tok))
    return res


base = sim(10 ** 9, 16384)
bt = sum(t for _, t in base) / len(base)
print(f"outputs with records: {len(A)}; attempt-1 solves {sum(ok for _, ok in A.values())}, "
      f"tokens {sum(t for t, _ in A.values()):,}; second-guess replays: {len(SGS)}")
print(f"{'configuration':58s}" + "".join(f"{'sg seed ' + str(i):>22s}" for i in range(len(SGS))) + f"{'tokens vs prod':>16s}")


def show(name, r):
    mt = sum(t for _, t in r) / len(r)
    print(f"{name:58s}" + "".join(f"{s:6d} solves {t / 1e6:6.2f}M" for s, t in r) + f"{mt / bt - 1:+16.1%}")


show("production: uncapped attempt 1 + second guess 16k", base)
show("no second guess", sim(10 ** 9, 0))
for sgc in (8192, 4096):
    show(f"second guess capped at {sgc // 1024}k", sim(10 ** 9, sgc))
for c in (163840, 131072, 98304, 81920, 65536):
    show(f"attempt-1 cap {c // 1024}k + second guess 16k", sim(c, 16384))
    show(f"attempt-1 cap {c // 1024}k + second guess 8k", sim(c, 8192))
for g in (32768, 49152, 65536):
    show(f"second guess only when first turn <= {g // 1024}k", sim(10 ** 9, 16384, lambda t, g=g: t <= g))
    show(f"attempt-1 cap 96k + SG 8k only when first <= {g // 1024}k", sim(98304, 8192, lambda t, g=g: t <= g))
