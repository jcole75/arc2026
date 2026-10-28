"""score.py HX ARM [ARM2 ...]: per-output solved table. Out files: HX/out/ARM/T##_k_p#.json with "grid" (and optional "first_grid")."""
import json, sys, glob, os, re, collections
R = "/home/jcole75/arc2026/"
sol = json.load(open(R + "data/arc-agi-2_evaluation_solutions.json"))
idmap = json.load(open(os.path.join(os.path.dirname(__file__), "idmap.json")))
def load(hx, arm, key="grid"):
    res = collections.defaultdict(dict)
    for f in glob.glob(f"{hx}/out/{arm}/T*_*_p*.json"):
        T, k, p = re.match(r"(T\d+)_(\d+)_p(\d+)\.json", os.path.basename(f)).groups()
        try: j = json.load(open(f))
        except Exception: j = {}
        g = j.get(key)
        res[(T, int(k))][int(p)] = g == sol[idmap[T]][int(k)]
    return res
if __name__ == "__main__":
    hx, arms = sys.argv[1], sys.argv[2:]
    for a in arms:
        key = "grid"
        if ":" in a: a, key = a.split(":")
        r = load(hx, a, key)
        n = len(r); a1 = sum(v.get(1, False) for v in r.values()); s2 = sum(v.get(1, False) or v.get(2, False) for v in r.values())
        print(f"{a}:{key} outputs={n} attempt1={a1} solved(a1|a2)={s2} passes={sorted({p for v in r.values() for p in v})}")
