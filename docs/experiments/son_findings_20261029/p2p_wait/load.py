import gzip, json, sys, os, pickle, glob
D = sys.argv[1]
OUT = sys.argv[2]
res = {}
for f in sorted(glob.glob(os.path.join(D, "*.pt.trace.json.gz"))):
    with gzip.open(f, "rt") as fh:
        t = json.load(fh)
    evs = t["traceEvents"] if isinstance(t, dict) else t
    ks = [e for e in evs if e.get("ph") == "X" and e.get("cat") == "kernel"]
    others = {}
    for e in evs:
        if e.get("ph") == "X":
            others[e.get("cat")] = others.get(e.get("cat"), 0) + 1
    name = os.path.basename(f).split(".")[0]
    rows = []
    for e in ks:
        a = e.get("args", {})
        rows.append((float(e["ts"]), float(e["dur"]), e["name"], a.get("stream"), tuple(a.get("grid", [])), tuple(a.get("block", [])), a.get("correlation"), a.get("device"), a.get("graph id"), a.get("graph node id"), a.get("External id")))
    rows.sort()
    res[name] = rows
    print(name, len(ks), others, "streams", sorted(set(r[3] for r in rows)))
    if ks:
        print(" sample args", ks[0].get("args"))
    # user annotations
    anns = [e for e in evs if e.get("ph") == "X" and e.get("cat") in ("gpu_user_annotation", "user_annotation")]
    print(" annotations", len(anns), sorted(set(e["name"] for e in anns))[:20])
    res[name + "__ann"] = [(float(e["ts"]), float(e["dur"]), e["name"], e.get("cat"), e.get("args", {}).get("stream")) for e in anns]
with open(OUT, "wb") as fh:
    pickle.dump(res, fh)
