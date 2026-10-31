"""Merge screened RL pool candidates into the files fn_rl reads (2026-10-30): pool_<tag>.json, synth_pool_<tag>_{challenges,solutions}.json,
base_rates_<tag>.json.  Keeps the whole old pool (eval + synth: a strict superset of what the other lines train on); adds screened
outputs with 0 < p < 1, deduped by output id, at most --max-per-family NEW outputs per family (ranked by p(1-p)).  Family: the Forge/synth
name without its instance suffix (syn_<family>_<hex12>, syn_<family>_<family>-sN-NNNNNN); an ARC task id is its own family.

  python3 build_pool.py --staged STAGED --tag nvarc --new-challenges C.json [..] --new-solutions S.json [..] --new-base B.json [..]
"""
import argparse
import collections
import json
import re
import time
from pathlib import Path


def family(t: str) -> str:
    m = re.match(r"^syn_(.+?)_\1-s\d+-\d+$", t)   # old synth tier sets: syn_marble_maze_marble_maze-s2-000502
    if m:
        return m.group(1)
    m = re.match(r"^syn_(.+)_[0-9a-f]{8,}$", t)   # Concept Forge: syn_analogy_miniature_transform_00fa953c9232
    if m:
        return m.group(1)
    m = re.match(r"^(nv2_.+)_\d+$", t)   # NVARC v2: nv2_<source>_<puzzle>_<instance> -> one family per source puzzle
    if m:
        return m.group(1)
    return t


def source(t: str) -> str:
    if re.match(r"^syn_.+-s\d+-\d+$", t):
        return "old_synth"
    if t.startswith("syn_"):
        return "forge"
    if t.startswith("nv2_"):
        return "nvarc"
    if re.fullmatch(r"[0-9a-f]{8}", t):
        return "arc2"
    return "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--staged", type=Path, required=True, help="dir with pool.json, synth_pool_20261025_*.json, base_rates.json, eval challenges")
    p.add_argument("--tag", default="nvarc")
    p.add_argument("--new-challenges", type=Path, nargs="+", required=True)
    p.add_argument("--new-solutions", type=Path, nargs="+", required=True)
    p.add_argument("--new-base", type=Path, nargs="+", required=True, help="base_rates-format files (only 0 < p < 1 entries are used)")
    p.add_argument("--max-per-family", type=int, default=3)
    p.add_argument("--exclusions", type=Path, default=None,
                   help='{"task_ids": [...], "family_prefix_exclude": [...]} (Codex review 10-30): new tasks to drop, by id or family substring')
    p.add_argument("--nv15-per-family", type=int, default=2, help="nv2_arc_one_point_five_*: at most this many new outputs per source puzzle")
    p.add_argument("--nv15-total", type=int, default=10, help="nv2_arc_one_point_five_*: at most this many new outputs in all")
    p.add_argument("--out", type=Path, default=None, help="output dir (default --staged)")
    a = p.parse_args()
    S, out = a.staged, a.out or a.staged
    pool = json.loads((S / "pool.json").read_text())
    old_ch = json.loads((S / "synth_pool_20261025_challenges.json").read_text())
    old_sol = json.loads((S / "synth_pool_20261025_solutions.json").read_text())
    base = json.loads((S / "base_rates.json").read_text())
    ev = set(json.loads((S / "arc-agi-2_evaluation_challenges.json").read_text()))
    hold = set(json.loads((S / "holdout.json").read_text())["task_ids"]) | set(pool.get("heldout_tasks") or [])
    CH, SOL = dict(old_ch), dict(old_sol)
    for f in a.new_challenges:
        CH.update(json.loads(f.read_text()))
    for f in a.new_solutions:
        SOL.update(json.loads(f.read_text()))
    new = {}
    for f in a.new_base:
        for o, b in json.loads(f.read_text()).items():
            if 0 < b["p"] < 1:
                new[o] = b
    # candidates: old pool outputs (eval ones always kept) + new in-band outputs; a duplicate output keeps the old entry
    cand = {}
    for o in pool["outputs"]:
        cand[o] = base.get(o)
    for o, b in new.items():
        cand.setdefault(o, b)
    bad = sorted({o.rpartition(":")[0] for o in cand if o.rpartition(":")[0] in hold})
    if bad:
        raise SystemExit(f"refusing: holdout tasks in the pool, e.g. {bad[:3]}")
    clash = sorted({o.rpartition(":")[0] for o in new if o.rpartition(":")[0] in ev})
    if clash:
        raise SystemExit(f"refusing: screened outputs reuse eval task ids, e.g. {clash[:3]}")
    missing = sorted(o for o in cand if o.rpartition(":")[0] not in ev and (o.rpartition(":")[0] not in CH or o.rpartition(":")[0] not in SOL))
    if missing:
        raise SystemExit(f"{len(missing)} outputs have no challenge/solution, e.g. {missing[:3]}")
    if a.exclusions is None and (Path(__file__).parent / "exclusions.json").exists():   # the running q100 passes no flag
        a.exclusions = Path(__file__).parent / "exclusions.json"
    ex = json.loads(a.exclusions.read_text()) if a.exclusions else {}
    ex_ids, ex_fam = set(ex.get("task_ids", [])), list(ex.get("family_prefix_exclude", []))
    n_ex = 0
    for o in list(cand):
        t = o.rpartition(":")[0]
        if o not in pool["outputs"] and (t in ex_ids or any(f in family(t) for f in ex_fam)):
            del cand[o]
            n_ex += 1
    old = set(pool["outputs"])
    keep, by_fam = sorted(old), collections.defaultdict(list)   # the old pool is exempt from the family cap (coordinator 10-30)
    for o in cand:
        if o not in old:
            by_fam[family(o.rpartition(":")[0])].append(o)
    dropped = 0
    info = lambda o: cand[o]["p"] * (1 - cand[o]["p"]) if cand[o] else 0.0  # noqa: E731
    nv15 = []
    for fam, os_ in by_fam.items():
        os_.sort(key=lambda o: (-info(o), o))
        cap = a.nv15_per_family if fam.startswith("nv2_arc_one_point_five") else a.max_per_family
        (nv15 if fam.startswith("nv2_arc_one_point_five") else keep).extend(os_[:cap])
        dropped += max(0, len(os_) - cap)
    nv15.sort(key=lambda o: (-info(o), o))   # repeated mechanisms (Codex: 9 ids, 3 rules): a total cap on top of the per-puzzle one
    keep += nv15[: a.nv15_total]
    dropped += max(0, len(nv15) - a.nv15_total)
    keep = sorted(set(keep))
    tasks = sorted({o.rpartition(":")[0] for o in keep if o.rpartition(":")[0] not in ev})
    xch = {t: CH[t] for t in tasks}
    xsol = {t: SOL[t] for t in tasks}
    nb = dict(base)
    for o in keep:
        if o in new and o not in base:
            nb[o] = new[o]
    np_ = dict(pool)
    np_.update(outputs=keep, updated=time.strftime("%Y-%m-%d %H:%M"), extended={
        "rule": f"old pool (all) + screened outputs with 0 < p < 1 (keep192 RL step-40 stack, T 0.6), <= {a.max_per_family} new per family",
        "new_base_files": [str(f) for f in a.new_base]})
    (out / f"pool_{a.tag}.json").write_text(json.dumps(np_, indent=1) + "\n")
    (out / f"synth_pool_{a.tag}_challenges.json").write_text(json.dumps(xch) + "\n")
    (out / f"synth_pool_{a.tag}_solutions.json").write_text(json.dumps(xsol) + "\n")
    (out / f"base_rates_{a.tag}.json").write_text(json.dumps(nb, indent=0) + "\n")
    src = collections.Counter(source(o.rpartition(":")[0]) if o.rpartition(":")[0] not in ev else "eval" for o in keep)
    newsrc = collections.Counter(source(o.rpartition(":")[0]) for o in new)
    print(json.dumps({"pool_outputs": len(keep), "by_source": dict(src), "new_in_band": len(new), "new_in_band_by_source": dict(newsrc),
                      "dropped_by_family_cap": dropped, "excluded": n_ex, "families": len(by_fam), "extra_tasks": len(tasks),
                      "weighted_drawable": sum(1 for o in keep if o in nb and 0 < nb[o]["p"] < 1)}))


if __name__ == "__main__":
    main()
