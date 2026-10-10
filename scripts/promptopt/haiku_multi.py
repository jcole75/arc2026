#!/usr/bin/env python3
"""Haiku multi-test-input check: production chain (base prompt for test 0, then one 'apply it to this new input' turn per
further input, same conversation) vs one joint prompt for all inputs. Then a pipeline estimate over the whole task set:
production = base first turns + chain turns + one second guess per output (mean measured second-guess cost);
candidate = `efficient` first turns on single-input tasks + the joint prompt on multi-input tasks, no second guess.
usage: haiku_multi.py --dir HAIKU2_DIR --turns tokens_turns.json (from haiku_tokens.py)
       [--chain chainbase55] [--joint jointeff55] [--base base55] [--single efficient55] [--sg-replies base55_sg]
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as DA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True); ap.add_argument("--turns", required=True)
ap.add_argument("--chain", default="chainbase55"); ap.add_argument("--joint", default="jointeff55")
ap.add_argument("--base", default="base55"); ap.add_argument("--single", default="efficient55")
ap.add_argument("--sg-replies", default="base55_sg")
a = ap.parse_args()
D = Path(a.dir)
SOL = json.load(open(ROOT / "data/arc-agi-2_evaluation_solutions.json"))
turns = json.load(open(a.turns))
tok = {k: sum(v) for k, v in turns.items()}  # all turns
before = {k: v[0] for k, v in turns.items()}  # first turn only
multi = json.load(open(D / "multi.json"))
tasks = json.load(open(D.parent / "haiku_arc2_30.json"))


def read(p):
    return p.read_text() if p.exists() else None


# second-guess cost per output: the base run's second turn (same-agent follow-up)
sg = [turns[f"{a.base}/{t}"][1] for t in tasks if len(turns.get(f"{a.base}/{t}", [])) > 1]
sg_mean = sum(sg) / max(len(sg), 1)
print(f"second guess: {len(sg)} measured, mean {sg_mean:,.0f} tokens per output")

print(f"\n{'task':10s}{'n':>3s}{'chain ok':>9s}{'joint ok':>9s}{'chain tok':>11s}{'joint tok':>11s}")
cs = js = ct = jt = n_out = 0; rows = []
for t in multi:
    n = len(SOL[t])
    texts = [read(D / "replies" / a.chain / (f"{t}.txt" if j == 0 else f"{t}_f{j}.txt")) for j in range(n)]
    jtext = read(D / "replies" / a.joint / f"{t}.txt")
    if any(x is None for x in texts) or jtext is None or f"{a.chain}/{t}" not in tok or f"{a.joint}/{t}" not in tok:
        print(f"{t:10s}{n:3d}  incomplete"); continue
    c = sum(DA.parse_grid(x) == SOL[t][j] for j, x in enumerate(texts))
    jg = DA.parse_joint(jtext, n) or [None] * n
    jo = sum(g == SOL[t][j] for j, g in enumerate(jg))
    cs += c; js += jo; ct += tok[f"{a.chain}/{t}"]; jt += tok[f"{a.joint}/{t}"]; n_out += n
    print(f"{t:10s}{n:3d}{c:9d}{jo:9d}{tok[f'{a.chain}/{t}']:11,d}{tok[f'{a.joint}/{t}']:11,d}")
print(f"{'total':10s}{n_out:3d}{cs:9d}{js:9d}{ct:11,d}{jt:11,d}  (joint {jt / max(ct, 1) - 1:+.1%} vs chain, before second guesses)")

# whole-set pipeline estimate: single-input tasks from the base / efficient runs, multi-input tasks from chain / joint
single = [t for t in tasks if t not in multi and f"{a.base}/{t}" in before and f"{a.single}/{t}" in tok]
sgd = D / "replies" / a.sg_replies
prod_tok = sum(before[f"{a.base}/{t}"] for t in single) + ct + sg_mean * (len(single) + n_out)
cand_tok = sum(tok[f"{a.single}/{t}"] for t in single) + jt
b_ok = sum(DA.parse_grid(read(D / "replies" / a.base / f"{t}.txt") or "") == SOL[t][0] for t in single)
b_p2 = sum(DA.parse_grid(read(D / "replies" / a.base / f"{t}.txt") or "") == SOL[t][0]
           or DA.parse_grid(read(sgd / f"{t}.txt") or "") == SOL[t][0] for t in single)
e_ok = sum(DA.parse_grid(read(D / "replies" / a.single / f"{t}.txt") or "") == SOL[t][0] for t in single)
print(f"\nwhole set: {len(single)} single-input tasks + {len(multi)} multi-input tasks ({len(single) + n_out} outputs)")
print(f"  production (base + chain + second guess): attempt-1 {b_ok + cs}, pass@2 >= {b_p2 + cs} "
      f"(chain outputs' second guesses not run), tokens {prod_tok:,.0f}")
print(f"  candidate (efficient + joint, no second guess): {e_ok + js}, tokens {cand_tok:,.0f} ({cand_tok / prod_tok - 1:+.1%})")

# single-prompt variants on the whole set (test 0 only), corrected token counts
print(f"\n{'variant':16s}{'n':>4s}{'solved':>7s}{'first-turn tokens':>19s}{'vs base':>9s}")
b0 = {t: before[f"{a.base}/{t}"] for t in tasks if f"{a.base}/{t}" in before}
for v in ["base55", "efficient55", "efficient2_55", "budget55", "budget8k55", "effbud55"]:
    ts = [t for t in tasks if f"{v}/{t}" in before and t in b0 and (D / "replies" / v / f"{t}.txt").exists()]
    ok = sum(DA.parse_grid(read(D / "replies" / v / f"{t}.txt")) == SOL[t][0] for t in ts)
    vt = sum(before[f"{v}/{t}"] for t in ts); bt = sum(b0[t] for t in ts)
    bok = sum(DA.parse_grid(read(D / "replies" / a.base / f"{t}.txt") or "") == SOL[t][0] for t in ts)
    print(f"{v:16s}{len(ts):4d}{ok:4d}/{bok:<2d}{vt:19,d}{vt / bt - 1:+9.1%}")
