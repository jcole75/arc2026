#!/usr/bin/env python3
"""Per-layer expert budgets by direct search on the combined model (2026-10-20).

Why: capture.py's additive allocator (sum of single-layer KL curves) does not transfer: on Qwen3.6-35B-A3B the sum of
single-layer KLs overstates the combined KL 3-4x and its non-uniform masks tie uniform REAP at 25/50 % (held-out KL),
because KL concentrates on a few fragile tokens that any perturbation flips. So score allocations by the combined
model's KL directly (cf. EvoESAP, arXiv 2603.06003, which searches allocations under a teacher-forced proxy).
Method: start from the better (on the search traces) of uniform and the DP allocation; hill-climb with moves that shift
--step experts of pruning from one layer to another (drops stay in [0, --max-drop], total fixed); each round evaluates
--proposals random moves and keeps the best if it improves. Search set = capture's "sens" traces; the result is then
scored once on the "held" traces (never used in the search).
Output: masks/search_reap_<frac>.json (+ search_<frac>.jsonl trajectory), masks_kl.json updated.
usage: search_alloc.py --model DIR --capture DIR --traces calib.jsonl --challenges C [--fractions 0.5,0.625]
"""
import argparse, json, os, random, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_lib as ml
from gen_client import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--capture", required=True)
ap.add_argument("--traces", required=True); ap.add_argument("--challenges", required=True)
ap.add_argument("--fractions", default="0.5,0.625"); ap.add_argument("--rounds", type=int, default=12)
ap.add_argument("--proposals", type=int, default=6); ap.add_argument("--step", type=int, default=16)
ap.add_argument("--max-drop", type=int, default=224); ap.add_argument("--max-len", type=int, default=20000)
a = ap.parse_args()
C = a.capture; log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True); dev = "cuda"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
CH = json.load(open(a.challenges)); split = json.load(open(f"{C}/split.json"))
seqs = ml.load_traces(a.traces, tok, build_prompt, CH, max_len=a.max_len)
S_search = [s for s in seqs if s["task"] in set(split["sens"])]
S_held = [s for s in seqs if s["task"] in set(split["held"])]
STATS = {int(k): v for k, v in json.load(open(f"{C}/stats.json")).items()}
crit = json.load(open(f"{C}/sens.json"))["criterion"]
model = ml.load_text_model(a.model); blocks = ml.install(model)
E = blocks[0][1].gate.weight.shape[0]; L = len(blocks)


def ranking(li):
    s = STATS[li]; c = torch.tensor(s["count"])
    key = {"reap": torch.tensor(s["reap"]) / c.clamp_min(1.0), "count": c, "mass": torch.tensor(s["mass"]),
           "reap_sum": torch.tensor(s["reap"]), "ean": torch.tensor(s["ean"]), "soft": torch.tensor(s["soft"])}[crit]
    return sorted(range(E), key=lambda e: (-float(key[e]), -float(c[e]), e))


RK = {li: ranking(li) for li, _ in blocks}
KEEPMASK = {}


def apply(drops):
    for (li, b), d in zip(blocks, drops):
        if d == 0:
            b.arc_keep = None; continue
        key = (li, d)
        if key not in KEEPMASK:
            m = torch.zeros(E, dtype=torch.bool, device=dev); m[torch.tensor(RK[li][:E - d], device=dev)] = True
            KEEPMASK[key] = m
        b.arc_keep = KEEPMASK[key]


@torch.no_grad()
def finals(S):
    return [model.model(input_ids=torch.tensor([s["ids"]], device=dev)).last_hidden_state[0][s["resp_start"] - 1:-1] for s in S]


@torch.no_grad()
def kl(drops, S, base):
    apply(drops); tot = n = 0
    for s, hb in zip(S, base):
        hp = model.model(input_ids=torch.tensor([s["ids"]], device=dev)).last_hidden_state[0][s["resp_start"] - 1:-1]
        t, m = ml.kl_from_hidden(model, hb, hp); tot += t; n += m
    apply([0] * L)
    return tot / n


apply([0] * L)
B_search = [h.clone() for h in finals(S_search)]; B_held = [h.clone() for h in finals(S_held)]
kp = f"{C}/masks_kl.json"; mkl = json.load(open(kp)) if os.path.exists(kp) else {}
rng = random.Random(20261020)
for f in [float(x) for x in a.fractions.split(",")]:
    out = f"{C}/masks/search_{crit}_{f}.json"
    if os.path.exists(out):
        continue
    uni = [int(round(E * f))] * L
    dp_path = f"{C}/masks/nonuni_{crit}_{f}.json"
    cands = [("uniform", uni)]
    if os.path.exists(dp_path):
        d = json.load(open(dp_path))["drops"]; cands.append(("dp", [int(d[str(li)]) for li, _ in blocks]))
    scored = [(kl(x, S_search, B_search), n, x) for n, x in cands]
    best, start_name, cur = min(scored)
    log(f"frac {f}: start {start_name} search-KL {best:.5f} ({', '.join(f'{n} {v:.5f}' for v, n, _ in scored)})")
    traj = open(f"{C}/search_{f}.jsonl", "a"); traj.write(json.dumps({"round": 0, "kl": best, "drops": cur, "start": start_name}) + "\n")
    for r in range(1, a.rounds + 1):
        props = []
        for _ in range(a.proposals):
            for _try in range(50):
                i, j = rng.sample(range(L), 2)
                if cur[i] - a.step >= 0 and cur[j] + a.step <= a.max_drop:
                    x = cur[:]; x[i] -= a.step; x[j] += a.step; props.append(x); break
        res = [(kl(x, S_search, B_search), x) for x in props]
        v, x = min(res); acc = v < best
        if acc:
            best, cur = v, x
        traj.write(json.dumps({"round": r, "kl": best, "round_min": v, "accepted": acc, "drops": cur}) + "\n"); traj.flush()
        log(f"frac {f} round {r}: best {best:.5f} (round min {v:.5f})")
    spec = {"num_experts": E, "criterion": crit, "method": "search", "search_kl": best,
            "drops": {str(li): d for (li, _), d in zip(blocks, cur)},
            "keep": {str(li): sorted(RK[li][:E - d]) for (li, _), d in zip(blocks, cur)}}
    json.dump(spec, open(out, "w"))
    mkl[os.path.basename(out)] = kl(cur, S_held, B_held)
    log(f"frac {f}: drops {cur}  held KL {mkl[os.path.basename(out)]:.5f}")
    json.dump(mkl, open(kp, "w"), indent=1)
log("DONE")
