#!/usr/bin/env python3
"""Routing capture, teacher recording, per-layer sensitivity and expert-mask allocation (HF, one GPU), 2026-10-20.

Input: the base model's own thinking traces on the calib panel (gen_client.py records). Tasks are split three ways:
  sens  (--sens-tasks)    per-layer sensitivity curves
  held  (--held-tasks)    held-out KL of every candidate mask (decides the ranking criterion; checks additivity)
  rest                    routing statistics + teacher top-K logprobs for router distillation (train_router.py)
Steps (each result is cached in --out, so a rerun resumes):
  1 stats.json + teacher/*.pt : forward every rest trace; per layer per expert count / mass / soft / REAP / EAN;
                                teacher top-K log-probs on response positions
  2 criteria.json             : uniform masks at 25 / 50 % under each ranking criterion; held-out KL of each
  3 sens.json                 : per layer l and drop level k (only layer l pruned, best criterion): KL on the sens
                                traces, by re-running layers l..L-1 from cached layer inputs
  4 masks/*.json              : uniform and non-uniform masks at each target fraction. Non-uniform = multiple-choice
                                knapsack (exact DP) minimising the sum of single-layer KL curves subject to the total
                                expert budget, with per-layer drops in multiples of --granularity and at most --max-drop
  5 masks_kl.json             : held-out KL of every mask (combined, all layers pruned)
usage: capture.py --model DIR --traces calib.jsonl --challenges calib_challenges.json --out DIR
"""
import argparse, json, math, os, random, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_lib as ml
from gen_client import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--traces", required=True)
ap.add_argument("--challenges", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--sens-tasks", type=int, default=12); ap.add_argument("--held-tasks", type=int, default=12)
ap.add_argument("--max-len", type=int, default=20000); ap.add_argument("--topk", type=int, default=64)
ap.add_argument("--fractions", default="0.25,0.375,0.5,0.625"); ap.add_argument("--granularity", type=int, default=8)
ap.add_argument("--levels", default="32,64,96,128,160,192,224"); ap.add_argument("--max-drop", type=int, default=224)
ap.add_argument("--max-stats-seqs", type=int, default=100000); ap.add_argument("--no-teacher", action="store_true")
a = ap.parse_args()
os.makedirs(f"{a.out}/teacher", exist_ok=True); os.makedirs(f"{a.out}/masks", exist_ok=True)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
CH = json.load(open(a.challenges))
seqs = ml.load_traces(a.traces, tok, build_prompt, CH, max_len=a.max_len)
tasks = sorted({s["task"] for s in seqs}); random.Random(20261020).shuffle(tasks)
sens_t, held_t = set(tasks[:a.sens_tasks]), set(tasks[a.sens_tasks:a.sens_tasks + a.held_tasks])
split = {"sens": sorted(sens_t), "held": sorted(held_t), "rest": sorted(set(tasks) - sens_t - held_t)}
json.dump(split, open(f"{a.out}/split.json", "w"), indent=1)
S_sens = [s for s in seqs if s["task"] in sens_t]; S_held = [s for s in seqs if s["task"] in held_t]
S_rest = [s for s in seqs if s["task"] not in sens_t and s["task"] not in held_t][:a.max_stats_seqs]
log(f"traces {len(seqs)}: sens {len(S_sens)} ({sum(len(s['ids']) for s in S_sens)} tok), held {len(S_held)} "
    f"({sum(len(s['ids']) for s in S_held)} tok), rest {len(S_rest)} ({sum(len(s['ids']) for s in S_rest)} tok)")

model = ml.load_text_model(a.model)
blocks = ml.install(model)
E = blocks[0][1].gate.weight.shape[0]; L = len(blocks); K = blocks[0][1].gate.top_k
log(f"model loaded: {L} MoE layers, {E} experts, top-{K}; mem {torch.cuda.memory_allocated()/2**30:.1f} GiB")
dev = "cuda"


def ids_t(s):
    return torch.tensor([s["ids"]], device=dev)


@torch.no_grad()
def final_hidden(s):
    return model.model(input_ids=ids_t(s), use_cache=False).last_hidden_state[0]


# ---------------------------------------------------------------- 1 stats + teacher
sp = f"{a.out}/stats.json"
if not os.path.exists(sp):
    st = {li: ml.new_stats(E) for li, _ in blocks}
    for li, b in blocks:
        b.arc_stats = st[li]
    t0 = time.time(); ntok = 0
    for n, s in enumerate(S_rest):
        h = final_hidden(s); r0 = s["resp_start"]
        if not a.no_teacher:
            tp = f"{a.out}/teacher/{s['task']}__{s['sample']}.pt"
            if not os.path.exists(tp):
                hi, lo = [], []
                for c0, lp in ml.chunked_logprobs(model, h[r0 - 1:-1]):   # position t predicts token t+1
                    v, i = lp.topk(a.topk, dim=-1); hi.append(i.int().cpu()); lo.append(v.half().cpu())
                torch.save({"ids": torch.cat(hi), "lp": torch.cat(lo), "resp_start": r0, "n": len(s["ids"])}, tp)
        ntok += len(s["ids"])
        if n % 20 == 0:
            log(f"stats {n}/{len(S_rest)} {ntok/(time.time()-t0):.0f} tok/s")
    for li, b in blocks:
        b.arc_stats = None
    json.dump({str(li): ml.stats_to_json(v) for li, v in st.items()}, open(sp, "w"))
    log("stats done", ntok, "tokens")
STATS = {int(k): v for k, v in json.load(open(sp)).items()}


def ranking(li, crit):
    """Expert ids of layer li, most important first."""
    s = STATS[li]
    c = torch.tensor(s["count"]); key = {
        "count": c, "mass": torch.tensor(s["mass"]), "soft": torch.tensor(s["soft"]),
        "reap": torch.tensor(s["reap"]) / c.clamp_min(1.0),
        "reap_sum": torch.tensor(s["reap"]), "ean": torch.tensor(s["ean"])}[crit]
    return sorted(range(E), key=lambda e: (-float(key[e]), -float(c[e]), e))


def mask_from_drops(drops, crit):
    return {"num_experts": E, "criterion": crit, "drops": {str(li): int(d) for li, d in drops.items()},
            "keep": {str(li): sorted(ranking(li, crit)[:E - int(d)]) for li, d in drops.items()}}


# base hidden states of held/sens traces
@torch.no_grad()
def base_finals(S):
    ml.set_mask(blocks, None, E)
    return [final_hidden(s)[s["resp_start"] - 1:-1].clone() for s in S]


@torch.no_grad()
def held_kl(mask, S, base):
    ml.set_mask(blocks, mask, E)
    tot = n = 0
    for s, hb in zip(S, base):
        hp = final_hidden(s)[s["resp_start"] - 1:-1]
        t, m = ml.kl_from_hidden(model, hb, hp); tot += t; n += m
    ml.set_mask(blocks, None, E)
    return tot / n


log("base finals for held")
B_held = base_finals(S_held)

# ---------------------------------------------------------------- 2 criterion comparison
cp = f"{a.out}/criteria.json"
if not os.path.exists(cp):
    res = {}
    for crit in ("count", "mass", "soft", "reap", "reap_sum", "ean"):
        for frac in (0.25, 0.5):
            d = int(round(E * frac))
            res[f"{crit}@{frac}"] = held_kl(mask_from_drops({li: d for li, _ in blocks}, crit), S_held, B_held)
            log("criterion", crit, frac, f"KL {res[f'{crit}@{frac}']:.4f}")
    json.dump(res, open(cp, "w"), indent=1)
CRIT = json.load(open(cp))
best = min(("count", "mass", "soft", "reap", "reap_sum", "ean"), key=lambda c: CRIT[f"{c}@0.5"] + CRIT[f"{c}@0.25"])
log("best criterion", best, {k: round(v, 4) for k, v in CRIT.items()})

# ---------------------------------------------------------------- 3 per-layer sensitivity
levels = [int(x) for x in a.levels.split(",")]
snp = f"{a.out}/sens.json"
layers = model.model.layers


def sens_cache():
    """Base final hidden states of the sens traces + every decoder layer's input (CPU) and call kwargs."""
    cap = {}

    def pre_hook(mod, args, kwargs):
        cap[mod.layer_idx_arc] = (args[0] if args else kwargs["hidden_states"], {k: v for k, v in kwargs.items() if k != "hidden_states"})
    hooks = []
    for i, lay in enumerate(layers):
        lay.layer_idx_arc = i
        hooks.append(lay.register_forward_pre_hook(pre_hook, with_kwargs=True))
    base_s, cache = [], []
    with torch.no_grad():
        for s in S_sens:
            cap.clear(); h = final_hidden(s)
            base_s.append(h[s["resp_start"] - 1:-1].clone())
            cache.append({i: (hs.detach().to("cpu", non_blocking=True), kw) for i, (hs, kw) in cap.items()})
    for hk in hooks:
        hk.remove()
    return base_s, cache


@torch.no_grad()
def rerun_kl(li, base_s, cache):
    """KL(base || model with the current masks) on the sens traces, re-running layers li..L-1 from cached inputs."""
    tot = n = 0
    for s, hb, c in zip(S_sens, base_s, cache):
        h, _ = c[li]; h = h.to(dev)
        for i in range(li, len(layers)):
            out = layers[i](h, **c[i][1])
            h = out[0] if isinstance(out, tuple) else out
        h = model.model.norm(h)[0][s["resp_start"] - 1:-1]
        t, m = ml.kl_from_hidden(model, hb, h); tot += t; n += m
    return tot / n


SENS = json.load(open(snp)) if os.path.exists(snp) else None
if SENS is None or "floor" not in SENS:
    base_s, cache = sens_cache(); t0 = time.time()
    if SENS is None:
        sens = {str(li): {} for li, _ in blocks}
        for li, b in blocks:
            rk = ranking(li, best)
            for d in levels:
                km = torch.zeros(E, dtype=torch.bool, device=dev); km[torch.tensor(rk[:E - d], device=dev)] = True
                b.arc_keep = km
                sens[str(li)][str(d)] = rerun_kl(li, base_s, cache)
                b.arc_keep = None
            log(f"sens layer {li}: " + " ".join(f"{d}:{sens[str(li)][str(d)]:.4f}" for d in levels) + f"  ({time.time()-t0:.0f}s)")
        SENS = {"criterion": best, "levels": levels, "kl": sens}
        json.dump(SENS, open(snp, "w"), indent=1)
    # noise floor: the same re-run path with nothing pruned (bf16 kernel nondeterminism between the full forward and
    # the layer-by-layer re-run gives ~1e-3 KL); subtracted per layer before allocation
    SENS["floor"] = {str(li): rerun_kl(li, base_s, cache) for li, _ in blocks}
    log("sens floor: " + " ".join(f"{li}:{SENS['floor'][str(li)]:.4f}" for li, _ in blocks))
    json.dump(SENS, open(snp, "w"), indent=1)
    del cache


# ---------------------------------------------------------------- 4 allocation
def curve(li, d):
    """Single-layer KL at drop d minus the re-run noise floor: piecewise-linear in the measured levels (0 at d=0), monotone."""
    fl = SENS.get("floor", {}).get(str(li), 0.0)
    xs = [0] + SENS["levels"]; ys = [0.0] + [max(0.0, SENS["kl"][str(li)][str(x)] - fl) for x in SENS["levels"]]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1])
    if d >= xs[-1]:
        return ys[-1] * (d / xs[-1]) ** 2 if d > xs[-1] else ys[-1]
    for i in range(1, len(xs)):
        if d <= xs[i]:
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (d - xs[i - 1]) / (xs[i] - xs[i - 1])


def allocate_dp(total_drop, g, max_drop):
    U = total_drop // g; opts = list(range(0, max_drop // g + 1)); INF = float("inf")
    tables = []; dp = [0.0] + [INF] * U
    for li, _ in blocks:
        nd = [INF] * (U + 1); arg = [-1] * (U + 1)
        for u in range(U + 1):
            if dp[u] == INF:
                continue
            for o in opts:
                if u + o > U:
                    break
                v = dp[u] + curve(li, o * g)
                if v < nd[u + o]:
                    nd[u + o] = v; arg[u + o] = o
        tables.append(arg); dp = nd
    assert dp[U] < INF, "infeasible budget"
    drops, u = {}, U
    for (li, _), arg in zip(reversed(blocks), reversed(tables)):
        o = arg[u]; drops[li] = o * g; u -= o
    return drops, dp[U]


fr = [float(x) for x in a.fractions.split(",")]
summary = {}
for f in fr:
    tot = int(round(E * f)) * L
    uni = {li: int(round(E * f)) for li, _ in blocks}
    json.dump(mask_from_drops(uni, best), open(f"{a.out}/masks/uniform_{best}_{f}.json", "w"))
    json.dump(mask_from_drops(uni, "count"), open(f"{a.out}/masks/uniform_count_{f}.json", "w"))
    g = a.granularity
    drops, pred = allocate_dp(tot - tot % g, g, a.max_drop)
    m = mask_from_drops(drops, best); m["predicted_sum_kl"] = pred
    m["predicted_sum_kl_uniform"] = sum(curve(li, uni[li]) for li, _ in blocks)
    json.dump(m, open(f"{a.out}/masks/nonuni_{best}_{f}.json", "w"))
    summary[f] = {"drops": [drops[li] for li, _ in blocks], "pred_nonuni": pred, "pred_uni": m["predicted_sum_kl_uniform"]}
    log(f"frac {f}: drops per layer {[drops[li] for li, _ in blocks]}  pred sumKL nonuni {pred:.4f} uniform {m['predicted_sum_kl_uniform']:.4f}")
json.dump(summary, open(f"{a.out}/allocation.json", "w"), indent=1)

# ---------------------------------------------------------------- 5 held-out KL of every mask
kp = f"{a.out}/masks_kl.json"
res = json.load(open(kp)) if os.path.exists(kp) else {}
for fn in sorted(os.listdir(f"{a.out}/masks")):
    if fn in res:
        continue
    res[fn] = held_kl(json.load(open(f"{a.out}/masks/{fn}")), S_held, B_held)
    log("held KL", fn, f"{res[fn]:.4f}")
    json.dump(res, open(kp, "w"), indent=1)
log("DONE")
