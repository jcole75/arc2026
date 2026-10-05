#!/usr/bin/env python3
"""Product-of-experts selection of ARC candidates (Franzen et al., arXiv 2505.07859) with an NVARC model.

For each test output, gather the distinct candidate grids from one or more submission files (attempt_1..attempt_k),
score every candidate by the NVARC model's negative log-likelihood of the candidate as the test reply under N
augmented views of the task (D8 geometry x colour permutations, NVARC's own ArcDataset.augment), and keep the two
lowest-NLL candidates as attempt_1/attempt_2. With --solutions, reports first-two, majority vote, PoE and oracle.

usage: poe_select.py --challenges C.json --candidates sub1.json [sub2.json ...] --model DIR --loader-dir DIR
                     [--views-permute 2] [--solutions S.json] [--out selected.json]
"""
import argparse, collections, json, sys, time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--loader-dir", required=True, help="directory holding NVARC's arc_loader.py")
    ap.add_argument("--views-permute", type=int, default=2, help="views = 8 * this")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--solutions", default=None)
    ap.add_argument("--out", default="poe_selected.json")
    a = ap.parse_args()
    sys.path.insert(0, a.loader_dir)
    from arc_loader import ArcDataset, QwenFormatter
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ch = json.load(open(a.challenges))
    subs = [json.load(open(p)) for p in a.candidates]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    fmt = QwenFormatter(tokenizer=tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def nll(pairs):
        out = []
        for s in range(0, len(pairs), a.batch):
            chunk = pairs[s:s + a.batch]
            qt = [tok.encode(q) for q, _ in chunk]; at = [tok.encode(r) for _, r in chunk]
            seqs = [q + r for q, r in zip(qt, at)]; L = max(map(len, seqs))
            ids = torch.tensor([x + [pad] * (L - len(x)) for x in seqs], device=model.device)
            with torch.no_grad():
                lp = model(input_ids=ids).logits.float().log_softmax(-1)
            for b, (q, r) in enumerate(zip(qt, at)):
                seg = lp[b, len(q) - 1:len(q) - 1 + len(r)]
                out.append(-seg[torch.arange(len(r)), torch.tensor(r, device=seg.device)].sum().item())
        return out

    selected, report, dump = {}, collections.Counter(), {}
    sol = json.load(open(a.solutions)) if a.solutions else None
    t0 = time.time()
    for t, task in ch.items():
        selected[t] = []
        for i, test in enumerate(task["test"]):
            cands, firsts = [], []
            for sub in subs:
                row = sub.get(t, [{}])[i] if i < len(sub.get(t, [])) else {}
                for k in sorted(row, key=lambda x: int(x.split("_")[1])):
                    g = row[k]
                    if isinstance(g, list) and g and g != [[0]]:
                        cands.append(g)
                        if k in ("attempt_1", "attempt_2") and sub is subs[0]:
                            firsts.append(g)
            uniq = []
            for g in cands:
                if g not in uniq:
                    uniq.append(g)
            scores = []
            for g in uniq:
                q = {"train": task["train"], "test": [{"input": test["input"]}]}
                ds = ArcDataset(queries={"k": q}, replies={"k": [g]}, keys=["k"]).augment(n=a.views_permute, seed=1234)
                pairs = [(ds.get(k, fmt)["input"], ds.get(k, fmt)["reply"]) for k in ds.keys]
                scores.append(float(np.sum(nll(pairs))))
            order = [uniq[j] for j in np.argsort(scores)] if uniq else []
            cnt = collections.Counter(json.dumps(g) for g in cands)
            dump[f"{t}:{i}"] = [{"grid": g, "nll": s_, "votes": cnt[json.dumps(g)],
                                 "correct": bool(sol) and g == sol[t][i]} for g, s_ in zip(uniq, scores)]
            hyb = sorted(range(len(uniq)), key=lambda j: (-cnt[json.dumps(uniq[j])], scores[j]))
            pick = order[:2] + [[[0]]] * (2 - len(order[:2]))
            selected[t].append({"attempt_1": pick[0], "attempt_2": pick[1]})
            if sol:
                truth = sol[t][i]
                vote = [json.loads(x) for x, _ in collections.Counter(json.dumps(g) for g in cands).most_common(2)]
                report["outputs"] += 1
                report["first_two"] += truth in firsts[:2]
                report["vote_top2"] += truth in vote
                report["poe_top1"] += bool(order) and order[0] == truth
                report["poe_top2"] += truth in order[:2]
                report["oracle"] += truth in uniq
                report["vote_poe_tiebreak_top2"] += truth in [uniq[j] for j in hyb[:2]]
                report["candidates"] += len(uniq)
        print(f"{t} done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(selected, open(a.out, "w"))
    json.dump(dump, open(a.out.replace(".json", "_scores.json"), "w"))
    if sol:
        print("REPORT", json.dumps(dict(report)), flush=True)


if __name__ == "__main__":
    main()
