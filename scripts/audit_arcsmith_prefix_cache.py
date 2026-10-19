#!/usr/bin/env python3
"""How much prompt prefix could vLLM reuse in an ARCsmith run, and what stops it?

Renders every captured chat request with the served model's chat template (as vLLM does), then for
each request takes the longest common token prefix with any earlier request of the same session or
with the first request of any earlier session (shared system prompt + tools). Reports:
  ideal reuse          = sum(LCP) / sum(prompt tokens)
  block-quantized      = floor(LCP / B) * B for vLLM hybrid 'align' granularity B (e.g. 1600)
  append-only share    = requests whose prompt starts with the full previous same-session prompt
and, for requests that break the previous prompt, decoded text around the divergence point.

Usage: audit_arcsmith_prefix_cache.py <capture_dir> <tokenizer_dir> <out.json> [--blocks 16,128,528,1600]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _args_dict(a):
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a or "{}")
        return v if isinstance(v, dict) else {"value": v}
    except ValueError:
        return {"raw": a}


def normalize(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": _args_dict(c["function"].get("arguments"))}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


def lcp(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0
    d = np.nonzero(a[:n] != b[:n])[0]
    return int(d[0]) if len(d) else n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("tokenizer")
    ap.add_argument("out")
    ap.add_argument("--blocks", default="16,128,528,1600")
    ap.add_argument("--examples", type=int, default=12)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    blocks = [int(b) for b in args.blocks.split(",")]
    reqs = []
    for d in sorted(Path(args.capture).iterdir()):
        if "_post_" not in d.name or not (d / "request.body").is_file():
            continue
        body = json.loads((d / "request.body").read_text() or "{}")
        if not body.get("messages"):
            continue
        meta = json.loads((d / "request.json").read_text())
        sid = dict((k.lower(), v) for k, v in meta.get("headers", [])).get("x-session-id")
        usage = {}
        if (d / "usage.json").is_file():
            usage = (json.loads((d / "usage.json").read_text()).get("usage") or {})
        ids = tok.apply_chat_template(normalize(body["messages"]), tools=body.get("tools"),
                                      add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        reqs.append({"name": d.name, "sid": sid, "ids": np.asarray(ids, dtype=np.int64),
                     "reported": usage.get("prompt_tokens"), "has_tools": bool(body.get("tools")),
                     "n_msgs": len(body["messages"])})
    by_sid, first_of_session = defaultdict(list), []
    tot = ideal = 0
    qtot = {b: 0 for b in blocks}
    append_only = breaks = 0
    rows, examples = [], []
    for r in reqs:
        prior = by_sid[r["sid"]]
        cands = prior + first_of_session
        best = max((lcp(r["ids"], p["ids"]) for p in cands), default=0)
        best = min(best, len(r["ids"]) - 1)
        tot += len(r["ids"]); ideal += best
        for b in blocks:
            qtot[b] += best // b * b
        row = {"name": r["name"], "len": len(r["ids"]), "reported": r["reported"], "best_lcp": best,
               "first_in_session": not prior}
        if prior:
            p = prior[-1]
            l = lcp(r["ids"], p["ids"])
            row["lcp_prev"] = l
            if l >= len(p["ids"]):
                append_only += 1
            else:
                breaks += 1
                row["break_at"] = l
                row["prev_len"] = len(p["ids"])
                if len(examples) < args.examples:
                    examples.append({"name": r["name"], "prev": p["name"], "break_at": l, "prev_len": len(p["ids"]),
                                     "new_len": len(r["ids"]),
                                     "prev_text": tok.decode(p["ids"][max(0, l - 120):l + 200]),
                                     "new_text": tok.decode(r["ids"][max(0, l - 120):l + 200])})
        else:
            first_of_session.append(r)
        by_sid[r["sid"]].append(r)
        rows.append(row)
    matched = [x for x in rows if x["reported"]]
    res = {"requests": len(reqs), "sessions": len(by_sid), "prompt_tokens": tot,
           "render_matches_reported": sum(x["len"] == x["reported"] for x in matched), "with_reported": len(matched),
           "ideal_reuse": ideal / tot,
           "block_quantized_reuse": {str(b): qtot[b] / tot for b in blocks},
           "append_only_share": append_only / max(1, append_only + breaks),
           "breaks": breaks, "append_only": append_only,
           "break_loss_tokens": sum(x["prev_len"] - x["break_at"] for x in rows if "break_at" in x),
           "examples": examples}
    Path(args.out).write_text(json.dumps({"summary": res, "rows": rows}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
