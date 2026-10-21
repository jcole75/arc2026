#!/usr/bin/env python3
"""Local summary of a downloaded fnx_hostkv job: piece-1 numbers and the preemption sizing for a host KV tier.

Usage: summarize_hostkv.py DOWNLOAD_DIR [--json OUT.json]
Reads <DOWNLOAD_DIR>/**/working/: probe_* / tf_* / fit_* / puzzles_* outputs, embed_check/check.json,
puzzles_*/preempt.jsonl (one line per V1 preemption: tokens thrown away for recompute) and the run's metrics.
Recompute cost is priced at the box's measured prefill rate (fit_host's first prefill wave), so the printed
"box time lost to recompute" is what a host tier that restores KV instead would buy back, at most.
"""
import argparse
import json
import statistics
from pathlib import Path


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip().startswith("{")]


def first(v):
    return v[0] if isinstance(v, list) and v else v


def num(v):
    try:
        return float(str(first(v)).replace(",", ""))
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    # a resumed attempt restores the earlier attempts' outputs into its own working dir: the last one is complete
    work = ([p for p in sorted(a.root.rglob("working")) if p.is_dir()] or [a.root])[-1]
    out = {}
    chk = load(work / "embed_check/check.json")
    if chk:
        out["embed_check"] = {"ok": chk.get("ok"), "cuda_graph_equal": chk.get("cuda_graph_equal"),
                              "offload": {k: chk["offload"].get(k) for k in ("ok", "freed_bytes", "allocated_drop",
                                                                             "tied_kept")},
                              "timings_us": chk.get("timings")}
    pools = {}
    for name in ("probe_plain", "probe_host"):
        s = load(work / name / "summary.json") or {}
        pools[name] = {"kv_tokens": num(s.get("kv_tokens")), "kv_gib": num(s.get("kv_gib")),
                       "weights_gib": num(s.get("weights_gib")), "ready_s": s.get("ready_seconds")}
    out["pools"] = pools
    p0, p1 = pools["probe_plain"]["kv_tokens"], pools["probe_host"]["kv_tokens"]
    if p0 and p1:
        out["pool_gain"] = round(p1 / p0 - 1, 4)
        g0, g1 = pools["probe_plain"]["kv_gib"], pools["probe_host"]["kv_gib"]
        if g0 and g1:
            out["kv_bytes_per_token_rank"] = round(g0 * 2**30 / p0)
            out["kv_gib_gain"] = round(g1 - g0, 3)
    a_g, b_g = load(work / "probe_plain/greedy.json"), load(work / "probe_host/greedy.json")
    if a_g and b_g:
        out["greedy_bitwise"] = {k: a_g.get(k) == b_g.get(k) for k in a_g}
        out["greedy_in_server_repeat"] = {"plain": a_g.get("p1500") == a_g.get("p1500_again"),
                                          "host": b_g.get("p1500") == b_g.get("p1500_again")}
    tf = load(work / "tf_compare.json")
    if tf:
        out["tf"] = {k: v for k, v in tf.items() if k not in ("per_item", "repeat")}
        bad = {k: v for k, v in tf.get("per_item", {}).items() if not all(v.get(x) for x in ("actual", "top_ids", "top_lp"))}
        if bad:
            out["tf"]["mismatches"] = bad
    prefill_rate = None
    for name in ("fit_host", "fit_plain"):
        s = load(work / name / "summary.json")
        if not s:
            continue
        lv = next(iter((s.get("levels") or {}).values()), {})
        w = lv.get("window") or {}
        lanes = s.get("resident_fit")
        out[name] = {"kv_tokens": num(s.get("kv_tokens")), "lanes": lanes, "gen_tok_s": w.get("gen_tok_s"),
                     "per_lane": round(w["gen_tok_s"] / lanes, 2) if w.get("gen_tok_s") and lanes else None,
                     "window_s": w.get("seconds"), "preemptions": w.get("preemptions"),
                     "running_mean": w.get("running_mean"), "first_wave_prefill_s": lv.get("first_wave_prefill_seconds"),
                     "prompt_tokens_mean": lv.get("prompt_tokens_mean")}
        if lv.get("first_wave_prefill_seconds") and lanes and lv.get("prompt_tokens_mean"):
            rate = lanes * lv["prompt_tokens_mean"] / lv["first_wave_prefill_seconds"]
            out[name]["prefill_tok_s"] = round(rate)
            prefill_rate = prefill_rate or rate
    for pz in sorted(work.glob("puzzles_*")):
        s = load(pz / "summary.json") or {}
        recs = jsonl(pz / "preempt.jsonl")
        w = s.get("whole_run") or {}
        minutes = s.get("minutes") or 0
        comp = [r.get("computed", 0) for r in recs if "computed" in r]
        res = {"concurrency": s.get("concurrency"), "admission_floor": s.get("admission_floor"),
               "kv_tokens": first(s.get("kv_tokens")), "minutes": minutes, "records": s.get("records"),
               "gen_tok_s": w.get("gen_tok_s"), "running_mean": w.get("running_mean"),
               "kv_usage_mean": w.get("kv_usage_mean"), "preemptions_metric": w.get("preemptions"),
               "preemptions_logged": len(recs), "requests_preempted": len({r.get("req") for r in recs}),
               "recompute_tokens": sum(comp), "completion_tokens": s.get("completion_tokens")}
        if comp:
            res["recompute_per_preemption"] = {"mean": round(statistics.mean(comp)), "max": max(comp),
                                               "median": round(statistics.median(comp))}
            res["kv_usage_at_preempt_mean"] = round(statistics.mean(r.get("kv_usage", 0) for r in recs), 3)
            res["running_at_preempt_mean"] = round(statistics.mean(r.get("running", 0) for r in recs), 1)
        if minutes:
            res["preemptions_per_hour"] = round(len(recs) / minutes * 60, 1)
        if prefill_rate and minutes:
            lost = sum(comp) / prefill_rate
            res["prefill_rate_used"] = round(prefill_rate)
            res["recompute_box_seconds"] = round(lost)
            res["recompute_share_of_run"] = round(lost / (minutes * 60), 4)
        out[pz.name] = res
    text = json.dumps(out, indent=1)
    print(text)
    if a.json:
        a.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
