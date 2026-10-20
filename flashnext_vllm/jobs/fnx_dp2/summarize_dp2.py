#!/usr/bin/env python3
"""DP2 x TP2 vs TP4 from a downloaded fnx_dp2 run: the ship gate and the numbers behind it.

Prints, per layout (lanes_tp4, lanes_dp2_sp, lanes_dp2_dp):
  - the KV pool (summed over DP engines) and the resident fit at 59k + 8k;
  - decode tok/s with every lane resident at the fit, per lane, and step ms;
  - the equal-lane levels.
Also prints: replay drift vs TP4 against TP4's own batching noise floor, host RSS after load (the PLE table is pinned
host memory), worker / engine failures in the server logs, and the gate:
  (a) DP2 aggregate decode tok/s at its fit >= TP4's at its fit;
  (b) the summed KV pool ratio.
When TP4 is faster per lane at equal lanes, it also gives the crossover: the DP2 lane count (at 59k) whose
aggregate tok/s equals TP4's at its fit, from DP2's fit step time and its equal-lane slope.

Usage: summarize_dp2.py DOWNLOAD_DIR [DOWNLOAD_DIR ...] [--json]   (as written by the box-job client's `download`; several
dirs merge a TP4 box with a DP2-only box, the latest summary of each phase wins)
"""
import json
import re
import sys
from pathlib import Path

DEPTH = 59000


def load(roots, name: str, merge: bool = True):
    """Latest summary.json of a phase across the download dirs; DP2 lanes merge the equal-lane boot with its fit
    boot (lanes_dp2_<m>_fit, else the util-0.94 retry _fit94)."""
    hits = sorted((p for r in roots for p in r.rglob(f"{name}/summary.json")), key=lambda p: p.stat().st_mtime)
    s = json.loads(hits[-1].read_text()) if hits else None
    if merge and name.startswith("lanes_dp2_"):
        for suffix in ("_fit", "_fit94"):
            f = load(roots, name + suffix, merge=False)
            if f and any(v.get("depth") == DEPTH and (v.get("window") or {}).get("gen_tok_s")
                         for v in (f.get("levels") or {}).values()):
                s = dict(s or {})
                s["levels"] = {**(s.get("levels") or {}), **f["levels"]}
                s["fit_boot"] = {k: f.get(k) for k in ("pool", "resident_fit", "util", "graph_sizes",
                                                       "server_ready_seconds", "log_health")}
                s["pool"], s["resident_fit"] = f.get("pool"), f.get("resident_fit")
                s.setdefault("dp", f.get("dp"))
                break
    return s


def levels(s):
    fit = eq = None
    eqs = {}
    for v in (s or {}).get("levels", {}).values():
        if v.get("depth") == DEPTH:
            fit = v
        else:
            eqs[v["streams"]] = v
    return fit, eqs


ENGINE = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
                    r"Running: (\d+) reqs, Waiting: (\d+) reqs")


def engine_steady(root_dirs, phase: str, lanes: int, dp: int):
    """Box decode tok/s from the engines' own 10 s log lines with every lane resident and no prefill: the mean per
    engine line times the engine count (each DP engine logs its own line). A cross-check of the metrics window."""
    logs = sorted((p for r in root_dirs for p in r.rglob(f"{phase}/server.log")), key=lambda p: p.stat().st_mtime)
    if not logs or not lanes:
        return None
    per = -(-lanes // dp)
    vals = []
    for line in logs[-1].read_text(errors="replace").splitlines():
        m = ENGINE.search(line)
        if m and float(m.group(1)) == 0 and int(m.group(4)) == 0 and int(m.group(3)) >= lanes // dp and float(m.group(2)) > 0:
            vals.append(float(m.group(2)))
    return round(dp * sum(vals) / len(vals), 1) if vals else None


def tok(v):
    return ((v or {}).get("window") or {}).get("gen_tok_s")


def step_ms(v):
    t = tok(v)
    return 1000 * v["streams"] / t if t else None


def verify_rows(roots):
    """FNX_DP2_PLAN=verify phases (v_*): per level tok/s, engine steady, preemptions (preempt_log), the smallest
    measured headroom at the indexer prefill allocation (oom_margin, over every rank) and engine health."""
    out = {}
    for summ in sorted((p for r in roots for p in r.rglob("v_*/summary.json")), key=lambda p: p.stat().st_mtime):
        d, s = summ.parent, json.loads(summ.read_text())
        margins = []
        for m in d.rglob("margin_*.json"):
            try:
                j = json.loads(m.read_text())
            except ValueError:
                continue
            if j.get("min_margin"):
                margins.append({**j["min_margin"], "calls": j.get("calls"),
                                "max_request_mib": (j.get("max_request") or {}).get("request_mib")})
        pre = [json.loads(x) for x in (d / "preempt.jsonl").read_text().splitlines() if x.strip()]             if (d / "preempt.jsonl").exists() else []
        lv = {}
        for k, v in (s.get("levels") or {}).items():
            w = v.get("window") or {}
            lv[k] = {"lanes": v.get("streams"), "tok_s": w.get("gen_tok_s"), "kv_max": w.get("kv_usage_max"),
                     "preempt_window": w.get("preemptions"), "prefill_s": v.get("first_wave_prefill_seconds"),
                     "level_s": v.get("level_seconds"), "requests": v.get("requests"),
                     "completion_tokens": v.get("completion_tokens"), "errors": v.get("errors"),
                     "engine_steady": engine_steady([d.parent], d.name, v.get("streams"), s.get("dp") or 1)}
        out[d.name] = {"model": s.get("model"), "pool": s.get("pool"), "fit": s.get("resident_fit"),
                       "kv_gib": s.get("kv_gib"), "weights_gib": s.get("weights_gib"), "graph_gib": s.get("graph_gib"),
                       "env": s.get("extra_env"), "resize": s.get("resize"), "levels": lv,
                       "preemptions_logged": len(pre), "recomputed_tokens": sum(x.get("computed", 0) for x in pre),
                       "min_margin": min(margins, key=lambda m: m["margin_mib"]) if margins else None,
                       "ranks_probed": len(margins), "alive_at_end": s.get("server_alive_at_end"),
                       "log_health": s.get("log_health")}
    return out


def main():
    roots = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    out = {"layouts": {}, "drift": None}
    dv = sorted((p for r in roots for p in r.rglob("drift_verdicts.json")), key=lambda p: p.stat().st_mtime)
    if dv:
        out["drift"] = json.loads(dv[-1].read_text())
    for name in ("lanes_tp4", "lanes_tp4cal", "lanes_dp2_sp", "lanes_dp2_dp"):
        s = load(roots, name)
        if not s:
            continue
        fit, eqs = levels(s)
        row = {"dp": s.get("dp"), "pool": s.get("pool"), "resident_fit": s.get("resident_fit"),
               "ready_s": s.get("server_ready_seconds"), "eq_depth": s.get("eq_depth"),
               "fit_tok_s": tok(fit), "fit_lanes": (fit or {}).get("streams"),
               "fit_per_lane": round(tok(fit) / fit["streams"], 2) if tok(fit) else None,
               "fit_step_ms": round(step_ms(fit), 1) if fit and step_ms(fit) else None,
               "fit_preempt": ((fit or {}).get("window") or {}).get("preemptions"),
               "fit_engine_steady": engine_steady(roots, name + ("_fit" if name.startswith("lanes_dp2_") else ""),
                                                  (fit or {}).get("streams"), s.get("dp") or 1),
               "eq": {n: {"tok_s": tok(v), "per_lane": round(tok(v) / n, 2) if tok(v) else None,
                          "step_ms": round(step_ms(v), 1) if step_ms(v) else None,
                          "preempt": (v.get("window") or {}).get("preemptions")} for n, v in sorted(eqs.items())},
               "host_after_load": s.get("host_after_load"), "log_health": s.get("log_health"),
               "server_alive_at_end": s.get("server_alive_at_end"), "batch": s.get("batch"),
               "fit_boot": s.get("fit_boot")}
        out["layouts"][name] = row
    for name in ("tf_tp4", "tf_dp2_sp", "tf_dp2_dp"):
        s = load(roots, name)
        if s:
            out.setdefault("replay_boots", {})[name] = {
                "pool": s.get("kv_tokens"), "ready_s": s.get("server_ready_seconds"),
                "host_after_load": s.get("host_after_load"), "log_health": s.get("log_health"),
                "greedy_exact": (s.get("replay") or {}).get("greedy_exact")}
    tp4 = out["layouts"].get("lanes_tp4")
    gate = {}
    for m in ("sp", "dp"):
        dp2 = out["layouts"].get(f"lanes_dp2_{m}")
        if not (tp4 and dp2):
            continue
        g = {}
        if tp4.get("pool") and dp2.get("pool"):
            g["pool_ratio"] = round(dp2["pool"] / tp4["pool"], 3)
        if tp4.get("fit_tok_s") and dp2.get("fit_tok_s"):
            g["fit_tok_s_ratio"] = round(dp2["fit_tok_s"] / tp4["fit_tok_s"], 3)
            g["a_no_drop"] = dp2["fit_tok_s"] >= tp4["fit_tok_s"]
        g["equal_lanes_ratio"] = {n: round(dp2["eq"][n]["tok_s"] / tp4["eq"][n]["tok_s"], 3)
                                  for n in dp2["eq"] if n in tp4["eq"] and dp2["eq"][n]["tok_s"] and tp4["eq"][n]["tok_s"]}
        # crossover: DP2 lanes at 59k whose aggregate equals TP4's at its fit, with step(L) = s_fit + b (L - F)
        eq = dp2["eq"]
        ns = sorted(n for n in eq if eq[n]["step_ms"])
        if tp4.get("fit_tok_s") and dp2.get("fit_step_ms") and len(ns) >= 2:
            b = (eq[ns[-1]]["step_ms"] - eq[ns[0]]["step_ms"]) / (ns[-1] - ns[0])
            T = tp4["fit_tok_s"] / 1000.0  # tok per ms
            s0, F = dp2["fit_step_ms"], dp2["fit_lanes"]
            if 1 - T * b > 0:
                g["crossover_lanes"] = round(T * (s0 - b * F) / (1 - T * b), 1)
            g["dp2_slope_ms_per_lane"] = round(b, 3)
        gate[m] = g
    cal = out["layouts"].get("lanes_tp4cal")
    if tp4 and cal:  # the same TP4 level on the DP2 box and on the TP4 box: box-to-box speed
        n = max(set(tp4["eq"]) & set(cal["eq"]), default=None)
        if n and tp4["eq"][n]["tok_s"] and cal["eq"][n]["tok_s"]:
            gate["box_speed_ratio_tp4_" + str(n)] = round(cal["eq"][n]["tok_s"] / tp4["eq"][n]["tok_s"], 3)
    out["gate"] = gate
    out["verify"] = verify_rows(roots)
    if "--json" in sys.argv:
        print(json.dumps(out, indent=1))
        return
    print("| layout | pool | fit | fit tok/s | engine steady | per lane | step ms | " + " | ".join(
        f"{n} lanes tok/s" for n in (16, 24)) + " | ready s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, r in out["layouts"].items():
        eqs = [str((r["eq"].get(n) or {}).get("tok_s")) for n in (16, 24)]
        print(f"| {name} | {r['pool']} | {r['fit_lanes']} | {r['fit_tok_s']} | {r['fit_engine_steady']} | {r['fit_per_lane']} | {r['fit_step_ms']} | "
              + " | ".join(eqs) + f" | {r['ready_s']} |")
    print()
    print(json.dumps({"gate": gate, "drift": {m: {k: v.get(k) for k in ("gross", "ratio_mean", "floor", "dp2")}
                                              for m, v in (out["drift"] or {}).items()}}, indent=1))
    print(json.dumps({n: {"host": r["host_after_load"], "log_health": r["log_health"], "alive": r["server_alive_at_end"]}
                      for n, r in out["layouts"].items()}, indent=1))
    print(json.dumps(out.get("replay_boots"), indent=1))
    if out["verify"]:
        print(json.dumps(out["verify"], indent=1))


if __name__ == "__main__":
    main()
