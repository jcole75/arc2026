#!/usr/bin/env python3
"""Local summary of a downloaded fnx_preempt job: each puzzle arm (stock / fewest / headroom / both) against stock.

Usage: summarize_preempt.py DOWNLOAD_DIR [--baseline HOSTKV_DOWNLOAD_DIR] [--prefill-rate 3349] [--json OUT.json]
Per arm (puzzles_<arm> in the last attempt's working dir):
  - preemptions, requests preempted, repeats, recompute tokens: from jobs/fnx_hostkv/summarize_hostkv.py (its
    puzzles_* entries, run on the same download), recompute box seconds at --prefill-rate (fit_host's first prefill
    wave on arc2fnx-hostkv-1020a: 3,349 tok/s);
  - gen tok/s, running / waiting means, KV max and preemptions per 5-minute window (arc2vllm/vllm_metrics.window on the
    run's metrics.jsonl), and over the whole run;
  - the policy log: victims chosen vs stock's running[-1] (computed tokens), holds and resumes (steps / seconds held).
--baseline adds the earlier stock run (fnx_hostkv's puzzles_host384) as arm "stock_prev".
"""
import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vllm_metrics", ROOT / "arc2vllm/vllm_metrics.py")
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)
WINDOW = 300


def jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip().startswith("{")]


def working(root: Path) -> Path:
    # a resumed attempt restores the earlier attempts' outputs into its own working dir: the last one is complete
    return ([p for p in sorted(root.rglob("working")) if p.is_dir()] or [root])[-1]


def hostkv_summary(root: Path) -> dict:
    out = Path(tempfile.mkdtemp()) / "hostkv.json"
    subprocess.run([sys.executable, str(ROOT / "jobs/fnx_hostkv/summarize_hostkv.py"), str(root), "--json", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def windows(pz: Path) -> list[dict]:
    samples = jsonl(pz / "metrics.jsonl")
    if len(samples) < 2:
        return []
    t0, t1 = samples[0]["t"], samples[-1]["t"]
    pre = [r["t"] for r in jsonl(pz / "preempt.jsonl") if "t" in r]
    rows, a = [], t0
    while a < t1 - 30:
        b = min(a + WINDOW, t1)
        w = vm.window(samples, a, b)
        if w:
            rows.append({"minutes": f"{round((a - t0) / 60)}-{round((b - t0) / 60)}", "gen_tok_s": w["gen_tok_s"],
                         "running": round(w["running_mean"], 1), "waiting": round(w["waiting_mean"], 1),
                         "kv_max": round(w["kv_usage_max"], 2), "preemptions": sum(a <= t < b for t in pre)})
        a = b
    return rows


def policy(pz: Path) -> dict:
    recs = jsonl(pz / "policy.jsonl")
    if not recs:
        return {}
    v = [r for r in recs if r.get("event") == "victim"]
    res = [r for r in recs if r.get("event") == "resume"]
    out = {"install": next((r for r in recs if r.get("event") == "install"), None),
           "victims": len(v), "holds": sum(r.get("event") == "hold" for r in recs), "resumes": len(res)}
    if v:
        out["victim_computed_mean"] = round(statistics.mean(r["computed"] for r in v))
        out["stock_choice_computed_mean"] = round(statistics.mean(r["stock_computed"] for r in v))
        out["victim_differs_from_stock"] = sum(r["req"] != r["stock_req"] for r in v)
    if res:
        out["held_s_mean"] = round(statistics.mean(r["held_s"] for r in res), 1)
        out["held_s_max"] = max(r["held_s"] for r in res)
        out["resumed_with_nothing_running"] = sum(bool(r.get("nothing_running")) for r in res)
    return out


def arm(name: str, pz: Path, hk: dict, rate: float) -> dict:
    s = hk.get(pz.name, {})
    pre = jsonl(pz / "preempt.jsonl")
    summ = json.loads((pz / "summary.json").read_text()) if (pz / "summary.json").exists() else {}
    whole = summ.get("whole_run") or {}
    res = {"arm": name, "dir": pz.name, "minutes": s.get("minutes"), "records": s.get("records"),
           "concurrency": s.get("concurrency"), "kv_tokens": s.get("kv_tokens"), "gen_tok_s": s.get("gen_tok_s"),
           "running_mean": s.get("running_mean"), "completion_tokens": s.get("completion_tokens"),
           "preemptions": s.get("preemptions_logged"), "requests_preempted": s.get("requests_preempted"),
           "recompute_tokens": s.get("recompute_tokens"), "recompute_per_preemption": s.get("recompute_per_preemption"),
           "waiting_mean": whole.get("waiting_mean")}
    samples = jsonl(pz / "metrics.jsonl")
    if not summ and len(samples) > 1:  # a cancelled arm: no summary.json, rates over the metrics it synced
        w = vm.window(samples, samples[0]["t"], samples[-1]["t"])
        res.update(partial=True, minutes=round((samples[-1]["t"] - samples[0]["t"]) / 60, 1),
                   gen_tok_s=w.get("gen_tok_s"), running_mean=w.get("running_mean"), waiting_mean=w.get("waiting_mean"))
    if res["preemptions"] is not None:
        res["repeats"] = res["preemptions"] - (res["requests_preempted"] or 0)
        res["max_per_request"] = max([sum(r.get("req") == q for r in pre) for q in {r.get("req") for r in pre}] or [0])
    if res["recompute_tokens"] is not None and res["minutes"]:
        res["recompute_box_seconds"] = round(res["recompute_tokens"] / rate)
        res["recompute_share_of_run"] = round(res["recompute_tokens"] / rate / (res["minutes"] * 60), 4)
    rows = [json.loads(x) for x in (pz / "client/records.jsonl").read_text().splitlines() if x.strip()] \
        if (pz / "client/records.jsonl").exists() else []
    if rows:
        res["errors"] = sum("error" in r for r in rows)  # e.g. HTTP 500 for every in-flight request when the server dies
        res["finish_reasons"] = {}
        for r in rows:
            k = str(r.get("finish"))
            res["finish_reasons"][k] = res["finish_reasons"].get(k, 0) + 1
    res["policy"] = policy(pz)
    res["windows"] = windows(pz)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--prefill-rate", type=float, default=3349.0)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    arms = []
    if a.baseline:
        wb = working(a.baseline)
        hk = hostkv_summary(a.baseline)
        for pz in sorted(wb.glob("puzzles_*")):
            arms.append(arm("stock_prev", pz, hk, a.prefill_rate))
    w = working(a.root)
    hk = hostkv_summary(a.root)
    order = {"stock": 0, "fewest": 1, "headroom": 2, "both": 3}
    for pz in sorted(w.glob("puzzles_*"), key=lambda p: order.get(p.name[8:], 9)):
        if (pz / "summary.json").exists() or (pz / "metrics.jsonl").exists():
            arms.append(arm(pz.name[8:], pz, hk, a.prefill_rate))
    sc = w / "sched_check/check.json"
    out = {"sched_check": json.loads(sc.read_text()).get("failures") if sc.exists() else None, "arms": arms}
    cols = ("arm", "minutes", "errors", "gen_tok_s", "running_mean", "preemptions", "requests_preempted", "repeats",
            "recompute_tokens", "recompute_share_of_run", "completion_tokens")
    print("sched_check failures:", out["sched_check"])
    print(" | ".join(cols))
    for r in arms:
        print(" | ".join(str(r.get(c)) for c in cols))
    for r in arms:
        print(f"\n{r['arm']}: policy {json.dumps({k: v for k, v in r['policy'].items() if k != 'install'})}")
        print("  minutes | gen tok/s | running | waiting | KV max | preemptions")
        for x in r["windows"]:
            print(f"  {x['minutes']:>7} | {x['gen_tok_s']:>9} | {x['running']:>7} | {x['waiting']:>7} | {x['kv_max']:>6} | "
                  f"{x['preemptions']}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
