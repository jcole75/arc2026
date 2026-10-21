#!/usr/bin/env python3
"""Turn a downloaded fnx_boot output folder into a markdown report (tables for Son).

Usage: summarize.py OUT_DIR   (the folder arc3jobs.py download wrote: working/ files at its root or under working/)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PHASES = ("fnx384", "fnx104", "fnx104fp8")


def find_root(p: Path) -> Path:
    for cand in (p, p / "working", *p.glob("s0/*/working")):
        if (cand / "events.jsonl").exists() or any((cand / ph).exists() for ph in PHASES):
            return cand
    return p


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def first(v):
    return v[0] if isinstance(v, list) and v else v


def main():
    root = find_root(Path(sys.argv[1]))
    out = [f"# fnx_boot results ({root})", ""]
    events = [json.loads(l) for l in (root / "events.jsonl").read_text().splitlines() if l.strip()] \
        if (root / "events.jsonl").exists() else []
    dl = next((e for e in events if e["event"] == "download"), None)
    if dl:
        out.append(f"Download: ok={dl['ok']} {dl['gb']} GB in {dl['seconds']} s")
    for e in events:
        if e["event"] in ("phase_error", "server_died", "server_timeout", "replay_error"):
            out.append(f"- **{e['event']}** t={e['t']}: {json.dumps({k: v for k, v in e.items() if k not in ('t', 'event')})[:600]}")
    out += ["", "| Phase | Ready s | Weights GiB/rank | KV GiB | KV pool tokens | Max conc. @98k |", "|---|---|---|---|---|---|"]
    sums = {ph: load(root / ph / "summary.json") for ph in PHASES}
    for ph, s in sums.items():
        if not s:
            out.append(f"| {ph} | (no summary) | | | | |")
            continue
        conc = first(s.get("max_concurrency"))
        out.append(f"| {ph} | {s.get('server_ready_seconds')} | {first(s.get('weights_gib'))} | {first(s.get('kv_gib'))} | "
                   f"{first(s.get('kv_tokens'))} | {conc[1] if conc else ''} |")
    out += ["", "| Phase | Streams | gen tok/s (steady) | per stream | running mean | KV max | preempt | prompt tok mean | "
            "1st-wave prefill s | requests / errors |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ph, s in sums.items():
        for lvl, r in ((s or {}).get("levels") or {}).items():
            w = r.get("window") or {}
            n = int(lvl[1:])
            g = w.get("gen_tok_s")
            out.append(f"| {ph} | {n} | {g} | {round(g / max(w.get('running_mean') or n, 1e-9), 1) if g else ''} | "
                       f"{w.get('running_mean')} | {w.get('kv_usage_max')} | {w.get('preemptions')} | "
                       f"{r.get('prompt_tokens_mean')} | {r.get('first_wave_prefill_seconds')} | {r.get('requests')} / {r.get('errors')} |")
    for ph in PHASES:
        sm = load(root / ph / "smoke.json")
        if sm:
            out.append(f"\nSmoke {ph}: completion={sm.get('completion')!r} chat={str(sm.get('chat'))[:80]!r} "
                       f"reasoning_chars={sm.get('reasoning_chars')} {sm.get('error', '')}")
    ref, cmp_ = load(root / "fnx104" / "replay_ref.json"), load(root / "fnx104fp8" / "replay_cmp.json")
    if ref or cmp_:
        out += ["", "## BF16 vs FP8 replay (keep-104, teacher-forced logprobs)"]
        if ref:
            out.append(f"- noise floor (BF16 4-way vs 1-way batching): {ref.get('noise_floor_tf4_vs_tf1')}")
        if cmp_:
            for k, v in cmp_.items():
                if k.startswith("fp8_vs_bf16") or k.startswith("greedy"):
                    out.append(f"- {k}: {v}")
    chk = load(root / "fnx104fp8" / "qsa_fp8_check.json")
    if chk:
        out += ["", "## FP8 QSA kernel check", f"- {chk['summary']}"]
    stats = sorted((root / "fnx104fp8" / "kvstats").glob("*.jsonl")) if (root / "fnx104fp8" / "kvstats").exists() else []
    if stats:
        rows = [json.loads(l) for l in stats[0].read_text().splitlines() if l.strip()]
        last = {}
        for r in rows:
            last[r["layer"]] = r
        out += ["", f"## K/V magnitudes ({stats[0].name}, last snapshot per layer)",
                "| layer | max abs K | max abs V | K subnormal share | V subnormal share |", "|---|---|---|---|---|"]
        for l, r in sorted(last.items()):
            out.append(f"| {l} | {r['k_absmax']:.3g} | {r['v_absmax']:.3g} | {r['k_subnormal_share']:.2e} | "
                       f"{r['v_subnormal_share']:.2e} |")
    prof = load(root / "fnx104" / "profile_families.json")
    if prof:
        out += ["", "## Step profile (keep-104, per profiled iteration, ms)"]
        for r in prof[:4]:
            if r.get("per_iteration_ms"):
                out.append(f"- {r['file'][:60]}: span {r.get('span_per_iteration_ms')} ms, busy {r.get('gpu_busy_frac')}, "
                           f"{json.dumps(r['per_iteration_ms'])}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
