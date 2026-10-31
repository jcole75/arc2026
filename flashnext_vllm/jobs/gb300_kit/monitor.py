#!/usr/bin/env python3
"""Cluster monitor for async RL (Lattice 31-Oct; Jack: "a cluster monitoring system showing utilization and charts").  Standard
library only, runs on the RL host next to run_async.sh.  Every --every seconds it samples:
  - every GPU: utilization, memory, power (nvidia-smi);
  - every generator server (port 18100 + GPU, from work/runs/G*/GPU): running / waiting requests, KV-cache use, preemptions and the
    generation-token counter (vLLM /metrics) -> tok/s;
  - the queue: groups ready / claimed / stale / rejected, the published weights version;
  - trainer rank 0's rl_log.jsonl: one row per update (step time, train time, reward, solved, grad norm, staleness, trained answers);
  - host load and free RAM;
appends them to work/monitor/metrics.jsonl and rewrites work/monitor/dashboard.html (self-contained, refreshes itself), served on
http://127.0.0.1:--port (reach it with ssh -L 8090:127.0.0.1:8090 HOST).
  python3 monitor.py --work work [--every 30] [--port 8090]
  python3 monitor.py --render metrics.jsonl --out dashboard.html [--title T]   # render a copied metrics file (no sampling)
"""
import argparse, functools, glob, html, http.server, json, os, re, subprocess, threading, time, urllib.request
from pathlib import Path

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        return ""


def gpus():
    out = []
    for l in sh(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw",
                 "--format=csv,noheader,nounits"]).splitlines():
        try:
            i, u, mu, mt, p = [x.strip() for x in l.split(",")]
            out.append({"i": int(i), "util": float(u), "mem": float(mu) / 1024, "mem_total": float(mt) / 1024,
                        "power": float(p) if p not in ("[N/A]", "") else None})
        except ValueError:
            pass
    return out


METRIC = re.compile(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$")


def vllm(port):
    try:
        txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
    except Exception:  # noqa: BLE001
        return None
    m = {}
    for l in txt.splitlines():
        g = METRIC.match(l)
        if g:
            m[g.group(1)] = m.get(g.group(1), 0.0) + float(g.group(3))
    pick = lambda *ks: next((m[k] for k in ks if k in m), None)  # noqa: E731
    return {"running": pick("vllm:num_requests_running"), "waiting": pick("vllm:num_requests_waiting"),
            "kv": pick("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
            "gen_tokens": pick("vllm:generation_tokens_total"), "preempt": pick("vllm:num_preemptions_total")}


def queue(q):
    n = lambda pat: len(glob.glob(str(q / pat)))  # noqa: E731
    try:
        ver = json.loads((q / "weights" / "latest.json").read_text()).get("version")
    except (OSError, ValueError):
        ver = None
    return {"ready": n("ready/*.json"), "claimed": n("claimed/rank*/step*/*.json"), "stale": n("stale/*.json"),
            "rejected": n("rejected/*.json"), "version": ver}


def updates(work):
    f = work / "runs" / "D0" / "rl" / "rl_log.jsonl"
    rows = []
    try:
        mt = f.stat().st_mtime
        lines = f.read_text().splitlines()
    except OSError:
        return rows
    for l in lines:
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if "async" not in r:
            continue   # steps bundled from the synchronous run
        a, o = r.get("async") or {}, r.get("outcomes") or {}
        rows.append({"step": r["step"], "t_step": r.get("t_step"), "t_train": r.get("t_train"), "wait_s": a.get("wait_s"),
                     "reward": r.get("reward"), "solved": o.get("solved"), "capped": o.get("capped"), "grad_norm": r.get("grad_norm"),
                     "stale_mean": a.get("staleness_mean"), "stale_max": a.get("staleness_max"), "dropped": a.get("dropped_stale"),
                     "samples": r.get("samples"), "trained": r.get("trained_samples"), "mixed": r.get("mixed_groups"),
                     "mean_len": r.get("mean_len"), "peak_gib": r.get("cuda_peak_gib")})
    if rows:
        rows[-1]["mtime"] = mt
    return rows


def host():
    try:
        load = os.getloadavg()[0]
        mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return {"load": round(load, 1), "cpus": os.cpu_count(), "ram_free_gb": round(mem["MemAvailable"] / 1e6),
                "ram_total_gb": round(mem["MemTotal"] / 1e6)}
    except Exception:  # noqa: BLE001
        return {}


def roles(work):
    r = {}
    for d in sorted((work / "runs").glob("*/GPU")):
        try:
            r[int(d.read_text().strip())] = d.parent.name
        except ValueError:
            pass
    return r


def sample(work, prev):
    t = time.time()
    rl = roles(work)
    gens = {}
    for g, name in rl.items():
        if name.startswith("G"):
            v = vllm(18100 + g)
            if v:
                p = prev.get("gens", {}).get(name)
                if p and p.get("gen_tokens") is not None and v["gen_tokens"] is not None and t > prev["t"]:
                    v["tok_s"] = max(0.0, (v["gen_tokens"] - p["gen_tokens"]) / (t - prev["t"]))
                gens[name] = v
    return {"t": t, "gpus": gpus(), "roles": {str(k): v for k, v in rl.items()}, "gens": gens, "queue": queue(work / "queue"),
            "host": host()}


# ---------------------------------------------------------------- rendering
def fmt_t(t):
    return time.strftime("%H:%M", time.localtime(t))


def num(v):
    a = abs(v)
    return f"{v / 1e6:.3g}M" if a >= 1e6 else f"{v / 1e3:.3g}k" if a >= 1e3 else f"{v:.3g}"


def smooth(s, k=10):
    """rolling mean over the last k samples (GPU utilization flips between 0 and 100 inside a trainer step)"""
    out, win = [], []
    for x, y in s:
        if y is not None:
            win = (win + [y])[-k:]
        out.append((x, sum(win) / len(win) if win and y is not None else None))
    return out


def chart(cid, title, unit, series, ymax=None, ymin=0.0, w=560, h=200, xs_time=True, note=""):
    """series: [(label, color_index, [(x, y), ...])] -> an inline SVG line chart with a hover readout."""
    pts = [p for _, _, s in series for p in s if p[1] is not None]
    if not pts:
        return f'<section class="card"><h3>{html.escape(title)}</h3><p class="empty">no data yet</p></section>'
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    x1 = x1 if x1 > x0 else x0 + 1
    top = ymax if ymax is not None else max(p[1] for p in pts) * 1.1 or 1
    L, R, T, B = 46, 12, 10, 24
    X = lambda x: L + (x - x0) / (x1 - x0) * (w - L - R)  # noqa: E731
    Y = lambda y: T + (1 - (min(y, top) - ymin) / ((top - ymin) or 1)) * (h - T - B)  # noqa: E731
    g = []
    for k in range(5):
        v = ymin + (top - ymin) * k / 4
        g.append(f'<line class="grid" x1="{L}" x2="{w - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tick" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{num(v)}</text>')
    for k in range(5):
        x = x0 + (x1 - x0) * k / 4
        lab = fmt_t(x) if xs_time else f"{x:.0f}"
        g.append(f'<text class="tick" x="{X(x):.1f}" y="{h - 6}" text-anchor="middle">{lab}</text>')
    lines, data = [], []
    for lab, ci, s in series:
        s = [p for p in s if p[1] is not None]
        if not s:
            continue
        d = " ".join(f"{'M' if j == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for j, (x, y) in enumerate(s))
        lines.append(f'<path class="s{ci}" d="{d}"/>')
        if len(s) <= 60:
            lines += [f'<circle class="d{ci}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3"/>' for x, y in s]
        data.append({"l": lab, "c": ci, "p": [[round(x, 1), round(y, 4)] for x, y in s]})
    leg = "".join(f'<span class="key"><i class="k{ci}"></i>{html.escape(lab)}</span>' for lab, ci, s in series if any(p[1] is not None for p in s))
    meta = json.dumps({"x0": x0, "x1": x1, "L": L, "R": R, "w": w, "time": xs_time, "unit": unit})
    return (f'<section class="card"><h3>{html.escape(title)}<span class="unit">{html.escape(unit)}</span></h3>'
            f'<div class="legend">{leg}</div><div class="plot" id="{cid}" data-meta=\'{html.escape(meta)}\' data-series=\'{html.escape(json.dumps(data))}\'>'
            f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" aria-label="{html.escape(title)}">{"".join(g)}{"".join(lines)}'
            f'<line class="cross" x1="0" x2="0" y1="{T}" y2="{h - B}" visibility="hidden"/></svg><div class="tip" hidden></div></div>'
            + (f'<p class="note">{html.escape(note)}</p>' if note else "") + '</section>')


def render(samples, ups, title="Async RL cluster"):
    now = samples[-1] if samples else {"t": time.time(), "gpus": [], "roles": {}, "gens": {}, "queue": {}, "host": {}}
    rl = now.get("roles", {})
    name = lambda i: f"GPU {i} " + ({"G": "gen ", "D": "train "}.get(rl.get(str(i), "?")[0], "") + rl.get(str(i), "")).strip()  # noqa: E731
    idx = sorted({g["i"] for s in samples for g in s.get("gpus", [])})
    role = lambda i: rl.get(str(i), "?")[0]  # noqa: E731
    per = lambda key, kind, sm=False: [(name(i), i % 8, (smooth if sm else (lambda z: z))([(s["t"], next((g[key] for g in s["gpus"] if g["i"] == i), None)) for s in samples]))
                                      for i in idx if (role(i) == "G") == (kind == "G")]  # noqa: E731
    gnames = sorted({k for s in samples for k in s.get("gens", {})})
    gser = lambda key, scale=1.0: [(n, j % 8, [(s["t"], (s["gens"].get(n, {}).get(key) * scale if s["gens"].get(n, {}).get(key) is not None else None)) for s in samples]) for j, n in enumerate(gnames)]  # noqa: E731
    tot = [(s["t"], sum(v.get("tok_s") or 0 for v in s["gens"].values()) if any(v.get("tok_s") is not None for v in s["gens"].values()) else None) for s in samples]
    q = lambda k: [(s["t"], s.get("queue", {}).get(k)) for s in samples]  # noqa: E731
    ux = [u["step"] for u in ups]
    us = lambda k, sc=1.0: [(u["step"], u[k] * sc if u.get(k) is not None else None) for u in ups]  # noqa: E731
    qn, hn = now.get("queue", {}), now.get("host", {})
    tok_now = sum(v.get("tok_s") or 0 for v in now.get("gens", {}).values())
    last = ups[-1] if ups else None
    rate = None
    if len(ups) >= 2 and ups[-1].get("mtime"):
        recent = [u["t_step"] for u in ups[-6:] if u.get("t_step")]
        rate = 3600 / (sum(recent) / len(recent)) if recent else None
    tiles = [("Weights version", f"{qn.get('version', '–')}"), ("Updates this run", f"{len(ups)}"),
             ("Updates / hour", f"{rate:.1f}" if rate else "–"),
             ("Generation", f"{tok_now:,.0f} tok/s"), ("Queue ready", f"{qn.get('ready', '–')}"),
             ("Last update", fmt_t(last["mtime"]) if last and last.get("mtime") else "–"),
             ("Host", f"load {hn.get('load', '–')} / {hn.get('cpus', '–')} CPUs, {hn.get('ram_free_gb', '–')} GB free")]
    tiles_h = "".join(f'<div class="tile"><div class="tl">{html.escape(a)}</div><div class="tv">{html.escape(b)}</div></div>' for a, b in tiles)
    mem_top = max([g["mem_total"] for g in now.get("gpus", [])] or [None]) if now.get("gpus") else None
    charts = [
        chart("c1", "GPU utilization: generators", "% (5-min mean)", per("util", "G", True), ymax=100),
        chart("c1b", "GPU utilization: trainers", "% (5-min mean)", per("util", "D", True), ymax=100,
              note="Trainers wait for groups between updates, so their mean sits below the generators'."),
        chart("c2", "GPU memory used: generators", "GB", per("mem", "G"), ymax=mem_top),
        chart("c2b", "GPU memory used: trainers", "GB", per("mem", "D"), ymax=mem_top),
        chart("c3", "Answer generation", "tok/s", [("all generators", 7, tot)] + gser("tok_s")),
        chart("c4", "KV cache in use", "%", gser("kv", 100.0), ymax=100, note="Near 100% means requests start getting preempted."),
        chart("c5", "Requests running per generator", "requests", gser("running") + [(n + " waiting", (j + 4) % 8, s) for j, (n, _, s) in enumerate(gser("waiting"))]),
        chart("c6", "Queue", "groups", [("ready", 0, q("ready")), ("stale (dropped)", 1, q("stale")), ("rejected", 7, q("rejected"))]),
        chart("c7", "Update time", "min", [("whole update", 0, us("t_step", 1 / 60)), ("training", 1, us("t_train", 1 / 60)), ("waiting for groups", 3, us("wait_s", 1 / 60))], xs_time=False),
        chart("c8", "Reward and solve rate (claimed answers)", "fraction", [("reward", 0, us("reward")), ("solved", 2, us("solved")), ("hit the cap", 7, us("capped"))], ymax=1, xs_time=False),
        chart("c9", "Staleness of claimed groups", "versions", [("mean", 0, us("stale_mean")), ("max", 1, us("stale_max"))], xs_time=False),
        chart("c10", "Grad norm", "", [("grad norm", 6, us("grad_norm"))], xs_time=False),
        chart("c11", "Answers per update", "answers", [("claimed", 0, us("samples")), ("trained (mixed groups)", 2, us("trained"))], xs_time=False),
        chart("c12", "Trainer peak GPU memory", "GiB", [("rank 0", 0, us("peak_gib"))], xs_time=False),
    ]
    f2 = lambda v, d: "–" if v is None else f"{v:.{d}f}"  # noqa: E731
    rows = "".join(f"<tr><td>{u['step']}</td><td>{f2(u['t_step'] and u['t_step'] / 60, 1)}</td><td>{f2(u['t_train'] and u['t_train'] / 60, 1)}</td>"
                   f"<td>{u['samples']}</td><td>{u['trained']}</td><td>{f2(u['solved'], 2)}</td><td>{u['grad_norm']:.3g}</td>"
                   f"<td>{f2(u['stale_mean'], 1)}</td><td>{u['dropped']}</td></tr>" for u in reversed(ups[-30:]) if u.get("grad_norm") is not None)
    css_c = "".join(f".s{i}{{stroke:var(--c{i})}}.d{i}{{fill:var(--c{i});stroke:var(--bg2);stroke-width:2}}.k{i}{{background:var(--c{i})}}" for i in range(8))
    lt = ";".join(f"--c{i}:{c}" for i, c in enumerate(COLORS))
    dk = ";".join(f"--c{i}:{c}" for i, c in enumerate(DARK))
    upd = time.strftime("%a %H:%M:%S %Z", time.localtime(now["t"]))
    return f"""<title>Async RL Monitor</title>
<meta http-equiv="refresh" content="30">
<style>
:root{{--bg:#f6f5f1;--bg2:#fffefb;--fg:#1d1c1a;--fg2:#5c5a53;--line:#e2e0d8;--grid:#ecebe5;{lt}}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#141413;--bg2:#1d1d1b;--fg:#f0efec;--fg2:#a9a79d;--line:#33322e;--grid:#2a2926;{dk};color-scheme:dark}}}}
:root[data-theme="dark"]{{--bg:#141413;--bg2:#1d1d1b;--fg:#f0efec;--fg2:#a9a79d;--line:#33322e;--grid:#2a2926;{dk};color-scheme:dark}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;padding-inline:16px;padding-block:20px 40px;margin:0}}
header{{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:baseline;max-width:1240px;margin:0 auto 14px}}
h1{{font-size:20px;margin:0;text-wrap:balance}} .sub{{color:var(--fg2)}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;max-width:1240px;margin:0 auto 16px}}
.tile{{background:var(--bg2);border:1px solid var(--line);border-radius:8px;padding:10px 12px;min-width:0}}
.tl{{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--fg2)}} .tv{{font-size:18px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:14px;max-width:1240px;margin:0 auto}}
.card{{background:var(--bg2);border:1px solid var(--line);border-radius:8px;padding:12px 14px;min-width:0}}
h3{{font-size:14px;margin:0 0 4px;display:flex;gap:8px;align-items:baseline}} .unit{{font-weight:400;color:var(--fg2);font-size:12px}}
.legend{{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;color:var(--fg2);margin-bottom:4px}}
.key{{display:inline-flex;align-items:center;gap:5px}} .key i{{width:10px;height:3px;border-radius:2px;display:inline-block}}
.plot{{position:relative}} svg{{width:100%;height:200px;display:block;overflow:visible}}
path{{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round;vector-effect:non-scaling-stroke}}
.grid{{stroke:var(--grid);stroke-width:1;vector-effect:non-scaling-stroke}} .tick{{fill:var(--fg2);font-size:10px;font-variant-numeric:tabular-nums}}
.cross{{stroke:var(--fg2);stroke-width:1;stroke-dasharray:3 3;vector-effect:non-scaling-stroke}}
.tip{{position:absolute;top:0;pointer-events:none;background:var(--bg2);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;
  font-variant-numeric:tabular-nums;box-shadow:0 2px 8px rgba(0,0,0,.12);white-space:nowrap;z-index:2}}
.empty,.note{{color:var(--fg2);font-size:12px;margin:6px 0 0}}
.tablewrap{{max-width:1240px;margin:16px auto 0;overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}}
th,td{{text-align:right;padding:5px 8px;border-bottom:1px solid var(--line)}} th{{color:var(--fg2);font-weight:500;font-size:12px}}
{css_c}
</style>
<header><h1>{html.escape(title)}</h1><span class="sub">updated {upd} · refreshes every 30 s</span></header>
<div class="tiles">{tiles_h}</div>
<main>{"".join(charts)}</main>
<div class="tablewrap"><h3>Updates (newest first)</h3><table><thead><tr><th>step</th><th>update min</th><th>train min</th><th>claimed</th><th>trained</th>
<th>solved</th><th>grad norm</th><th>staleness</th><th>stale dropped</th></tr></thead><tbody>{rows or '<tr><td colspan="9">no async updates yet</td></tr>'}</tbody></table></div>
<script>
document.querySelectorAll('.plot').forEach(el=>{{
  const m=JSON.parse(el.dataset.meta), S=JSON.parse(el.dataset.series), svg=el.querySelector('svg'), tip=el.querySelector('.tip'), cr=el.querySelector('.cross');
  const lab=x=>m.time?new Date(x*1000).toLocaleTimeString([], {{hour:'2-digit',minute:'2-digit'}}):'step '+x;
  svg.addEventListener('mousemove',e=>{{
    const b=svg.getBoundingClientRect(), vx=(e.clientX-b.left)/b.width*m.w, x=m.x0+(vx-m.L)/(m.w-m.L-m.R)*(m.x1-m.x0);
    let best=null; S.forEach(s=>s.p.forEach(p=>{{if(best===null||Math.abs(p[0]-x)<Math.abs(best-x))best=p[0];}}));
    if(best===null)return;
    const rows=S.map(s=>{{let q=s.p.reduce((a,p)=>Math.abs(p[0]-best)<Math.abs(a[0]-best)?p:a); return `<div><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:var(--c${{s.c}});margin-right:5px"></span>${{s.l}}: <b>${{(+q[1]).toPrecision(4)*1}}</b></div>`}}).join('');
    tip.innerHTML=`<div style="color:var(--fg2)">${{lab(best)}}</div>`+rows; tip.hidden=false;
    const px=m.L+(best-m.x0)/(m.x1-m.x0)*(m.w-m.L-m.R); cr.setAttribute('x1',px); cr.setAttribute('x2',px); cr.setAttribute('visibility','visible');
    const left=px/m.w*b.width; tip.style.left=(left>b.width/2?left-tip.offsetWidth-10:left+10)+'px';
  }});
  svg.addEventListener('mouseleave',()=>{{tip.hidden=true;cr.setAttribute('visibility','hidden');}});
}});
</script>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path(__file__).resolve().parent / "work")
    ap.add_argument("--every", type=float, default=30)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--keep-hours", type=float, default=12, help="hours of samples drawn on the dashboard")
    ap.add_argument("--render", type=Path, default=None, help="render this metrics.jsonl (+ updates.json next to it) and exit")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", default="Async RL cluster")
    a = ap.parse_args()
    if a.render:
        S = [json.loads(l) for l in a.render.read_text().splitlines() if l.strip()]
        uf = a.render.parent / "updates.json"
        U = json.loads(uf.read_text()) if uf.exists() else []
        (a.out or a.render.parent / "dashboard.html").write_text(render(S, U, a.title))
        return
    md = a.work / "monitor"
    md.mkdir(parents=True, exist_ok=True)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(md)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"dashboard: http://127.0.0.1:{a.port}/dashboard.html (files in {md})", flush=True)
    mf, S, prev = md / "metrics.jsonl", [], {"t": 0}
    if mf.exists():
        S = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()][-int(a.keep_hours * 3600 / a.every):]
        prev = S[-1] if S else prev
    while True:
        s = sample(a.work, prev)
        with open(mf, "a") as f:
            f.write(json.dumps(s) + "\n")
        S = (S + [s])[-int(a.keep_hours * 3600 / a.every):]
        prev = s
        U = updates(a.work)
        (md / "updates.json").write_text(json.dumps(U))
        tmp = md / ".dashboard.html"
        tmp.write_text(render(S, U, a.title))
        os.replace(tmp, md / "dashboard.html")
        time.sleep(a.every)


if __name__ == "__main__":
    main()
