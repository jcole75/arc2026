"""Implicit Grid Search Reporting Module.

Generates HTML + JSON reports for the implicit (list-based) grid search
combinations produced by expand_model_configurations in config.

Minimal, dependency-light implementation: pure string templates.
"""

from __future__ import annotations

import datetime
import html
import json
import time
import os
import statistics
from typing import Any


REPORT_DIR = "test_reports"

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def ensure_report_dir(path: str = REPORT_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Simple index builder for test report directories
# ---------------------------------------------------------------------------


def write_reports_index(output_dir: str, title: str = "Augmentation Reports") -> str:
    """Create a minimal index.html in output_dir linking to all *.html reports.

    Returns path to the created index file.
    """
    ensure_report_dir(output_dir)
    try:
        files = [f for f in os.listdir(output_dir) if f.endswith(".html") and f != "index.html"]
        files.sort()
        items = (
            "\n".join(f'<li><a href="{name}">{name}</a></li>' for name in files) or "<li><em>No reports found</em></li>"
        )
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset='utf-8'>
            <title>{title}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ margin-bottom: 8px; }}
                .meta {{ color: #666; margin-bottom: 16px; }}
                ul {{ line-height: 1.7; }}
            </style>
        </head>
        <body>
            <h1>{title}</h1>
            <div class='meta'>Directory: {output_dir}</div>
            <ul>
                {items}
            </ul>
        </body>
        </html>
        """
        index_path = os.path.join(output_dir, "index.html")
        with open(index_path, "w", encoding="utf-8") as fh:
            fh.write(html)
        return index_path
    except Exception:
        # Fallback: best-effort empty index
        index_path = os.path.join(output_dir, "index.html")
        with open(index_path, "w", encoding="utf-8") as fh:
            fh.write("<html><body><p>No reports found.</p></body></html>")
        return index_path


# ---------------------------------------------------------------------------
# Core reporting
# ---------------------------------------------------------------------------


def build_html_report(title: str, run_id: str, combinations: list[dict[str, Any]], output_basename: str) -> str:
    """Build HTML string for grid search results.

    Each element of combinations should contain:
        combination_id, parameters_used (dict), status, duration_sec, score (dict|None), submission_path
    """
    timestamp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    has_repeat_runs = any(isinstance(c.get("repeat_index"), int) for c in combinations)
    has_base_ids = any(
        c.get("base_combination_id") is not None and c.get("base_combination_id") != c.get("combination_id")
        for c in combinations
    )

    # Filter successful scores
    top2_scores = [
        c.get("score", {}).get("top2_score")
        for c in combinations
        if isinstance(c.get("score"), dict)
        and c.get("score", {}).get("top2_score") is not None
        and c.get("status") == "success"
    ]
    top_max_scores = [
        c.get("score", {}).get("top_max_score")
        for c in combinations
        if isinstance(c.get("score"), dict) and c.get("score", {}).get("top_max_score") is not None
    ]
    pix2_scores = [
        c.get("score", {}).get("pixel_acc_top2")
        for c in combinations
        if isinstance(c.get("score"), dict) and c.get("score", {}).get("pixel_acc_top2") is not None
    ]

    best_top2 = f"{max(top2_scores):.4f}" if top2_scores else "N/A"
    worst_top2 = f"{min(top2_scores):.4f}" if top2_scores else "N/A"
    avg_top2 = f"{statistics.mean(top2_scores):.4f}" if top2_scores else "N/A"

    best_top_max = f"{max(top_max_scores):.4f}" if top_max_scores else "N/A"
    worst_top_max = f"{min(top_max_scores):.4f}" if top_max_scores else "N/A"
    avg_top_max = f"{statistics.mean(top_max_scores):.4f}" if top_max_scores else "N/A"

    best_pix2 = f"{max(pix2_scores):.4f}" if pix2_scores else "N/A"
    worst_pix2 = f"{min(pix2_scores):.4f}" if pix2_scores else "N/A"
    avg_pix2 = f"{statistics.mean(pix2_scores):.4f}" if pix2_scores else "N/A"

    total = len(combinations)
    successes = sum(1 for c in combinations if c.get("status") == "success")
    failures = sum(1 for c in combinations if c.get("status") == "failed")

    # Sort combos (successful by descending top2_score first, then failures)
    def sort_key(c):
        score_dict = c.get("score")
        if not isinstance(score_dict, dict) or score_dict.get("top2_score") is None:
            return (1, 0)  # failures last
        return (0, -score_dict.get("top2_score", 0))

    sorted_combos = sorted(combinations, key=sort_key)

    # ---------------- Aggregations (collapsed across levels) ----------------
    def _score_tuple(c: dict[str, Any]) -> tuple[float, float, float, float, float] | None:
        s = c.get("score", {}) if isinstance(c.get("score"), dict) else {}
        if not s:
            return None
        try:
            return (
                float(s.get("top1_score")),
                float(s.get("top2_score")),
                float(s.get("top_max_score")),
                float(s.get("pixel_acc_top1")),
                float(s.get("pixel_acc_top2")),
            )
        except Exception:
            return None

    def _group_and_collapse(rows: list[dict[str, Any]], group_param: str) -> dict[str, dict[str, float]]:
        # Build map from signature->latest combo when self-ensemble enabled
        latest_by_signature: dict[tuple[tuple[str, Any], ...], dict[str, Any]] = {}
        for r in rows:
            params = r.get("parameters_used", {}) or {}
            sig = tuple(sorted(params.items()))
            if params.get("ensembling.enable_self_ensemble") is True:
                # Keep the last (highest combination_id)
                prev = latest_by_signature.get(sig)
                if prev is None or (r.get("combination_id", -1) > prev.get("combination_id", -1)):
                    latest_by_signature[sig] = r
            else:
                # For non-self-ensemble, include all runs with unique signatures
                # but preserve original parameters_used for grouping
                unique_sig = (*sig, ("_run", r.get("combination_id", 0)))
                latest_by_signature[unique_sig] = r

        groups: dict[str, list[tuple[float, float, float, float, float, float]]] = {}
        for r in latest_by_signature.values():
            if r.get("status") != "success":
                continue
            st = _score_tuple(r)
            if not st:
                continue
            params = r.get("parameters_used", {}) or {}
            gval = params.get(group_param)
            if gval is None:
                continue
            dur = float(r.get("duration_sec") or 0.0)
            groups.setdefault(str(gval), []).append((*st, dur))

        # Aggregate means
        out: dict[str, dict[str, float]] = {}
        for key, vals in groups.items():
            if not vals:
                continue
            # Unzip tuples
            t1 = [v[0] for v in vals]
            t2 = [v[1] for v in vals]
            tm = [v[2] for v in vals]
            p1 = [v[3] for v in vals]
            p2 = [v[4] for v in vals]
            du = [v[5] for v in vals]
            out[key] = {
                "avg_top1": statistics.mean(t1),
                "avg_top2": statistics.mean(t2),
                "avg_topmax": statistics.mean(tm),
                "avg_pixel1": statistics.mean(p1),
                "avg_pixel2": statistics.mean(p2),
                "avg_duration": statistics.mean(du),
                "count": float(len(vals)),
            }
        return out

    # Identify common interesting params
    all_params = set()
    for c in combinations:
        for k in c.get("parameters_used") or {}:
            all_params.add(k)
    rows_html = []
    for c in sorted_combos:

        def _label_for(k: str) -> str:
            parts = k.split(".")
            return parts[-2] + "." + parts[-1] if len(parts) >= 2 else parts[-1]

        params_html = (
            "".join(
                f"<div class='param-item'><strong>{_label_for(k)}</strong>=<code>{v}</code></div>"
                for k, v in c.get("parameters_used", {}).items()
            )
            or "<em>None</em>"
        )

        score_dict = c.get("score")
        if isinstance(score_dict, dict):
            top1 = score_dict.get("top1_score")
            top2 = score_dict.get("top2_score")
            top_max = score_dict.get("top_max_score")
            pixel1 = score_dict.get("pixel_acc_top1")
            pixel2 = score_dict.get("pixel_acc_top2")
            num_cases = score_dict.get("num_test_cases")

            score_str = (
                f"""
            <div class='score-details'>
                <div>Top1: {top1:.3f}</div>
                <div>Top2: {top2:.3f}</div>
                <div>TopMax: {top_max:.3f}</div>
                <div>Pixel1: {pixel1:.3f}</div>
                <div>Pixel2: {pixel2:.3f}</div>
                <div>Cases: {num_cases}</div>
            </div>
            """
                if top1 is not None
                else "—"
            )
        else:
            score_str = "—"

        status = c.get("status", "unknown")
        status_class = "status-success" if status == "success" else "status-failed"
        duration = c.get("duration_sec")
        duration_str = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "—"
        combo_id = c.get("combination_id")
        base_id = c.get("base_combination_id")
        repeat_idx = c.get("repeat_index")
        sub_bits: list[str] = []
        if has_base_ids and base_id is not None:
            sub_bits.append(f"base {base_id}")
        if has_repeat_runs and repeat_idx is not None:
            sub_bits.append(f"repeat {repeat_idx + 1}")
        run_identifier = c.get('run_id')
        if run_identifier:
            sub_bits.append(f"run {run_identifier}")
        sub_html = f"<div class='sub-id'>{' · '.join(sub_bits)}</div>" if sub_bits else ""
        run_title_value = c.get('run_title')
        if run_title_value:
            safe_title = html.escape(str(run_title_value))
            sub_html += f"<div class='sub-id'>{safe_title}</div>"
        rows_html.append(f"""
        <tr class='{status_class}'>
            <td>{combo_id}{sub_html}</td>
            <td>{score_str}</td>
            <td>{duration_str}</td>
            <td>{status}</td>
            <td><div class='parameters-cell'>{params_html}</div></td>
            <td><code>{os.path.basename(str(c.get("submission_path") or ""))}</code></td>
        </tr>
        """)

    # Build inline script separately to avoid f-string brace escaping
    # Serialize aggregated data for client-side charts
    import json as _json

    # Auto-detect varying parameters across combinations and aggregate for each
    # Only include parameters that vary across runs (more than one unique value)
    param_values: dict[str, set] = {}
    for c in combinations:
        for k, v in (c.get("parameters_used") or {}).items():
            param_values.setdefault(k, set()).add(str(v))
    varying_params = [k for k, s in param_values.items() if len(s) > 1]

    # Build aggregations for all varying params
    agg_all: dict[str, dict[str, Any]] = {}
    for k in varying_params:
        data = _group_and_collapse(combinations, k)
        if data:
            agg_all[k] = {
                "label": ".".join(k.split(".")[-2:]) if len(k.split(".")) >= 2 else k,
                "groups": data,
            }

    agg_json = _json.dumps({"all": agg_all})

    script_block = """
<script>
// Lightweight charts with Canvas2D, parsing the table
(function(){
  function parseRows(){
    const rows = Array.from(document.querySelectorAll('tbody tr'));
    const out = [];
    for(const tr of rows){
      const tds = tr.querySelectorAll('td');
      if(tds.length < 4) continue;
      const id = (tds[0].textContent||'').trim();
      const scoreBox = tds[1];
      const durTxt = (tds[2].textContent||'').trim();
      const durSec = parseFloat(durTxt.replace(/s$/,'')) || 0;
      const m = {top1:null, top2:null, topmax:null, pix1:null, pix2:null, cases:null};
      scoreBox.querySelectorAll('.score-details div').forEach(div=>{
        const s = div.textContent.trim();
        const [k,v] = s.split(':').map(x=>x.trim());
        if(!k||!v) return;
        const val = parseFloat(v);
        const kk = k.toLowerCase();
        if(kk.startsWith('top1')) m.top1 = val;
        else if(kk.startsWith('top2')) m.top2 = val;
        else if(kk.startsWith('topmax')) m.topmax = val;
        else if(kk.startsWith('pixel1')) m.pix1 = val;
        else if(kk.startsWith('pixel2')) m.pix2 = val;
        else if(kk.startsWith('cases')) m.cases = parseInt(v,10);
      });
      out.push({id, durSec, ...m});
    }
    out.sort((a,b)=>(parseInt(a.id,10)||0)-(parseInt(b.id,10)||0));
    return out;
  }
  function drawAxes(ctx, rect, yMin, yMax){
    const {x,y,w,h} = rect; ctx.save(); ctx.strokeStyle='#ccc'; ctx.lineWidth=1; ctx.strokeRect(x,y,w,h);
    const steps=5; ctx.fillStyle='#666'; ctx.font='10px sans-serif';
    for(let i=0;i<=steps;i++){ const yy=y+h-(h*i/steps); ctx.beginPath(); ctx.moveTo(x,yy); ctx.lineTo(x+w,yy); ctx.stroke();
      const val=(yMin+(yMax-yMin)*i/steps).toFixed(2); ctx.fillText(val, x-28, yy+3); }
    ctx.restore();
  }
  function bar(canvas, labels, values, color){
    const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    const pad={l:40,r:10,t:10,b:28}; const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const min=0, max=Math.max(1, ...values, 1); drawAxes(ctx, area, min, max);
    const n=values.length; const barW=Math.max(8, (area.w/Math.max(1,n))*0.7);
    ctx.fillStyle=color||'#667eea'; ctx.strokeStyle='#556cd6'; ctx.lineWidth=1;
    values.forEach((v,i)=>{ const x=area.x+(i+0.5)*(area.w/n)-barW/2; const h=((v-min)/(max-min||1))*area.h; const y=area.y+area.h-h;
      ctx.fillRect(x,y,barW,h); ctx.strokeRect(x,y,barW,h); ctx.fillStyle='#333'; ctx.font='10px sans-serif'; ctx.textAlign='center';
      ctx.fillText(String(labels[i]), x+barW/2, area.y+area.h+14); ctx.fillStyle=color||'#667eea'; });
  }
  function scatter(canvas, xs, ys, color){
    const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    const pad={l:40,r:10,t:10,b:28}; const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const xMin=Math.min(...xs), xMax=Math.max(...xs); const yMin=0, yMax=Math.max(1, ...ys, 1); drawAxes(ctx, area, yMin, yMax);
    ctx.fillStyle=color||'#e67e22'; const toXY=(xv,yv)=>({ x: area.x + ((xv-xMin)/(xMax-xMin||1))*area.w, y: area.y+area.h - ((yv-yMin)/(yMax-yMin||1))*area.h });
    for(let i=0;i<xs.length;i++){ const p=toXY(xs[i], ys[i]); ctx.beginPath(); ctx.arc(p.x,p.y,4,0,Math.PI*2); ctx.fill(); }
  }
  function grouped(canvas, labels, series, colors, legend){
    const ctx=canvas.getContext('2d'); ctx.clearRect(0,0,canvas.width,canvas.height);
    const pad={l:40,r:10,t:10,b:28}; const area={x:pad.l,y:pad.t,w:canvas.width-pad.l-pad.r,h:canvas.height-pad.t-pad.b};
    const all=series.flat(); const min=0, max=Math.max(1, ...all, 1); drawAxes(ctx, area, min, max);
    const n=labels.length, g=series.length; const groupW=(area.w/Math.max(1,n))*0.8; const barW=Math.max(6, groupW/Math.max(1,g));
    for(let i=0;i<n;i++){ const baseX=area.x+(i+0.5)*(area.w/n)-groupW/2; for(let j=0;j<g;j++){ const v=series[j][i]; const h=((v-min)/(max-min||1))*area.h;
        const x=baseX+j*barW; const y=area.y+area.h-h; ctx.fillStyle=colors[j%colors.length]; ctx.fillRect(x,y,barW,h); }
      ctx.fillStyle='#333'; ctx.font='10px sans-serif'; ctx.textAlign='center'; ctx.fillText(String(labels[i]), baseX+groupW/2, area.y+area.h+14); }
    // legend
    let lx=area.x+area.w-110, ly=area.y+6; for(let k=0;k<legend.length;k++){ ctx.fillStyle=colors[k%colors.length]; ctx.fillRect(lx, ly+k*14,10,10);
      ctx.fillStyle='#333'; ctx.fillText(legend[k], lx+14, ly+9+k*14); }
  }
  function init(){
    const d=parseRows(); if(!d.length) return; const labels=d.map(x=>x.id), top2=d.map(x=>x.top2||0), topmax=d.map(x=>x.topmax||0), dur=d.map(x=>x.durSec||0), pix1=d.map(x=>x.pix1||0), pix2=d.map(x=>x.pix2||0);
    bar(document.getElementById('chartTop2Bar'), labels, top2, '#667eea');
    scatter(document.getElementById('chartDurScatter'), dur, top2, '#e67e22');
    grouped(document.getElementById('chartTopCompare'), labels, [top2, topmax], ['#4caf50','#03a9f4'], ['Top-2','Top-Max']);
    bar(document.getElementById('chartPix2Bar'), labels, pix2, '#9c27b0');
    grouped(document.getElementById('chartPixCompare'), labels, [pix1, pix2], ['#ff9800','#9c27b0'], ['Pixel-1','Pixel-2']);

    // Aggregated charts (automatic for all varying parameters)
    const agg = __AGG_JSON__;
    const aggWrap = document.getElementById('aggSections');
    if (agg && agg.all && aggWrap){
      const colorPalette = ['#2ecc71','#03a9f4','#9c27b0','#ff9800','#667eea','#e67e22'];
      Object.keys(agg.all).forEach((paramKey, idx) => {
        const entry = agg.all[paramKey];
        const label = entry.label || paramKey;
        const groups = entry.groups || {};
        const block = document.createElement('div');
        block.className = 'chart-card';
        block.style.cssText = 'background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;';
        const title = document.createElement('div');
        title.style.cssText = 'font-weight:600;margin:2px 0 8px;';
        title.textContent = label + ' (avg Top-2)';
        block.appendChild(title);
        const canvas = document.createElement('canvas'); canvas.width=520; canvas.height=240; block.appendChild(canvas);
        const tw = document.createElement('div'); tw.className='table-wrapper';
        const table = document.createElement('table'); table.style.cssText='width:100%; border-collapse:collapse;';
        table.innerHTML = '<thead><tr><th>'+label+'</th><th>Top1</th><th>Top2</th><th>TopMax</th><th>Pixel1</th><th>Pixel2</th><th>Duration(s)</th><th>N</th></tr></thead><tbody></tbody>';
        tw.appendChild(table); block.appendChild(tw); aggWrap.appendChild(block);
        const keysRaw = Object.keys(groups);
        const numeric = keysRaw.every(k => !isNaN(Number(k)));
        const keys = numeric ? keysRaw.map(Number).sort((a,b)=>a-b) : keysRaw.sort();
        const vals = keys.map(k => groups[String(k)].avg_top2 || 0);
        bar(canvas, keys, vals, colorPalette[idx % colorPalette.length]);
        const tbody = table.querySelector('tbody');
        keys.forEach(k => { const m = groups[String(k)]; const tr = document.createElement('tr');
          tr.innerHTML = `<td>${k}</td><td>${(m.avg_top1||0).toFixed(3)}</td><td>${(m.avg_top2||0).toFixed(3)}</td><td>${(m.avg_topmax||0).toFixed(3)}</td><td>${(m.avg_pixel1||0).toFixed(3)}</td><td>${(m.avg_pixel2||0).toFixed(3)}</td><td>${(m.avg_duration||0).toFixed(1)}</td><td>${(m.count||0)}</td>`;
          tbody.appendChild(tr);
        });
      });
    }
  }
  try{ init(); }catch(e){ console && console.warn && console.warn('Chart init failed', e); }
})();
</script>
"""
    # Safely inject JSON without interfering with JS braces in the template
    script_block = script_block.replace("__AGG_JSON__", agg_json)

    html = f"""<!DOCTYPE html>
<html lang='en'>
<head>
<meta charset='UTF-8'/>
<title>Grid Search Results - {title}</title>
<style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#f5f5f7; margin:0; padding:20px; }}
.container {{ max-width:1400px; margin:0 auto; background:#fff; padding:30px; border-radius:12px; box-shadow:0 4px 12px rgba(0,0,0,0.07); }}
h1 {{ margin:0 0 10px; }}
.subtitle {{ color:#666; margin:4px 0 12px; }}
.stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; margin:25px 0; }}
.card {{ background:linear-gradient(135deg,#667eea,#764ba2); color:#fff; padding:16px 18px; border-radius:10px; }}
.card h3 {{ margin:0 0 10px; font-size:1.05em; letter-spacing:0.5px; }}
.metric {{ display:flex; justify-content:space-between; font-size:0.9em; margin:4px 0; }}
.table-wrapper {{ overflow-x:auto; }}
.table-wrapper table {{ width:100%; border-collapse:collapse; }}
th, td {{ padding:8px 10px; font-size:0.8em; }}
th {{ background:#222; color:#fff; position:sticky; top:0; }}
tr:nth-child(even) {{ background:#fafafa; }}
.status-success td {{ border-left:4px solid #2ecc71; }}
.status-failed td {{ border-left:4px solid #e74c3c; }}
.parameters-cell {{ display:flex; flex-wrap:wrap; gap:4px; }}
.param-item {{ background:#eef1f7; padding:2px 6px; border-radius:4px; }}
.score-details {{ font-size:0.75em; line-height:1.2; }}
.score-details div {{ margin:1px 0; }}
.sub-id {{ font-size:0.7em; color:#777; }}
footer {{ margin-top:40px; text-align:center; font-size:0.75em; color:#777; }}
</style>
</head>
<body>
<div class='container'>
  <h1>🔍 Grid Search Results</h1>
  <div class='subtitle'>Report ID: {run_id}</div>
  <div class='subtitle'>Generated: {timestamp}</div>
  <div class='stats-grid'>
    <div class='card'>
      <h3>Overview</h3>
      <div class='metric'><span>Total Combinations</span><span>{total}</span></div>
      <div class='metric'><span>Successes</span><span>{successes}</span></div>
      <div class='metric'><span>Failures</span><span>{failures}</span></div>
      <div class='metric'><span>Success Rate</span><span>{(successes / total * 100 if total else 0):.1f}%</span></div>
    </div>
    <div class='card'>
      <h3>Top-2 Scores</h3>
      <div class='metric'><span>Best</span><span>{best_top2}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_top2}</span></div>
      <div class='metric'><span>Average</span><span>{avg_top2}</span></div>
    </div>
    <div class='card'>
      <h3>Top-Max Scores</h3>
      <div class='metric'><span>Best</span><span>{best_top_max}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_top_max}</span></div>
      <div class='metric'><span>Average</span><span>{avg_top_max}</span></div>
    </div>
    <div class='card'>
      <h3>Pixel Acc (Top-2)</h3>
      <div class='metric'><span>Best</span><span>{best_pix2}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_pix2}</span></div>
      <div class='metric'><span>Average</span><span>{avg_pix2}</span></div>
    </div>
  </div>
  <h2 style="margin-top:28px;">📈 Visualizations</h2>
  <div class="charts" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px;margin:14px 0 24px;align-items:start;">
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Top-2 Score by Run</div>
      <canvas id="chartTop2Bar" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Duration vs Top-2 (scatter)</div>
      <canvas id="chartDurScatter" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Top-Max vs Top-2 (comparison)</div>
      <canvas id="chartTopCompare" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Pixel-2 by Run</div>
      <canvas id="chartPix2Bar" width="520" height="260"></canvas>
    </div>
    <div class="chart-card" style="background:#fafafa;border:1px solid #eee;border-radius:10px;padding:12px;">
      <div style="font-weight:600;margin:2px 0 8px;">Pixel-1 vs Pixel-2 (comparison)</div>
      <canvas id="chartPixCompare" width="520" height="260"></canvas>
    </div>
  </div>
  <h2 style="margin-top:28px;">📊 Aggregations (Collapsed Across Levels)</h2>
  <div id="aggSections" class="charts" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px;margin:14px 0 24px;align-items:start;"></div>
  <div class='table-wrapper'>
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Score</th><th>Duration</th><th>Status</th><th>Parameters</th><th>Submission</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
  <footer>Implicit Grid Search Report · {timestamp}</footer>
{script_block}
</body></html>"""
    return html


def write_reports(title: str, run_id: str, combinations: list[dict[str, Any]], output_prefix: str) -> dict[str, str]:
    ensure_report_dir()
    html = build_html_report(title, run_id, combinations, output_prefix)
    # Include run_id in filenames to avoid overwriting and improve traceability
    html_path = os.path.join(REPORT_DIR, f"{output_prefix}_{run_id}.html")
    json_path = os.path.join(REPORT_DIR, f"{output_prefix}_{run_id}.json")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "title": title,
                "run_id": run_id,
                "generated": datetime.datetime.utcnow().isoformat(),
                "combinations": combinations,
            },
            f,
            indent=2,
        )
    return {"html": html_path, "json": json_path}


# ---------------------------------------------------------------------------
# Simple metric extraction from run logs
# ---------------------------------------------------------------------------


def find_latest_run_log(within_seconds: float = 3600) -> str | None:
    from .config import get_run_logs_dir  # local import to avoid cycles

    logs_dir = get_run_logs_dir()
    if not os.path.isdir(logs_dir):
        return None
    now = datetime.datetime.utcnow().timestamp()
    candidates = []
    for fn in os.listdir(logs_dir):
        if not fn.endswith(".json"):
            continue
        full = os.path.join(logs_dir, fn)
        try:
            mtime = os.path.getmtime(full)
        except OSError:
            continue
        if now - mtime <= within_seconds:
            candidates.append((mtime, full))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def extract_score_from_latest_run() -> float | None:
    path = find_latest_run_log()
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Heuristic fields to try
        for key in ("final_score", "best_score", "overall_score"):
            if key in data and isinstance(data[key], (int, float)):
                return float(data[key])
        # Nested possibilities
        overall = data.get("overall_stats") or data.get("overall") or {}
        for k in ("validation_success_rate", "parsing_success_rate"):
            if k in overall and isinstance(overall[k], (int, float)):
                return float(overall[k])
    except Exception:
        return None
    return None


def extract_scoring_summary_from_latest_run(
    min_mtime: float | None = None,
    wait_seconds: float = 10.0,
    poll_interval: float = 0.5,
) -> dict[str, Any] | None:
    deadline = time.time() + max(wait_seconds, 0)
    last_path: str | None = None
    while True:
        path = find_latest_run_log()
        if path:
            try:
                if min_mtime is not None and os.path.getmtime(path) <= min_mtime:
                    path = None
                else:
                    last_path = path
            except OSError:
                path = None
        if not path:
            if time.time() >= deadline:
                return None
            time.sleep(poll_interval)
            continue
        try:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            if time.time() >= deadline:
                return None
            time.sleep(poll_interval)
            continue
        if data.get('status') != 'completed':
            if time.time() >= deadline:
                return None
            time.sleep(poll_interval)
            continue
        scoring = data.get('scoring_results') or {}
        overall = scoring.get('overall_stats') or data.get('overall_stats')
        submission_path = (data.get('submission_path')
                           or data.get('config', {}).get('SUBMISSION_PATH')
                           or data.get('SUBMISSION_PATH'))
        if overall:
            return {
                'overall_stats': overall,
                'run_id': data.get('run_id'),
                'run_title': data.get('run_title'),
                'submission_path': submission_path,
            }
        if time.time() >= deadline:
            return None
        time.sleep(poll_interval)


def calculate_arc_scores(submission_path: str, solution_path: str | None = None) -> dict[str, Any]:
    """Calculate ARC evaluation scores from submission file.

    Returns:
        Dict with keys: top1_score, top2_score, pixel_acc_top1, pixel_acc_top2, num_test_cases
    """
    if not os.path.exists(submission_path):
        return {"error": "Submission file not found"}

    # Default solution paths
    if solution_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        solution_path = os.path.join(base_dir, "data", "arc-agi-1_evaluation_solutions.json")

    if not os.path.exists(solution_path):
        return {"error": "Solution file not found"}

    try:
        # Load submission and solutions
        with open(submission_path) as f:
            submission = json.load(f)
        with open(solution_path) as f:
            solutions = json.load(f)

        # Create mapping from task_N format to hex IDs if needed
        task_id_mapping = {}
        if any(key.startswith("task_") for key in submission):
            # Load challenges file to get ordered hex IDs
            challenges_path = solution_path.replace("_solutions.json", "_challenges.json")
            if os.path.exists(challenges_path):
                with open(challenges_path) as f:
                    challenges = json.load(f)
                sorted_hex_ids = sorted(challenges)

                for i, hex_id in enumerate(sorted_hex_ids, 1):
                    task_key = f"task_{i}"
                    task_id_mapping[task_key] = hex_id

        # Initialize counters
        top1_correct = 0
        top2_correct = 0
        pixel_acc_top1_total = 0
        pixel_acc_top2_total = 0
        total_pixels = 0
        num_test_cases = 0

        for task_id, task_predictions in submission.items():
            # Map task_N format to hex ID if needed
            actual_task_id = task_id_mapping.get(task_id, task_id)

            if actual_task_id not in solutions:
                continue

            expected_outputs = solutions[actual_task_id]

            for test_idx, test_predictions in enumerate(task_predictions):
                if test_idx >= len(expected_outputs):
                    continue

                expected = expected_outputs[test_idx]
                num_test_cases += 1

                # Get top 2 attempts
                attempt1 = test_predictions.get("attempt_1", [])
                attempt2 = test_predictions.get("attempt_2", [])

                # Check exact matches
                top1_match = attempt1 == expected
                top2_match = (attempt1 == expected) or (attempt2 == expected)

                if top1_match:
                    top1_correct += 1
                if top2_match:
                    top2_correct += 1

                # Calculate pixel accuracy
                if attempt1 and expected:
                    pixels_correct_1 = calculate_pixel_accuracy(attempt1, expected)
                    pixel_acc_top1_total += pixels_correct_1

                if attempt2 and expected:
                    pixels_correct_2 = max(
                        calculate_pixel_accuracy(attempt1, expected), calculate_pixel_accuracy(attempt2, expected)
                    )
                    pixel_acc_top2_total += pixels_correct_2

                if expected:
                    total_pixels += count_pixels(expected)

        # Calculate final scores
        top1_score = top1_correct / num_test_cases if num_test_cases > 0 else 0
        top2_score = top2_correct / num_test_cases if num_test_cases > 0 else 0
        pixel_acc_top1 = pixel_acc_top1_total / total_pixels if total_pixels > 0 else 0
        pixel_acc_top2 = pixel_acc_top2_total / total_pixels if total_pixels > 0 else 0

        return {
            "top1_score": top1_score,
            "top2_score": top2_score,
            "pixel_acc_top1": pixel_acc_top1,
            "pixel_acc_top2": pixel_acc_top2,
            "num_test_cases": num_test_cases,
        }

    except Exception as e:
        return {"error": f"Failed to calculate scores: {e!s}"}


def calculate_pixel_accuracy(predicted, expected):
    """Calculate number of pixels that match between predicted and expected grids."""
    if not predicted or not expected:
        return 0

    correct_pixels = 0

    for i in range(min(len(predicted), len(expected))):
        pred_row = predicted[i] if i < len(predicted) else []
        exp_row = expected[i] if i < len(expected) else []

        for j in range(min(len(pred_row), len(exp_row))):
            if pred_row[j] == exp_row[j]:
                correct_pixels += 1

    return correct_pixels


def count_pixels(grid):
    """Count total pixels in a grid."""
    if not grid:
        return 0
    return sum(len(row) for row in grid)


__all__ = ["extract_score_from_latest_run", "write_reports"]
