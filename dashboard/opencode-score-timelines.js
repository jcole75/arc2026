/* Host-scored checkpoint timelines. No model requests or query labels here. */
(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  const escape = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const colors = ['#7dd3fc','#fbbf24','#a78bfa','#6ee7b7','#fb7185','#f0abfc','#fb923c','#cbd5e1','#2dd4bf','#ffffff'];
  let payload = {series: [], notes: []}, hidden = new Set(), legendKey = '';
  const finite = v => v !== null && v !== '' && Number.isFinite(Number(v));
  function normalized(series, attempt) {
    const denominator = Number(series.panel_task_count);
    if (!(denominator > 0)) return [];
    return (series.points || []).filter(p => finite(p.seconds) && Number(p.seconds) >= 0 && finite(p['top'+attempt+'_points']))
      .map(p => ({...p, seconds:Number(p.seconds), value:Number(p['top'+attempt+'_points']), percent:100*Number(p['top'+attempt+'_points'])/denominator}))
      .filter(p => p.percent >= 0 && p.percent <= 100).sort((a,b) => a.seconds-b.seconds);
  }
  function render() {
    const attempt = byId('score-timeline-attempt').value;
    const hardware = byId('score-timeline-hardware').value;
    const range = byId('score-timeline-range').value;
    const series = (payload.series || []).map((s,i) => ({...s, color:colors[i%colors.length]}));
    const key = JSON.stringify(series.map(s => [s.id,s.label,s.hardware]));
    if (key !== legendKey) {
      byId('score-timeline-legend').innerHTML = series.map(s => `<label><input type="checkbox" data-series="${escape(s.id)}" ${hidden.has(s.id)?'':'checked'}><span class="score-legend-swatch" style="background:${s.color}"></span>${escape(s.label)} · ${escape(s.hardware)}</label>`).join('');
      legendKey = key;
    }
    const visible = series.filter(s => !hidden.has(s.id) && (hardware==='all' || String(s.hardware).toLowerCase().includes(hardware.toLowerCase()))).map(s => ({...s, data:normalized(s,attempt)}));
    const times = visible.flatMap(s => s.data.map(p => p.seconds));
    const maximum = range==='all' ? Math.max(60,...times,...visible.map(s => finite(s.elapsed_seconds)?Number(s.elapsed_seconds):0)) : Number(range)*60;
    const xmax = range==='all' ? Math.ceil(maximum/300)*300 : maximum;
    const W=1000,H=365,L=60,R=24,T=24,B=48,PW=W-L-R,PH=H-T-B;
    const x = sec => L+sec/xmax*PW, y = percent => T+(100-percent)/100*PH;
    let svg = `<svg class="score-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Historical task-macro top ${attempt} score percentage by startup-inclusive minutes"><title>Historical task-macro top ${attempt} score versus elapsed minutes</title><defs><clipPath id="score-timeline-clip"><rect x="${L}" y="${T}" width="${PW}" height="${PH}"/></clipPath></defs>`;
    for(let v=0;v<=100;v+=20) svg+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="#2a394b"/><text x="${L-10}" y="${y(v)+5}" text-anchor="end">${v}%</text>`;
    for(let i=0;i<=6;i++){const sec=i*xmax/6;svg+=`<text x="${x(sec)}" y="${H-24}" text-anchor="middle">${(sec/60).toFixed(xmax<1800?1:0)}</text>`;}
    svg+=`<text x="${L+PW/2}" y="${H-3}" text-anchor="middle">Elapsed minutes, including startup</text><g clip-path="url(#score-timeline-clip)">`;
    for(const s of visible){
      const pts=s.data;
      if(!pts.length) continue;
      if(pts.length>1 && s.history_available!==false){
        let d=`M ${x(pts[0].seconds)} ${y(pts[0].percent)}`;
        for(const p of pts.slice(1))d+=` H ${x(p.seconds)} V ${y(p.percent)}`;
        const last=pts[pts.length-1];
        if(finite(s.elapsed_seconds)&&Number(s.elapsed_seconds)>=last.seconds)d+=` H ${x(Number(s.elapsed_seconds))}`;
        svg+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.5" ${String(s.hardware).includes('L4')?'stroke-dasharray="8 4"':''}/>`;
      }
      for(const p of pts.filter(p=>p.seconds<=xmax)){
        const tip=`${s.label} · ${s.hardware}: ${(p.seconds/60).toFixed(2)} min · ${p.value.toFixed(2)}/${s.panel_task_count} (${p.percent.toFixed(1)}%)${p.completed_tasks==null?'':` · ${p.completed_tasks} tasks returned`}`;
        svg+=`<circle cx="${x(p.seconds)}" cy="${y(p.percent)}" r="3.5" fill="${s.color}" tabindex="0" aria-label="${escape(tip)}" data-tip="${escape(tip)}"><title>${escape(tip)}</title></circle>`;
      }
    }
    svg+='</g></svg>';
    byId('score-timeline-chart').innerHTML = visible.some(s=>s.data.length)?svg:'<p class="muted">No timed solve-score checkpoints yet for this selection. Teacher output is not an ARC score.</p>';
    const note = (payload.notes||[]).map(n=>typeof n==='string'?n:JSON.stringify(n)).join(' ');
    byId('score-timeline-status').textContent=note || 'Score checkpoints refresh automatically.';
    byId('score-timeline-details').innerHTML=visible.map(s=>`<h3>${escape(s.label)} · ${escape(s.hardware)}</h3><p class="score-note">${escape(s.status)} · ${escape(s.basis||'Recorded score checkpoints')} · ${s.panel_task_count} tasks / ${s.query_count??'—'} queries</p><table><thead><tr><th>Elapsed min</th><th>Top 1 points</th><th>Top 2 points</th><th>Tasks returned</th></tr></thead><tbody>${(s.points||[]).map(p=>`<tr><td>${finite(p.seconds)?(Number(p.seconds)/60).toFixed(2):'—'}</td><td>${finite(p.top1_points)?Number(p.top1_points).toFixed(2):'—'}</td><td>${finite(p.top2_points)?Number(p.top2_points).toFixed(2):'—'}</td><td>${p.completed_tasks??'—'}</td></tr>`).join('')}</tbody></table>`).join('');
  }
  function redraw(){if(typeof preserveRefreshViewport==='function')preserveRefreshViewport(render);else render();}
  for(const id of ['score-timeline-attempt','score-timeline-range','score-timeline-hardware'])byId(id).addEventListener('change',redraw);
  byId('score-timeline-legend').addEventListener('change',e=>{const id=e.target.dataset.series;if(!id)return;e.target.checked?hidden.delete(id):hidden.add(id);redraw();});
  for(const event of ['pointerover','focusin'])byId('score-timeline-chart').addEventListener(event,e=>{if(e.target.dataset.tip)byId('score-timeline-readout').textContent=e.target.dataset.tip;});
  async function poll(){try{const r=await fetch('/api/score-timelines',{cache:'no-store',signal:AbortSignal.timeout(30000)});if(!r.ok)throw Error('HTTP '+r.status);payload=await r.json();redraw();}catch(e){byId('score-timeline-status').textContent='Score timeline refresh unavailable; any displayed points are the previous observation.';}finally{setTimeout(poll,15000);}}
  poll();
})();
