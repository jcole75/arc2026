/* Recent, output-weighted GH200 score checkpoints. Query labels stay host-side. */
(function () {
  'use strict';
  const byId = id => document.getElementById(id);
  const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const palette = {
    swift:'#38bdf8', base:'#f97316', swift_clean:'#c084fc',
    prompt_short:'#7dd3fc', prompt_legacy_repeat:'#fbbf24',
    prompt_short_stripped:'#fb7185', control_c15_repeat:'#6ee7b7',
    prompt_stripped_repeat:'#a78bfa', swift_nvfp4_vllm:'#f0abfc',
    repetition_guard_c15:'#bef264',
    repetition_guard24_c15:'#4ade80',
    visible_sjf_c15:'#facc15', generic_dsl_c15:'#fb923c',
    visible_sjf_seed2_c15:'#fde047', challenge_seed2_c15:'#34d399',
    identified_loop_recovery_c15:'#f472b6',
    challenge_seed3_c15:'#2dd4bf', visible_sjf_seed3_c15:'#eab308',
    tool_visibility_control_c15:'#94a3b8', tool_visibility_pruned_c15:'#f87171',
    clean_control_repeat_c15:'#a3e635',
    passive_prompt_control_c15:'#60a5fa',
    passive_capture_treatment_c15:'#f472b6',
    inline_feedback_control_c15:'#93c5fd',
    inline_feedback_treatment_c15:'#facc15',
    native_continue_control_c15:'#7dd3fc',
    native_continue_treatment_c15:'#fb7185',
    rescue_off_c15:'#94a3b8', rescue_on_c15:'#22d3ee', rescue_only_c15:'#f59e0b',
    onoff_off_seed15:'#cbd5e1', onoff_on_seed15:'#06b6d4',
    onoff_on_seed16:'#0ea5e9', onoff_off_seed16:'#64748b',
    transfer_on_seed17:'#10b981', transfer_off_seed17:'#9ca3af',
    transfer_off_seed18:'#6b7280', transfer_on_seed18:'#34d399',
    user_system_prompt_c15:'#f43f5e',
    allocation_challenge_seed17:'#22c55e', allocation_random_seed17:'#a3e635',
    allocation_reverse_random_seed18:'#14b8a6', allocation_challenge_seed18:'#84cc16',
    allocation_challenge_seed19:'#65a30d',
    allocation_multi_only_preserve12_seed18:'#38bdf8',
    multi_only_compact_skill_seed18:'#e879f9',
    allocation_multi_only_preserve12_seed19:'#22d3ee',
    second_guess_diff_30min_seed20:'#c084fc',
  };
  let arms = [], hidden = new Set(), legendKey = '', initialized = false, observedUnix = null;
  let showAllRecent = false, showAllLeaderboard = false;
  let evaluations = [], trainingStatus = null;
  const finite = value => value !== null && value !== undefined && value !== '' &&
    Number.isFinite(Number(value)) ? Number(value) : null;
  const elapsed = arm => finite(arm.elapsed_seconds);
  const rate = arm => {
    const seconds=elapsed(arm), hits=finite(arm.top2_hits);
    return seconds>0 && hits!==null ? hits*3600/seconds : null;
  };
  const score = (arm, attempt) => {
    const hits=finite(arm['top'+attempt+'_hits']);
    if (!arm.score_consistent || hits===null || !Number.isInteger(hits)) return '—';
    return `${hits}/${arm.query_count} (${(100*hits/arm.query_count).toFixed(1)}%)`;
  };
  const duration = arm => elapsed(arm)>0 ? `${(elapsed(arm)/60).toFixed(1)} min` : '—';
  const throughput = arm => !arm.score_sealed || rate(arm)===null ? '—' : `${rate(arm).toFixed(1)} outputs/h`;
  const runLabel = (arm, started='') => `<a class="run-title result-run-link" href="#running-now-heading" data-result-arm="${escape(arm.arm)}" title="Open task results and traces for ${escape(arm.run_id)}">${escape(arm.title)}</a>${started?`<span class="run-date-mobile">${escape(started)}</span>`:''}<span class="run-id">${escape(arm.run_id)}</span>`;
  const statusLabel = arm => {
    if (arm.status==='running') return '<span class="status-live">Running · provisional</span>';
    if (arm.status==='queued') return '<span class="status-live">Queued</span>';
    if (arm.score_sealed) return '<span class="status-sealed">Sealed · full budget</span>';
    if (arm.status==='infrastructure_failure') return '<span class="status-failed">Failed · incomplete</span>';
    if (arm.status==='budget_censored') return 'Finished · seal unverified';
    return escape(arm.status);
  };
  function renderEvaluations() {
    const current = evaluations.find(run => run.current) || evaluations[0];
    const armScore = arm => (arm.comparison_eligible === false && !arm.score_valid) || arm.top2_hits == null ||
      ['queued','starting_server','stopped','failed','invalid'].includes(arm.status)
      ? '—' : `${arm.top2_hits}/${arm.query_count}`;
    const armState = arm => arm.status==='complete' && arm.comparison_phase==='failed'
      ? 'Finished · comparison check failed' : ({complete:'Finished', running:'Still running · provisional',
      queued:'Queued', starting_server:'Starting / acceptance checks',
      stopped:'Stopped · no accepted score', failed:'Failed', invalid:'Invalid comparison'}[arm.status] || arm.status);
    const date = run => run.started_unix ? new Date(run.started_unix*1000).toLocaleString(undefined,
      {month:'short',day:'numeric',hour:'numeric',minute:'2-digit'}) : '';
    const link = (run,arm) => `<a href="#running-now-heading" data-result-arm="${escape(arm.arm)}">${escape(run.run_label)} · ${escape(arm.model_label)}</a>`;
    byId('recent-results-explanation').textContent = 'Latest evaluations on the same public holdout30: 30 tasks, 50 test outputs. Scores count exact correct outputs. Finished and running arms are shown separately. Invalid comparisons do not establish whether RL helped.';
    byId('recent-results-snapshot').innerHTML =
      (trainingStatus ? `<div class="notice warn" style="flex-basis:100%"><strong>${escape(trainingStatus.title)}</strong><p>${escape(trainingStatus.explanation)}</p></div>` : '') +
      current.arms.map(arm => `<div class="card"><strong>${link(current,arm)}</strong>`+
        `<div class="snapshot-score">${armScore(arm)} correct outputs</div><p>${escape(armState(arm))}</p>`+
        `<p>${arm.status==='complete'?`${duration(arm)} fully charged`:'Final score pending'}`+
        `${arm.execution_coverage?.administrative_returned_outputs!=null?` · ${arm.execution_coverage.administrative_returned_outputs}/${arm.query_count} output receipts`:''}</p>`+
        `${arm.adapter_effect_status==='PASS'&&arm.model_label==='RL checkpoint74'?'<p>Trained-weight activation check passed.</p>':''}</div>`).join('') +
      `<p style="flex-basis:100%">${escape(current.conclusion)}${current.title.includes('checkpoint74')?` ${escape(current.run_label)} is the experiment number; checkpoint74 is the saved model being tested. The base is repeated with matching adapter-enabled serving settings.`:''}</p>`;
    const shown=showAllRecent?evaluations:evaluations.slice(0,6);
    byId('recent-results-toggle').hidden=evaluations.length<=6;
    byId('recent-results-toggle').textContent=showAllRecent?'Show fewer experiments':`Show all ${evaluations.length} experiments`;
    byId('recent-results-toggle').setAttribute('aria-expanded',String(showAllRecent));
    byId('recent-results-table').innerHTML='<table class="recent-results-table"><thead><tr><th>Experiment</th><th>Models and exact scores</th><th>State / interpretation</th></tr></thead><tbody>'+
      shown.map(run=>`<tr class="${run.current?'current-run':''}"><td><strong>${escape(run.run_label)} · ${escape(run.title)}</strong><span class="muted small" style="display:block">${escape(date(run))}</span></td>`+
        `<td>${run.arms.map(arm=>`<p>${link(run,arm)}: <strong>${armScore(arm)}</strong> · ${escape(armState(arm))}</p>`).join('')}</td>`+
        `<td>${escape(run.conclusion)}</td></tr>`).join('')+'</tbody></table>';
    const completed=evaluations.find(run=>run.status==='complete'&&run.arms.every(arm=>arm.comparison_eligible===true));
    byId('recent-leaderboard-heading').textContent='Latest completed comparison';
    byId('recent-leaderboard-toggle').hidden=true;
    byId('recent-leaderboard-table').innerHTML=completed?
      `<p><strong>${escape(completed.run_label)} · ${escape(completed.title)}</strong>: `+
      completed.arms.map(arm=>`${escape(arm.model_label)} <strong>${armScore(arm)}</strong> (${duration(arm)})`).join(' versus ')+
      `.</p><p>${escape(completed.conclusion)}${completed.run_id!==current.run_id?' This earlier result is separate from the current matched comparison.':''}</p>`:
      '<p>No completed, accepted matched comparison yet.</p>';
    byId('recent-results-status').textContent=`Updated ${observedUnix?new Date(observedUnix*1000).toLocaleTimeString():'time unknown'}. Full task traces remain available through each model link. Public development panel, not an untouched final test.`;
  }
  function renderResults() {
    if (evaluations.length) {renderEvaluations();return;}
    // Recent work can legitimately move between fixed 30-task panels with
    // different numbers of test outputs.  Keep all panel-bound 30-task runs
    // visible, while ranking only the cohort matched to the current/newest run.
    const recent = arms.filter(a => a.panel_sha256 && a.task_count===30 && finite(a.query_count)>0)
      .sort((a,b) => (finite(b.started_unix)||0)-(finite(a.started_unix)||0));
    const reference = recent.find(a => a.status === 'running') || recent[0];
    const panel = reference?.panel_sha256;
    const cohort = arms.filter(a => panel && a.panel_sha256===panel &&
      a.task_count===reference.task_count && a.query_count===reference.query_count);
    if (!recent.length) {
      byId('recent-results-snapshot').innerHTML='<div class="card">No matching public-evaluation run receipts yet.</div>';
      byId('recent-results-table').innerHTML='<p class="muted">No matching public-evaluation run receipts yet.</p>';
      byId('recent-leaderboard-table').innerHTML='<p class="muted">No comparable sealed scores yet.</p>';
      byId('recent-results-status').textContent='Awaiting a panel-bound host score.';
      return;
    }
    const date = arm => arm.started_unix ? new Date(Number(arm.started_unix)*1000).toLocaleString(undefined,
      {month:'short',day:'numeric',hour:'numeric',minute:'2-digit'}) : '—';
    const recentLimit=6, leaderboardLimit=5;
    byId('recent-results-toggle').hidden=recent.length<=recentLimit;
    byId('recent-results-toggle').textContent=showAllRecent?'Show fewer recent runs':`Show all ${recent.length} recent runs`;
    byId('recent-results-toggle').setAttribute('aria-expanded',String(showAllRecent));
    byId('recent-results-table').innerHTML='<table class="recent-results-table recent-run-table"><thead><tr>'+
      '<th class="col-started">Started</th><th class="col-run">Run</th><th class="col-top2 numeric">Kaggle top 2 outputs</th><th class="col-status">Status</th><th class="col-top1 numeric">Kaggle top 1 outputs</th><th class="col-returned numeric">Returned</th><th class="col-time numeric">Charged time</th><th class="col-rate numeric">Correct outputs/h</th></tr></thead><tbody>'+
      (showAllRecent?recent:recent.slice(0,recentLimit)).map(a => `<tr class="${a.status==='running'?'current-run':''}"><td class="col-started">${escape(date(a))}</td>`+
        `<td class="col-run">${runLabel(a,date(a))}</td><td class="col-top2 numeric score-primary">${score(a,2)}</td><td class="col-status">${statusLabel(a)}</td><td class="col-top1 numeric">${score(a,1)}</td>`+
        `<td class="col-returned numeric">${Number(a.complete_tasks)||0}/${a.task_count}</td>`+
        `<td class="col-time numeric">${duration(a)}</td><td class="col-rate numeric">${throughput(a)}</td></tr>`).join('')+'</tbody></table>';
    const ranked = cohort.filter(a => a.leaderboard_eligible === true &&
      a.score_sealed && a.score_consistent &&
      Number.isInteger(Number(a.top2_hits)) && elapsed(a)>0)
      .sort((a,b) => rate(b)-rate(a) || Number(b.top2_hits)-Number(a.top2_hits) ||
        (finite(b.started_unix)||0)-(finite(a.started_unix)||0));
    const latest = recent.find(a => a.status === 'running') ||
      recent.find(a => a.status !== 'queued') || recent[0], best = ranked[0];
    byId('recent-results-snapshot').innerHTML =
      `<div class="card"><strong>${latest.status === 'running' ? 'Current run' : 'Latest run'} · ${escape(date(latest))}</strong>`+
      `<div>${escape(latest.title)}</div><div class="snapshot-score">${score(latest,2)}</div>`+
      `<div>${statusLabel(latest)} · ${Number(latest.complete_tasks)||0}/${latest.task_count} tasks returned</div></div>`+
      (best ? `<div class="card"><strong>Best sealed rate on current panel</strong>`+
        `<div>${escape(best.title)}</div><div class="snapshot-score">${score(best,2)} · ${rate(best).toFixed(1)} outputs/h</div>`+
        `<div>${duration(best)} charged · ${escape(best.seed??'seed unspecified')}</div></div>` :
        '<div class="card"><strong>Best sealed rate</strong><div>Awaiting a sealed full-budget run.</div></div>');
    byId('recent-leaderboard-toggle').hidden=ranked.length<=leaderboardLimit;
    byId('recent-leaderboard-toggle').textContent=showAllLeaderboard?'Show top 5':`Show all ${ranked.length} ranked runs`;
    byId('recent-leaderboard-toggle').setAttribute('aria-expanded',String(showAllLeaderboard));
    byId('recent-leaderboard-table').innerHTML = ranked.length ?
      '<table class="recent-results-table ranked-run-table"><thead><tr><th class="col-rank">Rank</th><th class="col-run">Run</th><th class="col-top2 numeric">Kaggle top 2 outputs</th><th class="col-top1 numeric">Kaggle top 1 outputs</th><th class="col-returned numeric">Returned</th><th class="col-time numeric">Charged time</th><th class="col-rate numeric">Correct outputs/h</th><th class="col-seed">Seed</th></tr></thead><tbody>'+
      (showAllLeaderboard?ranked:ranked.slice(0,leaderboardLimit)).map((a,i) => `<tr class="${i===0?'best-run':''}"><td class="col-rank">${i+1}</td><td class="col-run">${runLabel(a)}</td>`+
        `<td class="col-top2 numeric score-primary">${score(a,2)}</td><td class="col-top1 numeric">${score(a,1)}</td>`+
        `<td class="col-returned numeric">${Number(a.complete_tasks)||0}/${a.task_count}</td>`+
        `<td class="col-time numeric">${duration(a)}</td><td class="col-rate numeric">${throughput(a)}</td>`+
        `<td class="col-seed">${escape(a.seed??'—')}</td></tr>`).join('')+'</tbody></table>' :
      '<p class="muted">No sealed, consistent full-budget run on this panel yet.</p>';
    const panelCount = new Set(recent.map(a => a.panel_sha256)).size;
    byId('recent-results-status').textContent=`${recent.length} recent panel-bound runs across ${panelCount} fixed panel${panelCount===1?'':'s'}; `+
      `${ranked.length} sealed runs on the current/newest panel (SHA ${panel.slice(0,12)}…) ranked by correct top-2 outputs per actual startup-through-cleanup hour. `+
      'Only fresh single-clock runs whose starting submission contains no prior predictions can rank. '+
      'A single run or seed is an observation, not a replicated gain. Failed, live, and post-run extension runs remain visible above but do not rank.';
  }
  function validPoints(arm, attempt) {
    const count = Number(arm.query_count);
    return (arm.score_curve || []).filter(p => Number.isFinite(Number(p.seconds)) &&
      Number.isInteger(Number(p['top'+attempt+'_hits'])) && Number(p.seconds) >= 0 &&
      Number(p['top'+attempt+'_hits']) >= 0 && Number(p['top'+attempt+'_hits']) <= count)
      .map(p => ({seconds:Number(p.seconds),hits:Number(p['top'+attempt+'_hits']),
                  complete_tasks:Number(p.complete_tasks || 0),
                  terminal_bound:p.terminal_bound===true})).sort((a,b) => a.seconds-b.seconds);
  }
  function render() {
    const attempt = byId('recent-score-attempt').value;
    const available = arms.filter(a => Object.hasOwn(palette,a.arm));
    renderResults();
    if (!initialized && available.length) {
      // Start with the newest scored runs; keep older comparisons selectable.
      // Always include the current run so new checkpoints appear automatically.
      const defaults = new Set(available.filter(a => validPoints(a,2).length)
        .slice(-8).map(a => a.arm));
      if (available.some(a => a.arm === 'control_c15_repeat')) defaults.add('control_c15_repeat');
      for (const arm of available) if (arm.status === 'running') defaults.add(arm.arm);
      hidden = new Set(available.filter(a => !defaults.has(a.arm)).map(a => a.arm));
      initialized = true;
    }
    const key = available.map(a => a.arm).join('|');
    if (key !== legendKey) {
      byId('recent-score-legend').innerHTML = available.map(a =>
        `<label><input type="checkbox" data-recent-arm="${escape(a.arm)}" ${hidden.has(a.arm)?'':'checked'}>`+
        `<span class="score-legend-swatch" style="background:${palette[a.arm]}"></span>${escape(a.title)}${a.status==='infrastructure_failure'?' · incomplete':''}</label>`).join('');
      legendKey = key;
    }
    const visible = available.filter(a => !hidden.has(a.arm)).map(a => ({...a,points:validPoints(a,attempt)}));
    const timed = visible.filter(a => a.points.length);
    if (!timed.length) {
      byId('recent-score-chart').innerHTML = '<p class="muted">No timed, host-scored checkpoints for the selected runs yet.</p>';
      byId('recent-score-details').innerHTML = '';
      return;
    }
    const maxSeconds = Math.max(3600, ...timed.map(a => Math.max(...a.points.map(p => p.seconds),
      a.status==='running'?0:Number(a.elapsed_seconds || 0))));
    const xmax = Math.ceil(maxSeconds/300)*300;
    const maxHits = Math.max(0,...timed.flatMap(a => a.points.map(p => p.hits)));
    const ymax = Math.max(10, Math.ceil(maxHits/5)*5);
    const W=1000,H=365,L=64,R=24,T=24,B=52,PW=W-L-R,PH=H-T-B;
    const x = seconds => L+seconds/xmax*PW;
    const y = hits => T+(ymax-hits)/ymax*PH;
    let svg = `<svg class="score-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Recent GH200 official top-${attempt} correct outputs versus startup-inclusive minutes"><title>Recent correct test outputs over time</title><defs><clipPath id="recent-score-clip"><rect x="${L}" y="${T}" width="${PW}" height="${PH}"/></clipPath></defs>`;
    const tickStep = ymax <= 10 ? 2 : ymax <= 20 ? 5 : 10;
    for (let value=0;value<=ymax;value+=tickStep) {
      svg += `<line x1="${L}" x2="${W-R}" y1="${y(value)}" y2="${y(value)}" stroke="#2a394b"/>`+
             `<text x="${L-10}" y="${y(value)+5}" text-anchor="end">${value}</text>`;
    }
    for (let minute=0;minute<=xmax/60;minute+=10) {
      svg += `<text x="${x(minute*60)}" y="${H-27}" text-anchor="middle">${minute}</text>`;
    }
    svg += `<text x="${L+PW/2}" y="${H-5}" text-anchor="middle">Elapsed minutes, including startup</text>`+
           `<text transform="translate(17 ${T+PH/2}) rotate(-90)" text-anchor="middle">Correct test outputs</text>`+
           `<g clip-path="url(#recent-score-clip)">`;
    for (const arm of timed) {
      const color=palette[arm.arm], points=arm.points;
      const actual=points.filter(p=>!p.terminal_bound), bound=points.find(p=>p.terminal_bound);
      let path=`M ${x(0)} ${y(0)}`;
      for (const point of actual) path += ` H ${x(point.seconds)} V ${y(point.hits)}`;
      if (!bound && arm.status !== 'running' && arm.status !== 'queued' && Number(arm.elapsed_seconds) > points.at(-1).seconds)
        path += ` H ${x(Number(arm.elapsed_seconds))}`;
      svg += `<path d="${path}" fill="none" stroke="${color}" stroke-width="3" ${arm.status==='infrastructure_failure'?'stroke-dasharray="7 5"':''}/>`;
      if (bound) {
        const last=actual.at(-1)||{seconds:0,hits:0};
        svg += `<path d="M ${x(last.seconds)} ${y(last.hits)} H ${x(bound.seconds)} V ${y(bound.hits)}" fill="none" stroke="${color}" stroke-width="3" stroke-dasharray="6 5"/>`;
      }
      for (const point of points) {
        const tip=`${arm.title}: ${point.hits}/${arm.query_count} correct top-${attempt} outputs ${point.terminal_bound?'by the cutoff; exact completion time within dashed interval is unknown':'after '+(point.seconds/60).toFixed(1)+' min'}; ${point.complete_tasks} tasks returned${arm.status==='infrastructure_failure'?'; incomplete infrastructure-failed run':''}`;
        svg += `<circle cx="${x(point.seconds)}" cy="${y(point.hits)}" r="4" fill="${point.terminal_bound?'#fff':color}" stroke="${color}" stroke-width="2" tabindex="0" aria-label="${escape(tip)}" data-tip="${escape(tip)}"><title>${escape(tip)}</title></circle>`;
      }
    }
    svg += '</g></svg>';
    byId('recent-score-chart').innerHTML=svg;
    byId('recent-score-details').innerHTML=timed.map(a => `<h3>${escape(a.title)} · ${escape(a.status)}</h3>`+
      `<table><thead><tr><th>Elapsed min</th><th>Top-1 outputs</th><th>Top-2 outputs</th><th>Tasks returned</th></tr></thead><tbody>`+
      (a.score_curve||[]).map(p => `<tr><td>${p.terminal_bound?'by ≤ ':''}${(Number(p.seconds)/60).toFixed(2)}</td><td>${p.top1_hits}</td><td>${p.top2_hits}</td><td>${p.complete_tasks}</td></tr>`).join('')+
      '</tbody></table>').join('');
    const running = available.find(a => a.status === 'running');
    const last = running && validPoints(running,attempt).at(-1);
    const current = last ? ` Current run: ${last.hits}/${running.query_count} correct top-${attempt} outputs, ${last.complete_tasks} tasks returned, last scored checkpoint at ${(last.seconds/60).toFixed(1)} min.` : '';
    const observed = observedUnix != null && Number.isFinite(Number(observedUnix)) ? ` Feed observed ${new Date(Number(observedUnix)*1000).toLocaleTimeString()}.` : '';
    byId('recent-score-status').textContent=`Showing ${timed.length} run${timed.length===1?'':'s'} with recorded score checkpoints; ${available.length} runs are selectable.${current}${observed} Dashed segments bound terminal scores whose exact completion time was missed by the host observer. A queued run has no score yet.`;
  }
  function redraw(){if(typeof preserveRefreshViewport==='function')preserveRefreshViewport(render);else render();}
  byId('recent-results-toggle').addEventListener('click',()=>{showAllRecent=!showAllRecent;redraw();});
  byId('recent-leaderboard-toggle').addEventListener('click',()=>{showAllLeaderboard=!showAllLeaderboard;redraw();});
  for (const id of ['recent-results-snapshot','recent-results-table','recent-leaderboard-table']) byId(id).addEventListener('click',event => {
    const link=event.target.closest('[data-result-arm]');
    if (link && typeof selectQwen38Arm === 'function') selectQwen38Arm(link.dataset.resultArm);
  });
  byId('recent-score-attempt').addEventListener('change',redraw);
  byId('recent-score-legend').addEventListener('change',event => {
    const id=event.target.dataset.recentArm;if(!id)return;
    event.target.checked?hidden.delete(id):hidden.add(id);redraw();
  });
  for (const event of ['pointerover','focusin']) byId('recent-score-chart').addEventListener(event,e => {
    if(e.target.dataset.tip)byId('recent-score-readout').textContent=e.target.dataset.tip;
  });
  async function poll(){
    try {
      // A cold archive-backed snapshot can take roughly 23 seconds while an
      // active run is being mirrored.  Match the main current-work request's
      // tolerance so the recent table does not falsely mark a healthy run stale.
      const response=await fetch('/api/qwen38-gh200-current',{cache:'no-store',signal:AbortSignal.timeout(30000)});
      if(!response.ok)throw Error('HTTP '+response.status);
      const previous = new Map(arms.map(a => [a.arm,a.status]));
      const payload=await response.json();
      arms=payload.arms||[];
      evaluations=payload.recent_evaluations||[];
      trainingStatus=payload.training_status||null;
      observedUnix=payload.generated_unix;
      for (const arm of arms) if (arm.status === 'running' && previous.get(arm.arm) !== 'running') {
        hidden.delete(arm.arm);
        legendKey = '';
      }
      redraw();
    } catch (error) {
      byId('recent-score-status').textContent='Recent score refresh unavailable; displayed points may be stale.';
      byId('recent-results-status').textContent='Recent results refresh unavailable; displayed rows may be stale.';
    } finally {setTimeout(poll,15000);}
  }
  poll();
})();
