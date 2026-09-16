"""The browser table must distinguish live diagnostics from comparable results."""
from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_recent_table_spans_panels_while_leaderboard_uses_current_panel_and_sealed_clock():
    program = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const nodes = new Map();
const document = {getElementById(id) {
  if (!nodes.has(id)) nodes.set(id,{value:'2',innerHTML:'',textContent:'',
    addEventListener(){},setAttribute(){}});
  return nodes.get(id);
}};
  const common = {panel_sha256:'panel-a',query_count:43,task_count:30,
    complete_tasks:12,score_consistent:true,top1_hits:7,top2_hits:10,
    official_top1_points:6.5,official_top2_points:8.5,
  elapsed_seconds:3600,started_unix:1000,score_curve:[],
  leaderboard_eligible:true,starts_without_prior_predictions:true,
  postrun_extension:false};
const arms = [
  {...common,arm:'base',run_id:'sealed-good',title:'Sealed good',
   status:'budget_censored',score_sealed:true},
  {...common,arm:'prompt_short_stripped',run_id:'failed-high',title:'Failed high',
   started_unix:2000,status:'infrastructure_failure',score_sealed:false,top2_hits:30,
   leaderboard_eligible:false},
  {...common,arm:'clean_control_repeat_c15',run_id:'running-now',title:'Running now',
   started_unix:3000,status:'running',score_sealed:false,top2_hits:20,
   leaderboard_eligible:false},
  {...common,arm:'passive_capture_treatment_c15',run_id:'queued-next',title:'Queued next',
   started_unix:4000,status:'queued',score_sealed:false,top2_hits:null,
   leaderboard_eligible:false},
  {...common,arm:'swift',run_id:'different-panel',title:'Different panel',
   panel_sha256:'panel-b',started_unix:500,status:'budget_censored',score_sealed:true,
   top2_hits:40},
];
const context = {document,console,AbortSignal:{timeout(){return null}},
  fetch:async()=>({ok:true,json:async()=>({generated_unix:3000,arms})}),
  setTimeout(){},Date,Object,Number,Math,Set,Map,String,Error};
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),context);
setImmediate(() => {
  const recent=nodes.get('recent-results-table').innerHTML;
  const board=nodes.get('recent-leaderboard-table').innerHTML;
  const snapshot=nodes.get('recent-results-snapshot').innerHTML;
  assert(recent.includes('running-now') && recent.includes('failed-high'));
  assert(recent.includes('different-panel'));
  assert(board.includes('sealed-good'));
  assert(!board.includes('data-result-arm="clean_control_repeat_c15"') && !board.includes('failed-high'));
  assert(!board.includes('different-panel'));
  assert(board.includes('10/43 (23.3%)'));
  assert(board.includes('10.0 outputs/h'));
  assert(recent.includes('href="#running-now-heading"') && recent.includes('data-result-arm="base"'));
  assert(snapshot.includes('Running now') && snapshot.includes('Sealed good'));
  assert(!snapshot.includes('Queued next'));
  assert(nodes.get('recent-results-status').textContent.includes('across 2 fixed panels'));
  assert(nodes.get('recent-results-status').textContent.includes('1 sealed runs'));
});
"""
    result = subprocess.run(
        ['node', '-e', program, str(ROOT / 'dashboard/opencode-recent-score-chart.js')],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_recent_results_are_above_the_long_current_work_panel():
    page = (ROOT / 'dashboard/opencode-encodings.html').read_text()
    assert page.index('id="recent-score-section"') < page.index('id="running-now-section"')
    assert page.index('id="recent-results-snapshot"') < page.index('id="recent-leaderboard-table"')
    assert page.index('id="recent-results-table"') < page.index('id="recent-leaderboard-table"')
    assert '<details id="recent-score-chart-details">' in page
