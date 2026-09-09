"""Exercise the actual current-run renderer during the queued-coder handover."""
import json
from pathlib import Path
import shutil
import subprocess
import pytest


def test_recovered_coder_replaces_finished_9b_and_routes_its_own_task():
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is required for the dashboard JavaScript renderer')
    html = (Path(__file__).resolve().parents[1]/'dashboard/opencode-encodings.html').read_text()
    code = html.split('function renderRunningNow(sources){',1)[1].split('function renderRlmAll9bAutonomousPublicEval',1)[0]
    fixture = r'''
const nodes={};
function el(id){return nodes[id]??=( {innerHTML:'',textContent:'',classList:{toggle(){}}} );}
const esc=v=>String(v),duration=v=>String(v);
const earlyHypothesisCurrent=null,nativeCompactionCurrent=null;
const recoveryCoderCurrent={status:'running',run_id:'recovery-run',generated_utc:new Date().toISOString(),current_stage_progress:{name:'coder9',label:'9B coder',status:'running',completed_tasks:1,official_equivalent_top1_points:0.5,official_equivalent_top2_points:1,arm_charged_elapsed_seconds:4100,tokens:{available:true,total:100},rows:[{task_id:'live',status:'running',query_count:1},{task_id:'done',status:'complete',query_count:1,official_equivalent_top1_points:0.5,official_equivalent_top2_points:1,tokens_available:false,tokens:{total:0}},{task_id:'excluded',status:'excluded',excluded:true,query_count:2}]}};
'''
    tail = r'''
renderRunningNow({all9b:{status:'complete',model:'old model',completed_tasks:15},arm27:{status:'complete'}});
console.log(JSON.stringify({source:el('running-now-source').textContent,tasks:el('running-now-tasks').innerHTML,heading:el('running-now-tasks-heading').textContent,bar:el('live-status-gh200').textContent}));
'''
    result = subprocess.run([node,'-e',fixture+'function renderRunningNow(sources){'+code+tail],capture_output=True,text=True,check=True)
    data=json.loads(result.stdout)
    assert 'recovery-run' in data['source']
    assert 'model 9B coder' in data['source']
    assert 'old model' not in data['source']
    assert "loadResearchTask('pseudocoderecoverypublic','coder9','done')" in data['tasks']
    assert 'disabled' in data['tasks']
    assert '1.00' in data['tasks']
    assert '13 tasks unfinished' in data['heading']
    assert 'Frozen pseudocode → 9B coder' in data['bar']


def _run_current_renderer(fixture, tail):
    """Run the production renderRunningNow body against a tiny DOM fixture."""
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is required for the dashboard JavaScript renderer')
    html = (Path(__file__).resolve().parents[1]/'dashboard/opencode-encodings.html').read_text()
    code = html.split('function renderRunningNow(sources){', 1)[1].split(
        'function renderRlmAll9bAutonomousPublicEval', 1
    )[0]
    result = subprocess.run(
        [node, '-e', fixture + 'function renderRunningNow(sources){' + code + tail],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def _early_capture_fixture(score_status='scored', curve=None, other_arm=False,
                           preserve_details=False):
    """Build a minimal running recovery payload and DOM for the early-capture block."""
    if curve is None:
        curve = [{
            'startup_inclusive_seconds': 42,
            'available_queries': 23,
            'top1_points': 6,
            'top2_points': 8,
        }]
    early_key = 'coder27' if other_arm else 'coder9'
    # JSON is used here only for fixture data; the surrounding JS is static test code.
    early = {
        'available': True,
        'execution_valid': True,
        'score_status': score_status,
        'top1_points': 0 if score_status != 'scored' else 6,
        'top2_points': 0 if score_status != 'scored' else 8,
        'expected_tasks': 15,
        'available_queries': 23,
        'expected_queries': 23,
        'observed_unix': 1,
        'teacher_seconds': 100,
        'curve': curve,
    }
    details = r'''
const earlyNode={hidden:true,_html:'',_details:{open:false},querySelector(sel){return sel==='details'?this._details:null}};
Object.defineProperty(earlyNode,'innerHTML',{get(){return this._html},set(v){this._html=v;this._details.open=/<details open>/.test(v)}});
const nodes={'early-capture-current':earlyNode};
function el(id){return nodes[id]??=( {innerHTML:'',textContent:'',classList:{toggle(){}}} );}
'''
    if not preserve_details:
        details = r'''
const earlyNode={hidden:true,innerHTML:'',querySelector(){return null}};
const nodes={'early-capture-current':earlyNode};
function el(id){return nodes[id]??=( {innerHTML:'',textContent:'',classList:{toggle(){}}} );}
'''
    return details + f'''
const esc=v=>String(v),duration=v=>String(v);
const earlyHypothesisCurrent=null,nativeCompactionCurrent=null,singleCallCurrent=null;
const recoveryCoderCurrent={{status:'running',run_id:'recovery-run',generated_utc:new Date().toISOString(),
 current_stage_progress:{{name:'coder9',label:'9B coder',status:'running',completed_tasks:0,
  official_equivalent_top1_points:0,official_equivalent_top2_points:0,
  clock:{{startup_inclusive_stage_wall_seconds:42}},tokens:{{available:true,total:100}},rows:[]}},
 early_predictions:{{{json.dumps(early_key)}:{json.dumps(early)}}}}};
'''


def test_early_capture_scored_snapshot_shows_full_panel_scores_and_both_times():
    data = _run_current_renderer(
        _early_capture_fixture(),
        r'''
renderRunningNow({all9b:{status:'complete'},arm27:{status:'complete'}});
console.log(JSON.stringify({hidden:nodes['early-capture-current'].hidden,html:nodes['early-capture-current'].innerHTML}));
''',
    )
    assert data['hidden'] is False
    assert 'official top-1 6.00/15' in data['html']
    assert 'top-2 8.00/15' in data['html']
    # 42 seconds coder elapsed and 100 seconds teacher cost are shown separately.
    assert '<td>42</td><td>142</td>' in data['html']
    assert '23/23 query outputs' in data['html']


def test_early_capture_pending_snapshot_says_awaiting_instead_of_zero_score():
    data = _run_current_renderer(
        _early_capture_fixture(score_status='pending', curve=[]),
        r'''
renderRunningNow({all9b:{status:'complete'},arm27:{status:'complete'}});
console.log(JSON.stringify({hidden:nodes['early-capture-current'].hidden,html:nodes['early-capture-current'].innerHTML}));
''',
    )
    assert data['hidden'] is False
    assert 'latest snapshot awaiting host score' in data['html']
    assert 'official top-1 0.00/15' not in data['html']
    assert 'official top-2 0.00/15' not in data['html']


def test_early_capture_is_hidden_when_only_another_arm_has_a_snapshot():
    data = _run_current_renderer(
        _early_capture_fixture(other_arm=True),
        r'''
renderRunningNow({all9b:{status:'complete'},arm27:{status:'complete'}});
console.log(JSON.stringify({hidden:nodes['early-capture-current'].hidden,html:nodes['early-capture-current'].innerHTML}));
''',
    )
    assert data['hidden'] is True
    assert data['html'] == ''


def test_early_capture_details_remain_open_across_refresh():
    fixture = _early_capture_fixture(preserve_details=True)
    data = _run_current_renderer(
        fixture,
        r'''
renderRunningNow({all9b:{status:'complete'},arm27:{status:'complete'}});
nodes['early-capture-current']._details.open=true;
renderRunningNow({all9b:{status:'complete'},arm27:{status:'complete'}});
console.log(JSON.stringify({open:nodes['early-capture-current']._details.open,html:nodes['early-capture-current'].innerHTML}));
''',
    )
    assert data['open'] is True
    assert '<details open>' in data['html']


def test_native_active_arm_uses_saved_candidate_panel_and_zero_teacher_charge():
    fixture = r'''
const earlyNode={hidden:true,innerHTML:'',querySelector(){return null}};
const nodes={'early-capture-current':earlyNode};
function el(id){return nodes[id]??=( {innerHTML:'',textContent:'',classList:{toggle(){}}} );}
const esc=v=>String(v),duration=v=>String(v);
const earlyHypothesisCurrent=null,recoveryCoderCurrent=null,singleCallCurrent=null;
const nativeCompactionCurrent={status:'running',generated_utc:new Date().toISOString(),arms:[
 {pair_role:'control',run_id:'native-control',status:'running',model:'Qwen3.8-27B NVFP4',concurrency:15,completed_tasks:2,
  official_top1_points:4,official_top2_points:5,clock:{startup_inclusive_elapsed_seconds:30},
  early_predictions:{available:true,capture_status:'running',prediction_available:true,
   score_status:'scored',snapshot_id:'s1',available_queries:23,expected_queries:23,expected_tasks:15,
   top1_points:4,top2_points:5,teacher_seconds:0,observed_unix:1,
   curve:[{startup_inclusive_seconds:30,available_queries:23,top1_points:4,top2_points:5}]}},
 {pair_role:'treatment',run_id:'native-treatment',status:'queued',model:'Qwen3.8-27B NVFP4',concurrency:15,completed_tasks:0}
]};
'''
    data = _run_current_renderer(
        fixture,
        r'''
renderRunningNow({all9b:{status:'complete'},arm27:{status:'complete'}});
console.log(JSON.stringify({hidden:nodes['early-capture-current'].hidden,html:nodes['early-capture-current'].innerHTML,source:el('running-now-source').textContent}));
''',
    )
    assert data['hidden'] is False
    assert 'Saved native-compaction candidate answers' in data['html']
    assert 'official top-1 4.00/15' in data['html']
    assert '<th>Teacher charge</th>' in data['html']
    assert 'Teacher + coder' not in data['html']
    assert 'native-control' in data['source']


@pytest.mark.parametrize("stage", ["teacher27", "coder27", "coder9"])
def test_single_call_stage_becomes_current(stage):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is required')
    html = (Path(__file__).resolve().parents[1]/'dashboard/opencode-encodings.html').read_text()
    code = html.split('function renderRunningNow(sources){',1)[1].split('function renderRlmAll9bAutonomousPublicEval',1)[0]
    fixture = r'''
const nodes={};
function el(id){return nodes[id]??=({innerHTML:'',textContent:'',classList:{toggle(){}}});}
const esc=v=>String(v),duration=v=>String(v);
const earlyHypothesisCurrent=null,nativeCompactionCurrent=null,recoveryCoderCurrent=null;
const singleCallCurrent={run_id:'new-teacher-run',status:'running',dispatch_receipt_valid:true,generated_utc:new Date().toISOString(),stages:[{name:STAGE,label:STAGE,status:'running',completed_tasks:0,rows:[{task_id:'newtask',status:'queued',query_count:1}],clock:{}},{name:'next',label:'Next coder',status:'queued'}]};
'''.replace('STAGE', json.dumps(stage))
    tail = r'''
renderRunningNow({all9b:{status:'complete'},arm27:{status:'complete'}});
console.log(JSON.stringify({source:el('running-now-source').textContent,tasks:el('running-now-tasks').innerHTML,summary:el('running-now-summary').innerHTML,queue:el('running-now-next').innerHTML}));
'''
    result = subprocess.run([node,'-e',fixture+'function renderRunningNow(sources){'+code+tail],capture_output=True,text=True,check=True)
    data=json.loads(result.stdout)
    assert 'new-teacher-run' in data['source']
    assert f"loadResearchTask('singlecallteachercoders','{stage}','newtask')" in data['tasks']
    assert 'PENDING RESULT' in data['tasks']
    assert 'Next coder' in data['queue']
    assert ('TEACHER · NO SOLVE SCORE' in data['summary']) == (stage == 'teacher27')
