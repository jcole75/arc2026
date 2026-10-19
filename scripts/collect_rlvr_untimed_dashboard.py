"""Collect compact live public15 evidence without exposing labels to actors."""
import json
import gzip
from pathlib import Path
import subprocess
import time
from rlvr_dashboard_views import matched_evaluation_arms, recent_evaluations

DEST = Path(__file__).resolve().parents[1] / 'eval_out/rlvr_public15_live.json'


def eventual_target_from_plan(plan):
    """Return the authorized long horizon, including the R73 nested contract."""
    if not isinstance(plan, dict):
        return None
    extended = plan.get('extended_contract')
    if isinstance(extended, dict):
        ceiling = extended.get('overall_authorized_ceiling')
        if isinstance(ceiling, (int, float)) and ceiling >= 0:
            return ceiling
    for key in ('eventual_target_updates', 'eventual_target',
                'maximum_pilot_updates_before_matched_holdout'):
        value = plan.get(key)
        if isinstance(value, (int, float)) and value >= 0:
            return value
    return None


def _compact_group_keys(group):
    """Return immutable-hash and stable compact keys without loading traces."""
    fields = (
        'task_id', 'source', 'size_quartile', 'visible_cells',
        'attempted_siblings', 'valid_siblings', 'invalid_siblings',
        'source_written', 'training_perfect', 'query_exact_siblings',
        'reward_range', 'rollout_tokens',
    )
    values = {key: group.get(key) for key in fields}
    try:
        serialized = json.dumps(values, sort_keys=True, separators=(',', ':'), default=str)
    except (TypeError, ValueError):
        serialized = repr(values)
    keys = [('compact_fields', serialized)]
    if group.get('group_sha256'):
        keys.insert(0, ('group_sha256', str(group['group_sha256'])))
    return keys


def _compact_group_identity(group):
    """Use the preferred immutable hash, with compact fields as an alias."""
    return _compact_group_keys(group)[0]


def deduplicate_compact_groups(runs):
    """Mark repeated compact diagnostics without collapsing distinct attempts.

    A compact-field match is only a dashboard deduplication signal. It is not a
    claim that two attempts are byte-identical. Conflicting immutable hashes
    and changed rollout counts remain separate. Mutable update status is
    carried into a chart annotation without rewriting the original diagnostic.
    """
    seen = {}
    output = []
    for run in runs or []:
        copied_run = dict(run)
        groups = []
        for group in run.get('groups') or []:
            copied = dict(group)
            keys = _compact_group_keys(copied)
            copied['compact_identity'] = repr(keys[0])
            group_hash = copied.get('group_sha256')
            exact = seen.get(('group_sha256', str(group_hash)), []) if group_hash else []
            compatible = exact or [entry for entry in seen.get(keys[-1], [])
                                  if not (group_hash and entry['hash'] and group_hash != entry['hash'])]
            # An unhashed row cannot choose between multiple distinct attempts
            # that happen to share the same compact statistics.
            entry = compatible[0] if len(compatible) == 1 else None
            copied['used_for_update'] = copied.get('updated') is True
            if entry is not None:
                copied['diagnostic_duplicate'] = True
                copied['duplicate_of'] = entry['identity']
                copied['deduplication_basis'] = 'group_sha256' if exact else 'compact_fields'
                entry['row']['used_for_update'] |= copied['used_for_update']
                if group_hash and not entry['hash']:
                    entry['hash'] = group_hash
            else:
                copied['diagnostic_duplicate'] = False
                entry = {'identity': {'run_id': run.get('run_id'), 'index': group.get('index')},
                         'hash': group_hash, 'row': copied}
            for key in keys:
                entries = seen.setdefault(key, [])
                if not any(candidate is entry for candidate in entries):
                    entries.append(entry)
            groups.append(copied)
        copied_run['groups'] = groups
        output.append(copied_run)
    return output


REMOTE_ACTIVE = r'''
import json,time,pathlib,subprocess,gzip,sys
known_completed=[] # LOCAL_COMPLETED_ARMS
known_terminal_runs=[] # LOCAL_TERMINAL_RUNS
root=pathlib.Path('/lambda/nfs/east-3/arc2026-drm/runs')
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
runs=sorted((p for pattern in ('arc2_thinkingcap_matched_holdout30_r*','arc2_rlvr_corrected_checkpoint74_r*','arc2_prompt_boards_r*','arc2_second_answer_r*','arc2_fresh_rl_eval_r*') for p in root.glob(pattern) if (p/'work/compare/PLAN.json').exists()),key=lambda p:p.stat().st_mtime)
payload={}
def snapshot_for(run):
 folder=run/'work/compare';plan=read(folder/'PLAN.json');state=read(folder/'STATUS.json')
 def arm_evidence(name):
  arm_folder=pathlib.Path((plan.get('arm_sources') or {}).get(name,str(folder/name)))
  records=read(arm_folder/'eval/records.json').get('records',[])
  cached=run.name+'/'+name in known_completed
  if cached:
   keys=('task_id','test_index','training_ok_final','error','execution_status','seconds')
   records=[{k:r[k] for k in keys if k in r} for r in records]
  return dict(score=read(arm_folder/'SCORE.json') or read(arm_folder/'eval/SCORE.json'),
   records=records,details_unchanged=cached,
   acceptance={'status':read(arm_folder/'ACCEPTANCE.json').get('status')},
   adapter_effect={'status':read(arm_folder/'ADAPTER_EFFECT.json').get('status')})
 data=pathlib.Path(plan['dataset_path']);manifest=read(data/'MANIFEST.json')
 active=state.get('arm');live=read(folder/str(active)/'eval/STATUS.json') if active and state.get('phase')=='evaluating' else {}
 snapshot=dict(run_id=run.name,arm_namespace='thinkingcap_'+run.name,source=str(folder),plan=plan,
  status={**state,**live},result=read(folder/'RESULT.json'),source_by_task=manifest['source_by_task'],
  comparison_review={k:v for k,v in read(run/'PAIR_CONTRACT_REVIEW.json').items() if k in ('status','review')},
  panel=read(data/'actor/development_challenges.json'),solutions=read(data/'grader/development_solutions.json'),
  arms={name:arm_evidence(name) for name in plan['arms']})
 stopped=read(run/'STOPPED_BY_POLICY.json') or read(run/'AUDIT_INVALIDATED.json')
 if stopped:snapshot['invalidation']=stopped;snapshot['status']['phase']='stopped'
 return snapshot
if runs:
 run=runs[-1];snapshot=snapshot_for(run)
 stopped_runs={p.name:read(p/'STOPPED_BY_POLICY.json') or read(p/'AUDIT_INVALIDATED.json') for p in runs if p!=run and ((p/'STOPPED_BY_POLICY.json').exists() or (p/'AUDIT_INVALIDATED.json').exists())}
 comparison_invalidations={p.parent.name:read(p) for p in root.glob('*/COMPARISON_INVALIDATED.json')}
 training_audit=read(root/'arc2_rlvr_harness_dense_r29_20260922/ROLLOUT_POLICY_AUDIT.json')
 run_started={p.name:(p/'work/compare/PLAN.json').stat().st_mtime for p in runs}
 payload=dict(snapshot=snapshot,stopped_runs=stopped_runs,comparison_invalidations=comparison_invalidations,training_audit=training_audit,run_started=run_started,generated_unix=time.time(),gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader'],capture_output=True,text=True).stdout.strip())
 payload['terminal_snapshots']=[snapshot_for(p) for p in runs[:-1]
  if p.name not in known_terminal_runs and read(p/'work/compare/STATUS.json').get('phase') in ('complete','completed','failed','stopped')]
 queued=[]
 for p in root.glob('arc2_second_answer_r*/work/QUEUE_STATUS.json'):
  state=read(p)
  if state.get('phase')=='waiting_for_r57' and time.time()-state.get('observed_unix',0)<90:
   queued.append(dict(run_id=p.parents[1].name,description='R58 optional second-answer native gate, then bounded evaluation after R57 passes.'))
 for p in root.glob('arc2_fresh_rl_r*/work/QUEUE_STATUS.json'):
  state=read(p)
  if state.get('phase') in ('waiting_for_r63','waiting_for_r66','waiting_for_r70') and time.time()-state.get('observed_unix',0)<90:
   label=next((v.upper() for v in p.parents[1].name.split('_') if v.startswith('r') and v[1:].isdigit()),'Fresh pilot')
   parent='R66 recovery' if state['phase']=='waiting_for_r66' else state['phase'].removeprefix('waiting_for_').upper()
   target='eight' if state.get('target_cumulative_updates')==8 else 'four'
   queued.append(dict(run_id=p.parents[1].name,target_cumulative_updates=state.get('target_cumulative_updates',4),description=label+' waits for complete '+parent+' acceptance, then preserves its optimizer for at most '+target+' cumulative updates before matched evaluation.'))
 for p in root.glob('arc2_fresh_rl_eval_r*/work/QUEUE_STATUS.json'):
  state=read(p)
  if state.get('phase') in ('waiting_for_r64','waiting_for_r67','waiting_for_r71') and time.time()-state.get('observed_unix',0)<90:
   label=next((v.upper() for v in p.parents[1].name.split('_') if v.startswith('r') and v[1:].isdigit()),'Matched evaluation')
   parent=state['phase'].removeprefix('waiting_for_').upper()
   count='eight' if state.get('required_accepted_updates')==8 else 'four'
   queued.append(dict(run_id=p.parents[1].name,description=label+' waits for complete '+count+'-update '+parent+' acceptance, then runs fresh matched base/trained holdout30 arms. No further training.'))
 payload['queued_successors']=queued
fresh_runs=sorted((p for p in root.glob('arc2_fresh_rl_r*') if (p/'work/acceptance/STATUS.json').exists()),key=lambda p:(p/'work/acceptance/STATUS.json').stat().st_mtime)
def compact_fresh_training_run(run):
 f=run/'work/acceptance';plan=read(f/'PLAN.json');state=read(f/'STATUS.json')
 result=read(f/'RESULT.json');chain=read(f/'UPDATES.json')
 if not isinstance(chain,list): chain=[]
 diagnostics=read(f/'GROUP_DIAGNOSTICS.json')
 if not isinstance(diagnostics,list): diagnostics=[]
 mode=plan.get('mode') or ('fresh_pilot' if plan.get('target_updates') else 'fresh_acceptance')
 try:run_number=int(next(part[1:] for part in run.name.split('_') if part.startswith('r') and part[1:].isdigit()))
 except (StopIteration,ValueError):run_number=-1
 chart_eligible=run_number>=63 and run_number not in (65,68) and mode in ('fresh_pilot','fresh_recovery','fresh_acceptance')
 initial=plan.get('initial_updates')
 if not isinstance(initial,int): initial=0
 completed=result.get('completed_updates') if isinstance(result,dict) else None
 if not isinstance(completed,int): completed=state.get('completed_updates') if isinstance(state.get('completed_updates'),int) else initial
 def accepted_chain_ids():
  accepted=set(range(0,initial+1));expected=initial
  required=('result_sha256','adapter_sha256','optimizer_sha256','serving_receipt_sha256',
   'canary_acceptance_sha256','next_policy_group_sha256')
  for row in chain:
   if not isinstance(row,dict) or row.get('optimizer_updates')!=expected+1:break
   if row.get('positive_served_effect') is not True or not all(row.get(key) for key in required):break
   if any(key in row and row.get(key) is not True for key in ('new_adapter_used_for_next_generation','matched_holdout_evaluation_required')):break
   expected+=1;accepted.add(expected)
  return accepted
 accepted_ids=accepted_chain_ids()
 if mode=='fresh_recovery' and result.get('status')=='PASS':
  accepted_ids.update(range(initial, max(initial,completed)+1))
 elif result.get('status')=='PASS' and not chain and completed>initial:
  # A legacy single-update acceptance has no ledger; preserve only its
  # completed count for the compact snapshot after the run itself passed.
  accepted_ids.update(range(initial+1,completed+1))
 saved=[]
 for p in sorted(f.glob('update_*/RESULT.json')):
  row=read(p)
  if not isinstance(row,dict) or not isinstance(row.get('optimizer_updates'),int): continue
  audit=row.get('backend_audit') if isinstance(row.get('backend_audit'),dict) else {}
  selection=audit.get('gradient_selection') if isinstance(audit.get('gradient_selection'),dict) else {}
  saved.append(dict(
   update=row.get('optimizer_updates'),status=row.get('status'),saved=True,
   fully_accepted=row.get('optimizer_updates') in accepted_ids,
   result_sha256=row.get('result_sha256'),adapter_sha256=row.get('adapter_sha256'),
   optimizer_sha256=row.get('optimizer_sha256'),gradient_norm=row.get('gradient_norm'),
   loss=row.get('loss'),update_seconds=row.get('elapsed_seconds'),
   replay_actions=selection.get('selected_tokens',selection.get('rollout_tokens',audit.get('tokens'))),
   replay_requests=selection.get('selected_requests',selection.get('total_requests')),
   replay_selected_fraction=selection.get('selected_fraction'),
   rollout_tokens=audit.get('rollout_tokens',selection.get('rollout_tokens')),
   selected_tokens=audit.get('selected_tokens',selection.get('selected_tokens')),
   full_gradient_coverage=row.get('full_gradient_coverage'),
   group_sha256=row.get('group_sha256'),
   source_group=row.get('source_group'),
   reward_min=min(row.get('rewards')) if isinstance(row.get('rewards'),list) and row.get('rewards') else None,
   reward_max=max(row.get('rewards')) if isinstance(row.get('rewards'),list) and row.get('rewards') else None,
   reward_mean=(sum(row.get('rewards'))/len(row.get('rewards'))) if isinstance(row.get('rewards'),list) and row.get('rewards') else None,
  ))
 compact_groups=[]
 for index,row in enumerate(diagnostics):
  if not isinstance(row,dict): continue
  compact_groups.append(dict(
   index=index+1,task_id=row.get('task_id'),source=row.get('source'),size_quartile=row.get('size_quartile'),
   visible_cells=row.get('visible_cells'),disposition=row.get('disposition'),
   attempted_siblings=row.get('attempted_siblings'),valid_siblings=row.get('valid_siblings'),
   invalid_siblings=row.get('invalid_siblings'),source_written=row.get('source_written'),
   training_perfect=row.get('training_perfect'),query_exact_siblings=row.get('query_exact_siblings'),
   reward_range=row.get('reward_range'),rollout_tokens=row.get('rollout_tokens'),
   selected_tokens=row.get('selected_tokens'),updated=row.get('updated'),
   full_gradient_coverage=row.get('full_gradient_coverage'),group_sha256=row.get('group_sha256'),
   failure_count=len(row.get('failures') or [])))
 # GROUP.json is an immutable, potentially large capture. Use only the hash
 # already present in compact RESULT/UPDATES receipts, and associate it with
 # the corresponding compact updated/next-policy row by ledger order/path.
 # This avoids copying or parsing the rollout traces during dashboard refresh.
 updated_rows=[row for row in compact_groups if row.get('updated') is True]
 source_rows=[row for row in saved if row.get('group_sha256')]
 for row,saved_row in zip(updated_rows,source_rows):
   row['group_sha256']=saved_row.get('group_sha256')
 initial_group_hash=plan.get('initial_next_group_sha256')
 if initial_group_hash and compact_groups:
  # The frozen plan binds the inherited first diagnostic to this exact group.
  compact_groups[0]['group_sha256']=initial_group_hash
 group_number=lambda path:(int(pathlib.Path(str(path)).parent.name.split('_',1)[1])
  if pathlib.Path(str(path)).parent.name.startswith('group_') and
     pathlib.Path(str(path)).parent.name.split('_',1)[1].isdigit() else None)
 group_dirs=sorted((int(p.parent.name.split('_',1)[1]),p) for p in f.glob('group_*/GROUP.json')
  if p.parent.name.split('_',1)[1].isdigit())
 group_rows={}
 for row,saved_row in zip(updated_rows,source_rows):
  number=group_number(saved_row.get('source_group'))
  if number is not None and run.name in str(saved_row.get('source_group')):group_rows[number]=row
 offsets=[index-position for position,(number,_) in enumerate(group_dirs)
  for index,row in enumerate(compact_groups) if group_rows.get(number) is row]
 if offsets:
  offset=offsets[0]
  for position,(number,_) in enumerate(group_dirs):
   target_index=position+offset
   if number not in group_rows and 0<=target_index<len(compact_groups):group_rows[number]=compact_groups[target_index]
 known_hashes={row.get('group_sha256') for row in compact_groups if row.get('group_sha256')}
 for ledger_row in chain:
  if not isinstance(ledger_row,dict) or not ledger_row.get('next_policy_group_sha256'):continue
  group_hash=ledger_row.get('next_policy_group_sha256')
  if group_hash in known_hashes:continue
  target=group_rows.get(group_number(ledger_row.get('next_policy_group')))
  if target is not None and not target.get('group_sha256'):
   target['group_sha256']=group_hash;known_hashes.add(group_hash)
 return dict(run_id=run.name,source=str(f),mode=mode,status=state.get('phase'),error=state.get('error'),
  initial_updates=initial,target_updates=plan.get('target_updates'),
  eventual_target_updates=((plan.get('extended_contract') or {}).get('overall_authorized_ceiling')
   if isinstance(plan.get('extended_contract'),dict) and isinstance((plan.get('extended_contract') or {}).get('overall_authorized_ceiling'),(int,float))
   else plan.get('eventual_target_updates',plan.get('eventual_target',plan.get('maximum_pilot_updates_before_matched_holdout')))),
  completed_updates=completed,accepted_updates=sorted(accepted_ids),saved_updates=saved,groups=compact_groups,
  chart_eligible=chart_eligible,
  chart_note=('Accepted/pristine fresh RL lineage or diagnosed bounded pilot.' if chart_eligible else
   'Pre-acceptance diagnostic; retained for provenance but excluded from fresh training curves.'),
  plan_unix=(f/'PLAN.json').stat().st_mtime if (f/'PLAN.json').exists() else 0,
  elapsed_seconds=state.get('elapsed_seconds'),result_status=result.get('status'))
fresh_training_runs=[compact_fresh_training_run(p) for p in fresh_runs]
if fresh_runs:
 fresh=fresh_runs[-1];f=fresh/'work/acceptance';state=read(f/'STATUS.json')
 update_name=state.get('active_update') or 'update_001'
 gate_name=state.get('active_gate') or 'updated_canary'
 if pathlib.Path(update_name).name!=update_name or pathlib.Path(gate_name).name!=gate_name:raise ValueError('unsafe current training artifact path')
 payload['fresh_rl']=dict(run_id=fresh.name,source=str(f),status=state,plan=read(f/'PLAN.json'),
  plan_unix=(f/'PLAN.json').stat().st_mtime if (f/'PLAN.json').exists() else 0,
  comparison_plan_unix=(run/'work/compare/PLAN.json').stat().st_mtime,
  queue=read(f/'QUEUE_STATUS.json'),pristine_gate=read(f/'pristine_canary/ACCEPTANCE.json'),
  updated_gate=read(f/gate_name/'ACCEPTANCE.json'),progress=read(f/update_name/'PROGRESS.json'),
  accepted_update_chain=read(f/'UPDATES.json') or [],
  update={k:v for k,v in read(f/update_name/'RESULT.json').items() if k in ('status','optimizer_updates','full_gradient_coverage','adapter_sha256')},
  result={k:v for k,v in read(f/'RESULT.json').items() if k in ('status','completed_updates','positive_served_effect','new_adapter_used_for_next_generation')},
  compact_training=fresh_training_runs)
sys.stdout.buffer.write(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),compresslevel=6,mtime=0))
'''


def terminal_runs_synced(previous):
    """A charged arm alone is insufficient: the pair check may still fail."""
    return sorted(set(previous.get('terminal_history_synced', [])) | {
        arm['run_id'] for arm in previous.get('arms', [])
        if arm.get('run_id') and arm.get('comparison_phase') in ('complete', 'completed', 'failed', 'stopped')})


def merge_fresh_training(previous, payload):
    fresh = payload.get('fresh_rl') or {}
    state = fresh.get('status') or {}
    if not state:
        return
    previous['fresh_rl'] = fresh
    compact_training = deduplicate_compact_groups(fresh.get('compact_training') or [])
    if compact_training:
        previous['fresh_training'] = {
            'lineage': 'fresh_pristine_rl',
            'current_run': fresh.get('run_id'),
            'runs': compact_training,
            'group_deduplication': {
                'method': 'group_sha256_or_compact_fields',
                'note': ('Repeated compact diagnostics are marked and excluded from chart counts. '
                         'Immutable GROUP.json hashes are preferred; otherwise the identity ignores '
                         'mutable disposition/update fields. Compact-field matches are a dashboard '
                         'identity only; regenerated attempts with different counts or rollout sizes '
                         'remain distinct.'),
            },
            'note': 'Compact update receipts and group diagnostics from the accepted fresh R63/R64/R66/R70/R71 lineage. R29 serving-invalid training is excluded.'
        }
    phase = state.get('phase')
    if phase == 'waiting_for_r59':
        note = 'Fresh pristine RL acceptance queued after R59: one real update, live adapter-effect check, then a new four-sibling generation round.'
        previous['current_work']['queued_next'] = note
        previous['current_work']['note'] += ' Queued: '+note
        return
    if fresh.get('plan_unix',0) < fresh.get('comparison_plan_unix',0):
        return
    label = next((p.upper() for p in fresh['run_id'].split('_') if p.startswith('r') and p[1:].isdigit()),'Fresh RL')
    diagnostic = (fresh.get('plan') or {}).get('mode') == 'replay_diagnostic'
    pilot = (fresh.get('plan') or {}).get('mode') == 'fresh_pilot'
    recovery = (fresh.get('plan') or {}).get('mode') == 'fresh_recovery'
    full_support = ((fresh.get('plan') or {}).get('training_sampling') or {}).get('name') == 'full_support'
    plan = fresh.get('plan') or {}
    pilot_target = plan.get('target_updates',4)
    eventual_target = eventual_target_from_plan(plan)
    comparison_target = max([pilot_target]+[q.get('target_cumulative_updates',pilot_target) for q in payload.get('queued_successors',[])])
    queued=' '.join(q['description'] for q in payload.get('queued_successors',[]))
    optimizer_updates = state.get('completed_updates',fresh.get('update',{}).get('optimizer_updates',0))
    accepted_updates = optimizer_updates
    if pilot and isinstance((fresh.get('plan') or {}).get('initial_updates'),int):
        accepted_updates = fresh['plan']['initial_updates']
        chain = fresh.get('accepted_update_chain') or []
        for row in chain if isinstance(chain,list) else []:
            required_hashes = ('result_sha256', 'adapter_sha256', 'optimizer_sha256',
                               'serving_receipt_sha256', 'canary_acceptance_sha256',
                               'next_policy_group_sha256')
            optional_evidence = ('new_adapter_used_for_next_generation',
                                 'matched_holdout_evaluation_required')
            if (not isinstance(row,dict) or row.get('optimizer_updates') != accepted_updates+1
                    or row.get('positive_served_effect') is not True
                    or not all(row.get(key) for key in required_hashes)
                    or any(key in row and row.get(key) is not True for key in optional_evidence)):
                break
            accepted_updates += 1
    acceptance_pending = optimizer_updates > accepted_updates
    previous['current_work'] = {
        'title':('Replay failure diagnosis · ' if diagnostic else 'Fresh RL recovery · ' if recovery else 'Fresh RL pilot · ' if pilot else 'Fresh RL acceptance · ')+label, 'phase':phase,'failed':state.get('error'),
        'run_id':fresh['run_id'],'source':fresh['source'],'gpu':payload.get('gpu'),
        'completed_updates':accepted_updates,'optimizer_updates_completed':optimizer_updates,
        'update_acceptance_pending':acceptance_pending,
        'target_updates':0 if diagnostic else plan.get('target_updates',1),
        'eventual_target_updates':eventual_target,
        'elapsed_seconds':state.get('elapsed_seconds'),'active_arm':None,
        'training_progress':fresh.get('progress') if phase=='full_action_update' or diagnostic else {}, 'training_data':'Official tasks outside holdout30; balanced sources and sizes.',
        'optimizer_updates_permitted':0 if recovery or diagnostic else None,
        'note':('Read-only replay of saved R60 training rollouts to diagnose sampling-support disagreement. No optimizer update or accuracy claim.' if diagnostic else
            ('Explicit unfiltered training sampling (top_p 1, top_k disabled); policy selection used filtered sampling. ' if full_support else '')+
            ('Recover the saved second adapter and optimizer after a context-count failure. Zero optimizer updates; require positive live effect, a fresh verified solver and a complete new four-sibling group. ' if recovery else
            'Continuation of the accepted R63 lineage with its optimizer preserved. This attempt stops at '+str(pilot_target)+' cumulative updates; the next full matched base/trained evaluation is at '+str(comparison_target)+'. Each new adapter requires positive live effect and actual new generation. ' if pilot else
            'Pristine adapter and fresh optimizer. Exact captured sampling, independent solver verification and complete gradients are required. After the first update, require a positive live adapter effect and actual new RL rollouts using it. ')+
            'Acceptance is not an accuracy result.'),
        'native_acceptance':fresh.get('pristine_gate',{}).get('status'),
        'updated_native_acceptance':fresh.get('updated_gate',{}).get('status'),
        'acceptance_result':None if diagnostic else fresh.get('result',{}).get('status'), 'queued_next':queued,
        'fresh_training':previous.get('fresh_training')}
    if acceptance_pending:
        previous['current_work']['note'] += (f' {accepted_updates} updates are fully accepted; optimizer step '
            f'{optimizer_updates} is saved, but its complete post-update acceptance chain is pending.')
    if queued:previous['current_work']['note']+=' Queued: '+queued


def merge_active_snapshot(previous, payload):
    """Retain full traces; catch a missed terminal transition once, then refresh live."""
    for terminal in payload.get('terminal_snapshots', []):
        previous = merge_active_snapshot(previous, {
            **payload, 'snapshot': terminal, 'terminal_snapshots': [], 'queued_successors': []})
    snapshot = payload['snapshot']
    checkpoint = (snapshot.get('plan') or {}).get('comparison') == 'checkpoint74'
    presentation = (snapshot.get('plan') or {}).get('comparison') == 'inline_training'
    second = (snapshot.get('plan') or {}).get('comparison') == 'optional_second_answer'
    accepted_updates = {'fresh_rl_two':2,'fresh_rl_four':4,'fresh_rl_eight':8}.get((snapshot.get('plan') or {}).get('comparison'))
    fresh = accepted_updates is not None
    candidate = f'fresh RL after {accepted_updates} updates' if fresh else 'second executable answer' if second else 'training boards in prompt' if presentation else 'checkpoint 74' if checkpoint else 'ThinkingCap'
    run_label = next(p.upper() for p in snapshot['run_id'].split('_') if p.startswith('r') and p[1:].isdigit())
    arms, details = matched_evaluation_arms(snapshot)
    for arm in arms:
        role = arm['model_label'] if presentation or second or fresh else ('unmodified base · repeat control' if checkpoint else 'unmodified base') if arm['arm'].endswith('_base') else candidate
        arm['title'] = run_label+' · '+role+' · holdout30'
    previous['arms'] = arms + [arm for arm in previous.get('arms', []) if arm.get('run_id') != snapshot['run_id']]
    for arm in previous['arms']:
        stopped = payload.get('stopped_runs', {}).get(arm.get('run_id'))
        if stopped:
            arm.update(status='stopped', comparison_eligible=False, top1_hits=None, top2_hits=None,
                       phase='Stopped; not score evidence. '+str(stopped.get('reason', 'superseded')))
        invalidation = payload.get('comparison_invalidations', {}).get(arm.get('run_id'))
        if invalidation:
            for key in ('top1_hits', 'top2_hits'):
                arm.setdefault('observed_' + key, arm.get(key))
                arm[key] = None
            arm.update(status='invalid', comparison_eligible=False, comparison_invalidation=invalidation,
                       phase='Invalid checkpoint comparison: ' + str(invalidation.get('reason')))
            for row in arm.get('rows', []):
                for key in ('top1_hits', 'top2_hits', 'official_top1_points', 'official_top2_points'):
                    row.setdefault('observed_' + key, row.get(key))
                    row[key] = None
                row['status'] = 'INVALID COMPARISON'
    archived = previous.setdefault('details', {})
    unchanged_prefixes = tuple(snapshot.get('arm_namespace', 'rlvr_dev32')+'_'+name+'/'
        for name, evidence in snapshot.get('arms', {}).items() if evidence.get('details_unchanged'))
    archived.update({key: value for key, value in details.items()
                     if key not in archived or not key.startswith(unchanged_prefixes)})
    state = snapshot['status']
    previous['current_work'] = {**previous.get('current_work', {}),
        'title': (f'Fresh base vs fresh RL · {accepted_updates} updates · '+run_label if fresh else 'Optional second executable answer · '+run_label if second else 'Training boards: external vs in prompt · '+run_label if presentation else
                  'Unmodified base vs '+candidate+' · corrected evaluation · '+run_label),
        'phase': state.get('phase'), 'active_arm': state.get('arm'),
        'failed': state.get('error'), 'run_id': snapshot['run_id'],
        'source': snapshot['source'], 'completed_updates': 0, 'new_updates': 0, 'target_updates': None,
        'training_data': None, 'elapsed_seconds': state.get('elapsed_seconds'), 'gpu': payload['gpu'],
        'accepted_candidate_updates':accepted_updates if fresh else None,
        'pilot_stop_reason':(snapshot.get('plan') or {}).get('pilot_stop_reason'),
        'merge_complete': False,
        'note': (f'Fresh base and accepted adapter after {accepted_updates} updates on the same holdout30, with identical filtered NVFP4/MTP evaluation and one fully charged hour per arm. Training used unfiltered BF16. No old base score is reused and no optimizer update runs here.' if fresh else 'Optional executable second answer on the selected board presentation. First answers are preserved; both phases share the original deadline. Selected first-answer control is explicitly reused. Evaluation only.' if second else 'Board-only prompt test on the unmodified base. R56 external-board control is explicitly reused; only the inline-board arm is new. Same 30 public evaluation tasks / 50 outputs and fully charged hour. No training.' if presentation else
            'Evaluation only, on the same 30 public evaluation tasks / 50 outputs. Each model gets up to one hour including startup, acceptance and cleanup. '+('The saved checkpoint74 weights are applied only to the trained arm and checked for a real effect before evaluation.' if checkpoint else 'ThinkingCap is a separate model; no RL checkpoint is applied.'))}
    if previous['current_work']['pilot_stop_reason']:
        previous['current_work']['note']+=' '+previous['current_work']['pilot_stop_reason']
    queued=payload.get('queued_successors') or []
    previous['current_work']['queued_next']=' '.join(q['description'] for q in queued)
    if queued:
        previous['current_work']['note'] += ' Queued: '+previous['current_work']['queued_next']
    audit = payload.get('training_audit') or {}
    if audit.get('status') == 'BLOCKED_FOR_UNAUDITED_CONTINUATION':
        previous['training_status'] = dict(status='invalid', title='R29 training was invalid; fresh RL follows prompt selection and rollout activation checks.',
            explanation='R29 updated the training weights, but every episode was generated by the unchanged base model. The affected older checkpoint evaluations also failed to apply the trained weights. R56 tests the saved weights with that serving defect fixed; it cannot validate the earlier training process.',
            audit_source=audit.get('evidence'))
        for arm in previous['arms']:
            if arm.get('run_id') == 'arc2_rlvr_harness_dense_r29_20260922':
                arm.update(status='invalid_training', comparison_eligible=False,
                           phase=previous['training_status']['explanation'])
    previous['recent_evaluations'] = recent_evaluations(previous['arms'], snapshot['run_id'])
    for group in previous['recent_evaluations']:
        group['started_unix'] = payload.get('run_started', {}).get(group['run_id'])
    previous['generated_unix'] = payload['generated_unix']
    previous['terminal_history_synced'] = terminal_runs_synced(previous)
    previous['refresh_mode'] = 'active experiment refreshed; archived full traces retained locally'
    merge_fresh_training(previous,payload)
    return previous


def refresh_active_comparison():
    if not DEST.is_file():
        return False
    previous = json.loads(DEST.read_text())
    completed = [a['run_id']+'/'+a['arm'].rsplit('_', 1)[-1] for a in previous.get('arms', [])
                 if a.get('status') == 'complete' and a.get('rows') and
                 all(a['arm']+'/'+r['task_id'] in previous.get('details', {}) for r in a['rows'])]
    script = REMOTE_ACTIVE.replace('known_completed=[] # LOCAL_COMPLETED_ARMS',
                                   'known_completed='+repr(completed))
    script = script.replace('known_terminal_runs=[] # LOCAL_TERMINAL_RUNS',
                            'known_terminal_runs='+repr(terminal_runs_synced(previous)))
    proc = subprocess.run(['ssh', '-o', 'ConnectTimeout=10', 'ubuntu@192.222.56.189', 'python3 -'],
        input=script.encode(), capture_output=True, timeout=75, check=True)
    payload = json.loads(gzip.decompress(proc.stdout))
    if not payload.get('snapshot'):
        return False
    data = merge_active_snapshot(previous, payload)
    temp = DEST.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, separators=(',', ':')))
    temp.replace(DEST)
    return True


REMOTE = r'''
import json,time,pathlib,subprocess
root=pathlib.Path('/lambda/nfs/east-3/arc2026-drm/runs')
queue=root/'arc2_rlvr_public15_untimed_nostep_ctx256_queue_20260921'
order=['checkpoint_48','base','checkpoint_12','checkpoint_19','checkpoint_34']
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
stopped=read(queue/'STOPPED_BY_USER.json')
current=(queue/'CURRENT_ARM').read_text().strip() if (queue/'CURRENT_ARM').exists() else None
alive=subprocess.run(['systemctl','--user','is-active','arc-rlvr-public15-untimed-nostep-ctx256-20260921'],capture_output=True,text=True).stdout.strip()=='active'
panel=read(root/'arc2_rlvr_checkpoint_48_public15_untimed_nostep_ctx256_20260921/challenges.json')
solutions=read(pathlib.Path('/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json'))
arms=[];details={}
for name in order:
 run=root/('arc2_rlvr_'+name+'_public15_untimed_nostep_ctx256_20260921')
 result=read(run/'RESULT.json'); records=read(run/name/'records.json').get('records',[])
 score=result.get('arms',{}).get(name,{}).get('score',{})
 status='complete' if result else ('running' if current==name and alive else 'queued' if not run.exists() else 'interrupted')
 if stopped and not result:status='stopped' if run.exists() else 'cancelled'
 if status=='running' and not run.exists():status='waiting_gpu'
 elif status=='running' and not (run/'SERVER_READY.json').exists():status='starting_server'
 rows=[]
 for tid,task in panel.items():
  rs=[r for r in records if r.get('task_id')==tid]
  scored=next((r for r in score.get('tasks',[]) if r['task_id']==tid),{})
  by_index={int(r['test_index']):r for r in rs}
  done=set(by_index)==set(range(len(task['test'])))
  if done and tid in solutions:
   h1=sum(isinstance(by_index[i].get('attempt_1'),list) and by_index[i]['attempt_1']==gold for i,gold in enumerate(solutions[tid]))
   h2=sum(any(isinstance(by_index[i].get(a),list) and by_index[i][a]==gold for a in ('attempt_1','attempt_2')) for i,gold in enumerate(solutions[tid]))
   scored=dict(top1_hits=h1,top2_hits=h2,top1_points=h1/len(task['test']),top2_points=h2/len(task['test']))
  terminal=('PASS' if scored.get('top2_hits')==len(task['test']) else 'PARTIAL' if scored.get('top2_hits',0)>0 else 'FAIL') if scored else 'RETURNED'
  if any(r.get('error') for r in rs):
   terminal='NO SOLVER' if all(r.get('source_written') is False for r in rs) else 'TRAINING FAIL' if all(str(r.get('error','')).startswith('FAILED on training pairs') for r in rs) else 'HARNESS ERROR'
  rows.append(dict(task_id=tid,complete=done,status=('ERROR' if any(r.get('error') for r in rs) else 'RETURNED') if done else ('NOT RETURNED' if result else 'WAITING FOR SERVER' if status=='starting_server' else status.upper()),query_count=len(task['test']),top1_hits=scored.get('top1_hits'),top2_hits=scored.get('top2_hits'),official_top1_points=scored.get('top1_points'),official_top2_points=scored.get('top2_points'),training_ok=all(r.get('training_ok_final') for r in rs) if rs else None,seconds=max((r.get('seconds') or 0 for r in rs),default=None)))
  first=rs[0] if rs else {}
  if done:rows[-1]['status']=terminal
  details[name+'/'+tid]=dict(task_id=tid,arm='untimed_'+name,task=task,status=rows[-1]['status'],score_status='host-scored' if scored else 'pending',prompts=[first['prompt']] if first.get('prompt') else [],reasoning=[first.get('reasoning')],source=first.get('solver_source_final'),tool_trace=[first.get('tool_trace')],error=[r['error'] for r in rs if r.get('error')],output=[dict(test_index=r.get('test_index'),attempt_1=r.get('attempt_1'),attempt_2=r.get('attempt_2')) for r in rs],expected=solutions.get(tid) if done else None,rlm=[],provenance='Public evaluation: fixed first 15 IDs of holdout30; no time cap')
 score.update(query_top1=sum(r['top1_hits'] or 0 for r in rows),query_top2=sum(r['top2_hits'] or 0 for r in rows))
 started=read(run/'STARTED.json').get('started_unix')
 elapsed=result.get('shared_startup_to_cleanup_seconds') or ((stopped.get('stopped_unix') or time.time())-started if started else None)
 arms.append(dict(arm='untimed_'+name,run_id=run.name,title='RLVR '+name.replace('_',' ')+' · public15 · untimed',status=status,phase='Stopped early: partial results only; remaining BF16 evaluations cancelled' if stopped and not result else 'No task or run wall-clock limit · completed items scored live, host-side' if not result else 'Finished · output errors require trace review' if score.get('error_queries') else 'Finished · host scored',rows=rows,task_count=15,query_count=sum(len(t['test']) for t in panel.values()),complete_tasks=sum(r['complete'] for r in rows),concurrency=15,budget_seconds=None,elapsed_seconds=elapsed,source=str(run),top1_hits=score.get('query_top1'),top2_hits=score.get('query_top2'),official_top1_points=score.get('official_top1_points'),official_top2_points=score.get('official_top2_points'),tokens={'total':result.get('arms',{}).get(name,{}).get('tokens',{}).get('total_tokens')}))
matched=root/'arc2_rlvr_nvfp4_checkpoints_dev8_20260922'
matched_result=read(matched/'RESULT.json')
matched_panel=read(matched/'PANEL.json')
for name in ['base','checkpoint_12','checkpoint_19','checkpoint_34','checkpoint_48']:
 arm=(matched_result.get('arms') or {}).get(name) or {}
 score=arm.get('score') or {}
 if not score:
  continue
 rows=[]
 for row in score.get('tasks') or []:
  rows.append(dict(task_id=row['task_id'],complete=True,status='PASS' if row.get('top2_hits') else 'FAIL',query_count=row.get('queries',1),top1_hits=row.get('top1_hits'),top2_hits=row.get('top2_hits'),official_top1_points=row.get('top1_points'),official_top2_points=row.get('top2_points'),training_ok=None,seconds=row.get('seconds')))
 arms.append(dict(arm='dev8_'+name,run_id=matched.name,title='RLVR '+name.replace('_',' ')+' · frozen dev8',status='complete',phase='Finished · matched NVFP4 checkpoint comparison · host scored',rows=rows,task_count=8,query_count=8,complete_tasks=8,concurrency=3,budget_seconds=1200,elapsed_seconds=matched_result.get('shared_startup_to_cleanup_seconds'),source=str(matched),top1_hits=score.get('query_top1'),top2_hits=score.get('query_top2'),official_top1_points=score.get('official_top1_points'),official_top2_points=score.get('official_top2_points'),tokens={'total':(arm.get('tokens') or {}).get('total_tokens')}))
training_root=root/'arc2_rlvr_harness_dense_r29_20260922'
training=training_root/'work/campaign'
controller=read(training_root/'work/ORCHESTRATOR_STATUS.json')
training_status=read(training/'STATUS.json') or controller or read(training_root/'STATUS.json')
evaluation_root=root/'arc2_rlvr_matched_dev32_r32_20260923'
evaluation=evaluation_root/'work/dev32'
evaluation_status=read(evaluation/'STATUS.json')
evaluation_alive=subprocess.run(['systemctl','--user','is-active','arc-rlvr-matched-dev32-r32-20260923.service'],capture_output=True,text=True).stdout.strip()=='active'
training_started=read(training/'STARTED.json').get('started_unix')
training_task=training_status.get('task_id')
if not training_task and training_status.get('group') is not None:
 training_task=read(training/('group_%03d'%training_status['group'])/'IDENTITY.json').get('task_id')
if controller.get('phase') in ('evaluating_dev32','campaign_and_evaluation_completed','failed'):
 training_status={**training_status,**controller}
if evaluation_alive and evaluation_status.get('phase') not in ('failed','completed'):
 training_status={'phase':'evaluating_dev32','completed_updates':74}
runtime_root=root/'arc2_rlvr_runtime_fast_20260922'
runtime_status=read(runtime_root/'STATUS.json')
if controller.get('phase')=='waiting_for_runtime_acceptance':training_status={**training_status,'phase':runtime_status.get('phase','waiting_for_runtime_acceptance')}
smoke_result=read(root/'arc2_rlvr_harness_dense_r25_20260922/work/smoke/update_058/RESULT.json')
training_alive=subprocess.run(['systemctl','--user','is-active','arc-rlvr-harness-dense-r29-20260922'],capture_output=True,text=True).stdout.strip()=='active'
runtime_alive=bool(subprocess.run(['systemctl','--user','list-units','--plain','--no-legend','--state=active','arc-rlvr-fast-*','arc-rlvr-full-context-*'],capture_output=True,text=True).stdout.strip())
runtime_stages=sorted(runtime_root.glob('acceptance*/STATUS.json'),key=lambda p:p.stat().st_mtime)
runtime_stage=read(runtime_stages[-1]).get('phase') if runtime_stages else None
runtime_waiting=runtime_alive and (not training_alive or controller.get('phase')=='waiting_for_runtime_acceptance')
gpu_line=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
matched_scores={name:(arm.get('score') or {}).get('official_top2_points') for name,arm in (matched_result.get('arms') or {}).items()}
dataset=root/'arc2_rlvr_setup_20260917_r1/dataset_official_v1'
development=(read(dataset/'MANIFEST.json').get('splits') or {}).get('development') or {}
eval_dataset=root/'arc2_rlvr_setup_20260917_r1/dataset_holdout30_v3'
eval_manifest=read(eval_dataset/'MANIFEST.json')
source_by_task=eval_manifest.get('source_by_task',{})
def dev32_snapshot(run_root):
 folder=run_root/'work/dev32'
 plan=read(folder/'PLAN.json')
 own_dataset=pathlib.Path(plan.get('dataset_path') or dataset)
 status=read(folder/'STATUS.json')
 stopped=read(run_root/'STOPPED_BY_POLICY.json')
 if stopped:status={**status,'phase':'stopped'}
 return dict(run_id=run_root.name,arm_namespace='rlvr_dev32_'+run_root.name,source=str(folder),
  panel=read(folder/'challenges.json'),solutions=read(own_dataset/'grader/development_solutions.json'),
  plan=plan,status=status,result=read(folder/'RESULT.json'),source_by_task=source_by_task,
  invalidation=read(run_root/'AUDIT_INVALIDATED.json'),policy_caveat=read(run_root/'AUDIT_POLICY_CAVEAT.json'),
  arms={name:dict(score=read(folder/name/'SCORE.json'),records=read(folder/name/'records.json').get('records',[])) for name in ('base','trained')})
dev32=dev32_snapshot(evaluation_root)
dev32_previous=dev32_snapshot(root/'arc2_rlvr_matched_dev32_r31_20260923')
qwen35_eval_root=root/'arc2_rlvr_qwen35_9b_matched_dev32_r43_20260923'
qwen35_eval=qwen35_eval_root/'work/dev32'
qwen35_eval_status=read(qwen35_eval/'STATUS.json')
qwen35_eval_result=read(qwen35_eval/'RESULT.json')
qwen35_eval_alive=subprocess.run(['systemctl','--user','is-active','arc2-rlvr-qwen35-9b-dev32-r43-20260923.service'],capture_output=True,text=True).stdout.strip()=='active'
qwen35_eval_snapshot=dev32_snapshot(qwen35_eval_root)
candidate_root=root/'arc2_rlvr_qwen35_9b_native_r40_20260923'
candidate=candidate_root/'work/dev8'
candidate_status=read(candidate/'STATUS.json')
candidate_result=read(candidate/'RESULT.json')
candidate_alive=subprocess.run(['systemctl','--user','is-active','arc2-rlvr-qwen35-9b-native-r40-20260923.service'],capture_output=True,text=True).stdout.strip()=='active'
candidate_server_alive=subprocess.run(['sudo','docker','inspect','-f','{{.State.Running}}','arc2-rlvr-qwen35-9b-native-r39'],capture_output=True,text=True).stdout.strip()=='true'
candidate_score=read(candidate/'SCORE.json')
candidate_previous_root=root/'arc2_rlvr_qwen35_9b_feas_r37_20260923'
candidate_previous=candidate_previous_root/'work/dev8'
candidate_previous_score=read(candidate_previous/'SCORE.json')
candidate_older_root=root/'arc2_rlvr_qwen36_feas_r33_20260923'
candidate_older=candidate_older_root/'work/dev8'
candidate_older_score=read(candidate_older/'SCORE.json')
capacity_root=root/'arc2_rlvr_qwen35_9b_capacity_r38_20260923'
capacity=capacity_root/'work/capacity'
capacity_status=read(capacity/'STATUS.json')
capacity_result=read(capacity/'RESULT.json')
capacity_alive=subprocess.run(['systemctl','--user','is-active','arc2-rlvr-qwen35-9b-capacity-r38-20260923.service'],capture_output=True,text=True).stdout.strip()=='active'
if candidate_score.get('charged_seconds_excluding_server_startup'):
 candidate_score['charged_seconds']=candidate_score['charged_seconds_excluding_server_startup']
candidate_snapshot=dict(run_id=candidate_root.name,arm_namespace='rlvr_candidate_'+candidate_root.name,
 source=str(candidate),panel=read(candidate/'challenges.json'),solutions=read(dataset/'grader/development_solutions.json'),
 policy_caveat=read(candidate_root/'AUDIT_POLICY_CAVEAT.json'),
 plan=read(candidate/'PLAN.json'),status={**candidate_status,'arm':'base'},
 result={'arms':{'base':candidate_score}} if candidate_result else {},
 arms={'base':dict(score=candidate_score,records=read(candidate/'records.json').get('records',[]))})
candidate_previous_snapshot=dict(run_id=candidate_previous_root.name,arm_namespace='rlvr_candidate_'+candidate_previous_root.name,
 source=str(candidate_previous),panel=read(candidate_previous/'challenges.json'),solutions=read(dataset/'grader/development_solutions.json'),
 plan=read(candidate_previous/'PLAN.json'),status={'phase':'completed','arm':'base'},
 result={'arms':{'base':candidate_previous_score}},
 arms={'base':dict(score=candidate_previous_score,records=read(candidate_previous/'records.json').get('records',[]))})
candidate_older_snapshot=dict(run_id=candidate_older_root.name,arm_namespace='rlvr_candidate_'+candidate_older_root.name,
 source=str(candidate_older),panel=read(candidate_older/'challenges.json'),solutions=read(dataset/'grader/development_solutions.json'),
 plan=read(candidate_older/'PLAN.json'),status={'phase':'completed','arm':'base'},
 result={'arms':{'base':candidate_older_score}},
 arms={'base':dict(score=candidate_older_score,records=read(candidate_older/'records.json').get('records',[]))})
evaluation_completed=evaluation_status.get('phase')=='completed' and bool(read(evaluation/'RESULT.json'))
work=dict(
 title='RLVR runtime validation · checkpoint 67 preserved' if runtime_waiting else 'RLVR matched development32 evaluation' if evaluation_alive or evaluation_completed or controller.get('phase') in ('evaluating_dev32','campaign_and_evaluation_completed') else 'RLVR full-gradient training from checkpoint 67',
 phase=(runtime_stage or runtime_status.get('phase','testing_runtime')) if runtime_waiting else (evaluation_status.get('phase','starting_server') if evaluation_alive or evaluation_completed else training_status.get('phase','starting') if training_alive else 'stopped'),
 failed=None if evaluation_alive or evaluation_completed else evaluation_status.get('error') or training_status.get('error'),
 merge_complete=True,
 note=('The 65,536-token backward capacity check passed. ' if runtime_status.get('phase')=='passed' else 'Full 65,536-token gradient coverage requires a hardware capacity check. ')+'Fused kernels failed gradient parity and are not used for training. Broad source/size-balanced curriculum; thinking-enabled rescue; one extended four-sibling wave when no solver is written. Groups with no written solver are recorded and skip the optimizer. Full disjoint dev32 base/checkpoint comparison follows training automatically. Training diagnostics do not establish score improvement.',
 run_id=evaluation_root.name if evaluation_alive or evaluation_completed else training_root.name,
 completed_updates=training_status.get('completed_updates') or 67,
 new_updates=training_status.get('new_updates'),
 elapsed_seconds=(time.time()-runtime_status['observed_unix']) if runtime_waiting and runtime_status.get('observed_unix') else (time.time()-evaluation_status['started_unix']) if evaluation_alive and evaluation_status.get('started_unix') else (time.time()-training_started) if training_alive and training_started else training_status.get('elapsed_seconds') if training_alive else None,
 target_updates=74,
 task_id=training_task,
 gpu=gpu_line,
 matched_scores=matched_scores,
 training_data=dict(source='Official ARC-AGI-2 only; no augmentation or NVARC',pool_tasks=1058,official_training_tasks=976,official_evaluation_tasks=82,holdout30_excluded=True,development32_excluded=True,visible_cell_filter='none; all sizes',group_source_mix='50% official evaluation / 50% official training; size quartiles',siblings_per_group='4 initially, at most 8 after one bounded no-write retry'),
 dev_panel=dict(**development,title='Frozen development32',selection='Entire pre-existing frozen development split; multiple-test tasks first; no query outcomes used',task_disjoint_from_train=True,query_labels_visible_to_generation=False),
 source=str(evaluation) if evaluation_alive or evaluation_completed else str(training),
)
if candidate_alive or candidate_server_alive or candidate_result or candidate_status:
 work.update(title='Qwen3.5-9B model-native bounded baseline',
  phase=candidate_status.get('phase','starting_server' if candidate_server_alive else 'starting'),failed=candidate_status.get('error'),
  run_id=candidate_root.name,source=str(candidate),elapsed_seconds=candidate_status.get('elapsed_seconds'),
  completed_updates=None,new_updates=None,target_updates=None,matched_scores={},
  note='R39 model-native alias attempt failed before generation because a compaction route was still pinned to qwen38. R40 repairs that fail-closed route and reruns the same eight fixed dev32 tasks/seed at c4, host-only scoring. R37 alias baseline scored 2/9 in 91.18 seconds; R33 35B scored 3/9 in 647.01 seconds.')
if (capacity_alive or capacity_result or capacity_status) and not (candidate_alive or candidate_server_alive or candidate_result or candidate_status):
 work.update(title='Qwen3.5-9B full-context training acceptance',
  phase=capacity_status.get('phase','starting'),failed=capacity_status.get('error'),
  run_id=capacity_root.name,source=str(capacity),completed_updates=None,new_updates=None,target_updates=None,matched_scores={},
  note='R37 Qwen3.5-9B scored 2/9 in 91.18 warm seconds on the same bounded dev8 panel where Qwen3.6-35B scored 3/9 in 647.01 seconds. R38 checks 9B gradient parity, a complete 65,536-token backward and one synthetic AdamW step. This is training-capacity evidence, not an RL or score gain.')
pilot_root=root/'arc2_rlvr_qwen35_9b_pilot_r41_20260923'
pilot=pilot_root/'work/campaign'
pilot_status=read(pilot/'STATUS.json')
pilot_result=read(pilot/'RESULT.json')
pilot_alive=subprocess.run(['systemctl','--user','is-active','arc2-rlvr-qwen35-9b-pilot-r41-20260923.service'],capture_output=True,text=True).stdout.strip()=='active'
if pilot_alive or pilot_status or pilot_result:
 pilot_started=read(pilot/'STARTED.json').get('started_unix')
 work.update(title='Qwen3.5-9B bounded ARC2 RL pilot',
  phase=pilot_status.get('phase','starting_server' if pilot_alive else 'stopped'),
  failed=pilot_status.get('error'),run_id=pilot_root.name,source=str(pilot),
  elapsed_seconds=time.time()-pilot_started if pilot_alive and pilot_started else pilot_status.get('elapsed_seconds'),
  task_id=pilot_status.get('task_id'),completed_updates=pilot_status.get('completed_updates',0),
  new_updates=pilot_status.get('new_updates',0),target_updates=1,matched_scores={},
  note='R40 model-native Qwen3.5-9B scored 3/9 in 151.26 warm seconds on the fixed dev8 subset; R33 Qwen3.6-35B scored 3/9 in 647.01 seconds with a client alias. R41 starts from the pristine 9B adapter, targets one verified full-context optimizer update, and excludes holdout30 and dev32 from training. No RL score gain is established until a fresh matched evaluation.')
if qwen35_eval_alive or qwen35_eval_status or qwen35_eval_result:
 work.update(title='Qwen3.5-9B matched development32 evaluation',
  phase=qwen35_eval_status.get('phase','starting_server' if qwen35_eval_alive else 'stopped'),
  failed=qwen35_eval_status.get('error'),run_id=qwen35_eval_root.name,
  source=str(qwen35_eval),task_id=None,completed_updates=1,new_updates=1,target_updates=1,
  elapsed_seconds=qwen35_eval_status.get('elapsed_seconds'),matched_scores={},
  note='R41 completed one verified 9B full-gradient optimizer update. R43 runs fresh model-native base versus trained arms on all 32 frozen disjoint development tasks (33 outputs), c15 rolling queue and one hour per arm. Scores are host-only and appear as outputs return; no protected holdout is used.')
if qwen35_eval_snapshot.get('invalidation'):
 work.update(title='9B evaluation invalidated: serving parser failure',phase='invalid',
  note='R43 was stopped: old vLLM swallowed tool calls. R41 training is quarantined. The corrected serving path passed R44; rescue scheduling also required repair. No 9B RL gain is established.')
repair_root=root/'arc2_rlvr_rescue_repair_dev32_r45_20260923'
repair_folder=repair_root/'work/dev32'
repair_status=read(repair_root/'work/STATUS.json')
repair_run_status=read(repair_folder/'STATUS.json')
repair_snapshot=dev32_snapshot(repair_root)
repair_result=read(repair_folder/'RESULT.json')
repair_score=read(repair_folder/'SCORE.json')
if repair_status:
 repair_snapshot.update(status={**repair_run_status,'arm':'base'},
  result={'arms':{'base':repair_score}} if repair_result else {},
  arms={'base':dict(score=repair_score,records=read(repair_folder/'records.json').get('records',[]))})
 work.update(title='Qwen3.5-9B corrected rescue baseline · development32',
  phase=repair_run_status.get('phase') or repair_status.get('phase'),failed=repair_status.get('error'),
  run_id=repair_root.name,source=str(repair_folder),completed_updates=0,new_updates=0,target_updates=None,
  elapsed_seconds=repair_run_status.get('elapsed_seconds'),
  note='Pinned vLLM 0.27.1; native tool-call and exact-token probes passed. The old frozen scheduler silently disabled rescue after six unchanged-code turns. R45 restores a rescue reserve within the same one-hour clock, uses the pristine 9B adapter, and scores all frozen dev32 outputs host-side. Baseline only; no RL gain claimed. R31/R32 also lacked rescue and cannot decide the production-policy model choice.')
corrected_root=root/'arc2_rlvr_corrected_27b_dev32_r46_20260923'
corrected_controller=read(corrected_root/'work/ORCHESTRATOR_STATUS.json')
corrected_snapshot=dev32_snapshot(corrected_root)
if corrected_controller:
 if not corrected_snapshot['panel']:
  corrected_snapshot['panel']=read(dataset/'actor/development_challenges.json')
 if corrected_controller.get('phase')=='queued_after_r45':
  work['note'] += ' R46 is queued to compare preserved 27B base and checkpoint74 with the corrected rescue policy after this run.'
 else:
  corrected_status=corrected_snapshot['status'] or corrected_controller
  work.update(title='Qwen3.8-27B corrected rescue comparison · development32',
   phase=corrected_status.get('phase'),failed=corrected_status.get('error'),
   run_id=corrected_root.name,source=corrected_snapshot['source'],
   elapsed_seconds=corrected_status.get('elapsed_seconds'),
   completed_updates=74,new_updates=0,target_updates=None,
   note='Fresh base versus preserved checkpoint74, pinned vLLM 0.27.1, corrected rescue reserve, c15 and one hour per arm on all frozen dev32. R31/R32 disabled rescue and cannot decide this policy. No optimizer updates. The 9B baseline uses different sampling/precision; compare within-model RL changes first.')
evalonly_root=root/'arc2_rlvr_holdout30_r48_20260923'
evalonly_snapshot=dev32_snapshot(evalonly_root)
if evalonly_snapshot['panel']:
 evaluation_state=evalonly_snapshot['status']
 work.update(title='Qwen3.8-27B · public holdout30 · base vs checkpoint74',
  phase=evaluation_state.get('phase'), failed=evaluation_state.get('error'),
  run_id=evalonly_root.name, source=evalonly_snapshot['source'],
  elapsed_seconds=evaluation_state.get('elapsed_seconds'),
  completed_updates=74,new_updates=0,target_updates=None,
  training_data=None,
  dev_panel=dict(title='Existing public holdout30',is_holdout30=True,**eval_manifest['splits']['development']),
  note='Existing holdout30: 30 official evaluation tasks, 50 outputs, no official training tasks. Excluded from RL training; no additional panel is reserved. This is the main development comparison requested by the user, not an untouched final test. Mixed-panel runs are sanity checks only. Corrected rescue, c15 rolling queue, multiple-test first, one hour per arm. Future RL pool: 1,000 official training plus 90 public evaluation tasks.')
reclaim_root=root/'arc2_rlvr_rescue_reclaim_r49_20260923'
reclaim_snapshot=dev32_snapshot(reclaim_root)
if reclaim_snapshot['panel']:
 reclaim_status=reclaim_snapshot['status']
 work.update(title='Qwen3.8-27B · holdout30 · rescue budget repair · R49',
  phase=reclaim_status.get('phase'), failed=reclaim_status.get('error'),
  run_id=reclaim_root.name, source=reclaim_snapshot['source'],
  elapsed_seconds=reclaim_status.get('elapsed_seconds'),
  completed_updates=74,new_updates=0,target_updates=None,
  training_data=None,
  dev_panel=dict(title='Existing public holdout30',is_holdout30=True,**eval_manifest['splits']['development']),
  note='R49 completed with reclaimed rescue time: base 7/50, checkpoint74 6/50; four outputs gained and five lost. Valid native tools; all receipts returned. This seed does not show an RL gain. Historical first-candidate capture then thinking repair differs from this policy; no long training or model rejection follows automatically. Holdout30 remains excluded from RL.')
firstcandidate_root=root/'arc2_rlvr_firstcandidate_ablation_r50_20260923'
firstcandidate_snapshot=dev32_snapshot(firstcandidate_root)
if firstcandidate_snapshot['panel']:
 firstcandidate_status=firstcandidate_snapshot['status']
 work.update(title='Qwen3.8-27B · holdout30 · first-candidate rescue ablation · R50',
  phase=firstcandidate_status.get('phase'),failed=firstcandidate_status.get('error'),
  run_id=firstcandidate_root.name,source=firstcandidate_snapshot['source'],
  elapsed_seconds=firstcandidate_status.get('elapsed_seconds'),
  completed_updates=74,new_updates=0,target_updates=None,training_data=None,
  dev_panel=dict(title='Existing public holdout30',is_holdout30=True,**eval_manifest['splits']['development']),
  note='Explicit rescue-workflow ablation: commit the first candidate without thinking, check it on training pairs, then restore thinking for repairs when needed. All other R49 settings remain fixed: same holdout30, seed, c15, one hour per arm, prompts, compaction and reclaimed rescue time. Fresh base/checkpoint74 pair; no optimizer update or automatic policy promotion. R49 scored 7/50 versus 6/50.')
acceptance_root=root/'arc2_thinkingcap_acceptance_r51_20260923'
acceptance=read(acceptance_root/'solver_explicit/RESULT.json') or read(acceptance_root/'solver/RESULT.json')
acceptance_status=read(acceptance_root/'solver_explicit/canary/STATUS.json') or read(acceptance_root/'solver/canary/STATUS.json')
if acceptance_status:
 work.update(title='ThinkingCap-Qwen3.8-27B · native solver acceptance · R51',
  phase=acceptance_status.get('phase'),failed=acceptance_status.get('error'),run_id=acceptance_root.name,
  source=str(acceptance_root),completed_updates=0,new_updates=0,target_updates=None,training_data=None,
  elapsed_seconds=acceptance_status.get('elapsed_seconds'),
  note='Official pinned weights verified on GH200. This is a training-task solver delivery check, not a holdout score. New evaluator separates actual attempts from administrative receipts and checks explicit sampling/thinking requests.')
thinkingcap_root=root/'arc2_thinkingcap_matched_holdout30_r52_20260923'
if (root/'arc2_thinkingcap_matched_holdout30_r53_20260923/work/compare/PLAN.json').exists():
 thinkingcap_root=root/'arc2_thinkingcap_matched_holdout30_r53_20260923'
comparison=thinkingcap_root/'work/compare'
comparison_plan=read(comparison/'PLAN.json')
comparison_status=read(comparison/'STATUS.json')
thinkingcap_snapshot={}
if comparison_plan:
 active_arm=comparison_status.get('arm')
 arm_live=read(comparison/str(active_arm)/'eval/STATUS.json') if active_arm else {}
 thinkingcap_snapshot=dict(run_id=thinkingcap_root.name,arm_namespace='thinkingcap_'+thinkingcap_root.name,source=str(comparison),
  panel=read(eval_dataset/'actor/development_challenges.json'),solutions=read(eval_dataset/'grader/development_solutions.json'),
  plan=comparison_plan,status={**comparison_status,**arm_live},result=read(comparison/'RESULT.json'),
  source_by_task=source_by_task,arms={name:dict(score=read(comparison/name/'SCORE.json') or read(comparison/name/'eval/SCORE.json'),
   records=read(comparison/name/'eval/records.json').get('records',[])) for name in ('base','thinkingcap')})
 work.update(title='Unmodified base vs ThinkingCap · holdout30 · corrected evaluation · R53',
  phase=thinkingcap_snapshot['status'].get('phase'),failed=thinkingcap_snapshot['status'].get('error'),
  run_id=thinkingcap_root.name,source=str(comparison),completed_updates=0,new_updates=0,target_updates=None,
  elapsed_seconds=arm_live.get('elapsed_seconds'),training_data=None,
  note='Fresh base and ThinkingCap; same vLLM0.29/qwen3_xml, explicit xhigh thinking/sampling, original task prompt, default compaction, independent candidate capture then repair. Existing holdout30: 30 evaluation tasks, 50 outputs. One-hour total per arm includes startup and cleanup. No checkpoint74 adapter or training update. Errors and unattempted outputs remain visible.')
payload=dict(generated_unix=time.time(),arms=arms,details=details,current_work=work,dev32_snapshot=dev32,dev32_previous_snapshot=dev32_previous,qwen35_eval_snapshot=qwen35_eval_snapshot,candidate_snapshot=candidate_snapshot,candidate_previous_snapshot=candidate_previous_snapshot,candidate_older_snapshot=candidate_older_snapshot,repair_snapshot=repair_snapshot,corrected_snapshot=corrected_snapshot,evalonly_snapshot=evalonly_snapshot,reclaim_snapshot=reclaim_snapshot,firstcandidate_snapshot=firstcandidate_snapshot,thinkingcap_snapshot=thinkingcap_snapshot)
import gzip,sys
sys.stdout.buffer.write(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),compresslevel=1,mtime=0))
'''

if __name__ == '__main__':
    while True:
        try:
            cycle_started = time.monotonic()
            if refresh_active_comparison():
                print(json.dumps({'event': 'dashboard_active_refreshed',
                                  'cycle_seconds': round(time.monotonic()-cycle_started, 2)}), flush=True)
                time.sleep(30)
                continue
            # Full archived traces now exceed 250 MB. Compress explicitly at
            # a low CPU cost and allow their transfer to complete; retain all
            # prompt, solver, tool-call and scoring evidence.
            proc = subprocess.run(['ssh', '-o', 'ConnectTimeout=10', 'ubuntu@192.222.56.189', 'python3 -'], input=REMOTE.encode(), capture_output=True, timeout=120, check=True)
            data = json.loads(gzip.decompress(proc.stdout))
            evaluation_arms, evaluation_details = matched_evaluation_arms(data.pop('dev32_snapshot',{}))
            previous_arms, previous_details = matched_evaluation_arms(data.pop('dev32_previous_snapshot',{}))
            qwen35_eval_arms, qwen35_eval_details = matched_evaluation_arms(data.pop('qwen35_eval_snapshot',{}))
            repair_arms, repair_details = matched_evaluation_arms(data.pop('repair_snapshot',{}))
            corrected_arms, corrected_details = matched_evaluation_arms(data.pop('corrected_snapshot',{}))
            evalonly_arms, evalonly_details = matched_evaluation_arms(data.pop('evalonly_snapshot',{}))
            reclaim_arms, reclaim_details = matched_evaluation_arms(data.pop('reclaim_snapshot',{}))
            firstcandidate_arms, firstcandidate_details = matched_evaluation_arms(data.pop('firstcandidate_snapshot',{}))
            thinkingcap_arms, thinkingcap_details = matched_evaluation_arms(data.pop('thinkingcap_snapshot',{}))
            for arm in thinkingcap_arms:
                arm['title'] = 'Corrected holdout30 comparison · '+('unmodified base' if arm['arm'].endswith('_base') else 'ThinkingCap')
            for arm in firstcandidate_arms:
                arm['title'] = 'Qwen3.8-27B · holdout30 · first-candidate rescue ablation · '+('base' if arm['arm'].endswith('_base') else 'checkpoint 74')
            for arm in reclaim_arms:
                arm['title'] = 'Qwen3.8-27B · holdout30 · reclaimed rescue time · '+('base' if arm['arm'].endswith('_base') else 'checkpoint 74')
            for arm in corrected_arms:
                arm['title'] = 'Qwen3.8-27B · mixed sanity panel · '+('base' if arm['arm'].endswith('_base') else 'checkpoint 74')
            repair_arms = [arm for arm in repair_arms if arm['arm'].endswith('_base')]
            for arm in repair_arms:
                arm['title'] = 'Qwen3.5-9B · mixed sanity panel baseline'
            for arm in qwen35_eval_arms:
                arm['title'] = 'Qwen3.5-9B · fresh matched development32 · '+('base' if arm['arm'].endswith('_base') else 'trained')
                arm['concurrency'] = 15
            candidate_arms, candidate_details = matched_evaluation_arms(data.pop('candidate_snapshot',{}))
            candidate_arms = [arm for arm in candidate_arms if arm['arm'].endswith('_base')]
            for arm in candidate_arms:
                arm['title'] = 'Qwen3.5-9B · model-native development8 baseline'
                arm['concurrency'] = 4
            candidate_previous_arms, candidate_previous_details = matched_evaluation_arms(data.pop('candidate_previous_snapshot',{}))
            candidate_previous_arms = [arm for arm in candidate_previous_arms if arm['arm'].endswith('_base')]
            for arm in candidate_previous_arms:
                arm['title'] = 'Qwen3.5-9B · alias development8 baseline'
                arm['concurrency'] = 4
            candidate_older_arms, candidate_older_details = matched_evaluation_arms(data.pop('candidate_older_snapshot',{}))
            candidate_older_arms = [arm for arm in candidate_older_arms if arm['arm'].endswith('_base')]
            for arm in candidate_older_arms:
                arm['title'] = 'Qwen3.6-35B-A3B · alias development8 baseline'
                arm['concurrency'] = 4
            data['arms'] = thinkingcap_arms + firstcandidate_arms + reclaim_arms + evalonly_arms + corrected_arms + repair_arms + qwen35_eval_arms + candidate_arms + candidate_previous_arms + candidate_older_arms + evaluation_arms + previous_arms + data['arms']
            data['details'].update(thinkingcap_details)
            data['details'].update(firstcandidate_details)
            data['details'].update(reclaim_details)
            data['details'].update(evalonly_details)
            data['details'].update(corrected_details)
            data['details'].update(repair_details)
            data['details'].update(evaluation_details)
            data['details'].update(previous_details)
            data['details'].update(qwen35_eval_details)
            data['details'].update(candidate_details)
            data['details'].update(candidate_previous_details)
            data['details'].update(candidate_older_details)
            history_path = DEST.parent / 'arc2_rlvr_harness_dense_r29_20260922' / 'LIVE_STATUS.json'
            if not history_path.exists():
                history_path = DEST.parent / 'arc2_rlvr_harness_dense_r28_20260922' / 'LIVE_STATUS.json'
            if history_path.exists():
                history_live = json.loads(history_path.read_text())
                history = history_live.get('training_history') or []
                work = data.get('current_work') or {}
                if history:
                    data['arms'].append({
                        'arm': 'arc2_rlvr_harness_dense_r29_20260922',
                        'run_id': 'arc2_rlvr_harness_dense_r29_20260922',
                        'title': 'Qwen-27B harness-adaptation RL · updates 1–74',
                        'status': 'complete',
                        'phase': 'completed',
                        'rows': [], 'task_count': 74, 'query_count': None,
                        'complete_tasks': 74,
                        'concurrency': 4, 'budget_seconds': None,
                        'elapsed_seconds': history_live.get('elapsed_seconds'),
                        'source': str(DEST.parent / 'arc2_rlvr_harness_dense_r29_20260922'), 'top1_hits': None, 'top2_hits': None,
                        'official_top1_points': None, 'official_top2_points': None,
                        'tokens': {'available': False},
                        'training_history': history,
                        'campaign_group_stats': history_live.get('campaign_group_stats') or {},
                        'training_diagnostics': history_live.get('training_diagnostics') or {},
                    })
            DEST.parent.mkdir(parents=True, exist_ok=True)
            tmp = DEST.with_suffix('.tmp')
            tmp.write_text(json.dumps(data))
            tmp.replace(DEST)
            print(json.dumps({'event': 'dashboard_refreshed',
                              'cycle_seconds': round(time.monotonic() - cycle_started, 2),
                              'compressed_bytes': len(proc.stdout)}), flush=True)
        except Exception as exc:
            print(str(exc), flush=True)
        time.sleep(30)
