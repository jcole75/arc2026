import importlib
from pathlib import Path
import pytest


@pytest.mark.parametrize('chain,expected',[
    ([],2),
    ([{'optimizer_updates':3,'positive_served_effect':True}],2),
    ([{'optimizer_updates':4,'positive_served_effect':True,'result_sha256':'r',
       'serving_receipt_sha256':'s','canary_acceptance_sha256':'c','next_policy_group_sha256':'g'}],2),
    ([{'optimizer_updates':3,'positive_served_effect':True,'adapter_sha256':'a',
       'optimizer_sha256':'o','result_sha256':'r','serving_receipt_sha256':'s',
       'canary_acceptance_sha256':'c','next_policy_group_sha256':'g',
       'new_adapter_used_for_next_generation':True,
       'matched_holdout_evaluation_required':True}],3),
])
def test_saved_optimizer_waits_for_complete_contiguous_acceptance_chain(monkeypatch,chain,expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{},'details':{'archive':'retained'}}
    fresh={'run_id':'arc2_fresh_rl_r70_20260924','source':'/r70','plan_unix':30,
        'comparison_plan_unix':10,'plan':{'mode':'fresh_pilot','initial_updates':2,'target_updates':4},
        'status':{'phase':'updated_policy_rollouts','completed_updates':3},
        'updated_gate':{'status':'PASS'},'accepted_update_chain':chain}
    module.merge_fresh_training(previous,{'fresh_rl':fresh})
    work=previous['current_work']
    assert work['completed_updates']==expected
    assert work['optimizer_updates_completed']==3
    assert work['update_acceptance_pending']==(expected<3)
    assert ('complete post-update acceptance chain is pending' in work['note'])==(expected<3)
    assert previous['details']=={'archive':'retained'}


@pytest.mark.parametrize('current_target,queued_target',[(4,8),(8,8)])
def test_eight_update_cadence_keeps_attempt_limit_and_comparison_target_distinct(monkeypatch,current_target,queued_target):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{},'details':{'old':'retained'}}
    fresh={'run_id':'arc2_fresh_rl_r70_20260924','source':'/r70','plan_unix':30,
        'comparison_plan_unix':10,'plan':{'mode':'fresh_pilot','target_updates':current_target},
        'status':{'phase':'full_action_update','completed_updates':2}}
    module.merge_fresh_training(previous,{'fresh_rl':fresh,'queued_successors':[
        {'description':'R71 waits for R70, then continues to eight.','target_cumulative_updates':queued_target}]})
    assert previous['current_work']['target_updates']==current_target
    assert f'attempt stops at {current_target}' in previous['current_work']['note']
    assert 'evaluation is at 8' in previous['current_work']['note']
    assert previous['details']=={'old':'retained'}


def test_recovery_preserves_update_count_without_claiming_another_update(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{},'details':{'old':'retained'}}
    fresh={'run_id':'arc2_fresh_rl_r66_20260924','source':'/r66','plan_unix':30,
        'comparison_plan_unix':10,'plan':{'mode':'fresh_recovery','target_updates':2},
        'status':{'phase':'updated_policy_rollouts','completed_updates':2},
        'progress':{'phase':'backpropagation'},'updated_gate':{'status':'PASS'}}
    module.merge_fresh_training(previous,{'fresh_rl':fresh,'queued_successors':[
        {'description':'R67 waits for complete R66 recovery acceptance.'}]})
    work=previous['current_work']
    assert work['title']=='Fresh RL recovery · R66' and work['completed_updates']==2
    assert work['target_updates']==2 and work['optimizer_updates_permitted']==0
    assert work['training_progress']=={} and 'Zero optimizer updates' in work['note']
    assert 'R67' in work['queued_next'] and work['acceptance_result'] is None
    assert previous['details']=={'old':'retained'}


def test_queued_fresh_rl_does_not_hide_current_evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{'run_id':'r59','phase':'evaluating','note':'Current evaluation.'}}
    payload={'fresh_rl':{'run_id':'arc2_fresh_rl_r60_20260924','status':{'phase':'waiting_for_r59'}}}
    module.merge_fresh_training(previous,payload)
    assert previous['current_work']['run_id']=='r59'
    assert 'queued' in previous['current_work']['queued_next']


def test_fresh_training_is_visible_without_inventing_an_eval_score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{'run_id':'r59'},'details':{'archive':'retained'},'recent_evaluations':['r59']}
    payload={'gpu':'100%','fresh_rl':{'run_id':'arc2_fresh_rl_r60_20260924','source':'/r60',
        'plan_unix':20,'comparison_plan_unix':10,'status':{'phase':'full_action_update','completed_updates':0},
        'pristine_gate':{'status':'PASS'},'update':{},'result':{}}}
    module.merge_fresh_training(previous,payload)
    work=previous['current_work']
    assert work['run_id']=='arc2_fresh_rl_r60_20260924' and work['completed_updates']==0
    assert work['acceptance_result'] is None and 'accuracy result' in work['note']
    assert previous['details']=={'archive':'retained'} and previous['recent_evaluations']==['r59']


def test_fresh_training_charts_use_compact_lineage_separate_from_r29(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{},'details':{'r29/full':'retained'}}
    compact=[{
        'run_id':'arc2_fresh_rl_r73_20260924','mode':'fresh_pilot','status':'full_action_update',
        'initial_updates':8,'target_updates':32,'eventual_target_updates':64,
        'accepted_updates':list(range(9)),'saved_updates':[{
            'update':9,'saved':True,'fully_accepted':False,'gradient_norm':0.07,
            'replay_actions':91234,'update_seconds':2100,
        }],
        'groups':[{'index':1,'valid_siblings':4,'source_written':3,'training_perfect':2,
                   'query_exact_siblings':2,'rollout_tokens':91234,'selected_tokens':91234,
                   'disposition':'update_verified'}],
    }]
    fresh={'run_id':'arc2_fresh_rl_r73_20260924','source':'/r73','plan_unix':30,
        'comparison_plan_unix':10,'plan':{'mode':'fresh_pilot','initial_updates':8,
                                         'target_updates':32},
        'status':{'phase':'full_action_update','completed_updates':9},
        'compact_training':compact}
    module.merge_fresh_training(previous,{'fresh_rl':fresh})
    chart=previous['fresh_training']
    assert chart['lineage']=='fresh_pristine_rl'
    assert chart['runs'][0]['target_updates']==32
    assert chart['runs'][0]['eventual_target_updates']==64
    assert chart['runs'][0]['saved_updates'][0]['fully_accepted'] is False
    assert previous['current_work']['fresh_training'] is chart
    assert 'training_history' not in chart['runs'][0]
    assert previous['details']=={'r29/full':'retained'}


def test_nested_authorized_ceiling_wins_over_short_pilot_target(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    assert module.eventual_target_from_plan({
        'target_updates':32,
        'eventual_target_updates':32,
        'extended_contract':{'overall_authorized_ceiling':64},
    }) == 64


def test_compact_group_dedup_keeps_regenerated_attempts_distinct(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    runs=[
        {'run_id':'arc2_fresh_rl_r64_20260924','groups':[{
            'index':4,'task_id':'same-task','valid_siblings':3,
            'attempted_siblings':4,'disposition':'invalid_infrastructure',
        }]},
        {'run_id':'arc2_fresh_rl_r66_20260924','groups':[{
            'index':1,'task_id':'same-task','valid_siblings':4,
            'attempted_siblings':4,'disposition':'skip_no_signal',
        }]},
        {'run_id':'arc2_fresh_rl_r71_20260924','groups':[{
            'index':16,'task_id':'same-task','valid_siblings':4,
            'attempted_siblings':4,'disposition':'skip_no_signal',
        }]},
    ]
    deduped=module.deduplicate_compact_groups(runs)
    assert deduped[0]['groups'][0]['diagnostic_duplicate'] is False
    assert deduped[1]['groups'][0]['diagnostic_duplicate'] is False
    assert deduped[2]['groups'][0]['diagnostic_duplicate'] is True
    assert deduped[2]['groups'][0]['duplicate_of']['run_id']=='arc2_fresh_rl_r66_20260924'


def test_group_sha_dedup_survives_mutable_diagnostic_status(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    runs=[
        {'run_id':'r70','groups':[{'index':4,'task_id':'final','group_sha256':'immutable',
                                  'disposition':'next_policy_rollout_verified','updated':False,
                                  'valid_siblings':4}]},
        {'run_id':'r71','groups':[{'index':1,'task_id':'final','group_sha256':'immutable',
                                  'disposition':'update_verified','updated':True,
                                  'valid_siblings':4}]},
    ]
    deduped=module.deduplicate_compact_groups(runs)
    assert deduped[1]['groups'][0]['diagnostic_duplicate'] is True
    assert deduped[1]['groups'][0]['duplicate_of']['run_id']=='r70'
    assert deduped[0]['groups'][0]['used_for_update'] is True
    assert deduped[0]['groups'][0]['updated'] is False
    assert runs[0]['groups'][0]['updated'] is False


def test_equal_compact_statistics_never_override_conflicting_group_hashes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    base={'task_id':'same-task','valid_siblings':4,'rollout_tokens':1234}
    runs=[{'run_id':str(i),'groups':[dict(base,**values)]} for i,values in enumerate([
        {'group_sha256':'first'}, {'group_sha256':'second'},
        {'group_sha256':'second'}, {},
    ])]
    deduped=module.deduplicate_compact_groups(runs)
    assert [r['groups'][0]['diagnostic_duplicate'] for r in deduped]==[False,False,True,False]
    assert deduped[2]['groups'][0]['duplicate_of']['run_id']=='1'


def test_hash_and_unhashed_inherited_rows_share_compact_alias(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    base={'task_id':'inherited','source':'official_evaluation','size_quartile':0,
          'visible_cells':100,'attempted_siblings':4,'valid_siblings':4,
          'invalid_siblings':0,'source_written':0,'training_perfect':0,
          'query_exact_siblings':0,'reward_range':0.0,'rollout_tokens':1234}
    runs=[{'run_id':'r71','groups':[dict(base,group_sha256='immutable',disposition='next_policy_rollout_verified')]},
          {'run_id':'r73','groups':[dict(base,disposition='skip_low_dense_reward_contrast',updated=False)]}]
    deduped=module.deduplicate_compact_groups(runs)
    assert deduped[1]['groups'][0]['diagnostic_duplicate'] is True
    assert deduped[1]['groups'][0]['duplicate_of']['run_id']=='r71'


def test_replay_diagnostic_is_not_labelled_as_accepted_training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{}}
    fresh={'run_id':'arc2_fresh_rl_r61_20260924','source':'/r61','plan_unix':20,
        'comparison_plan_unix':10,'plan':{'mode':'replay_diagnostic'},
        'status':{'phase':'completed','completed_updates':0},'result':{'status':'DIAGNOSED'}}
    module.merge_fresh_training(previous,{'fresh_rl':fresh})
    assert previous['current_work']['title']=='Replay failure diagnosis · R61'
    assert previous['current_work']['target_updates']==0
    assert previous['current_work']['acceptance_result'] is None


def test_pilot_queue_does_not_hide_active_acceptance_or_invent_fresh_optimizer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    previous={'current_work':{},'details':{'archive':'retained'}}
    fresh={'run_id':'arc2_fresh_rl_r63_20260924','source':'/r63','plan_unix':20,
           'comparison_plan_unix':10,'status':{'phase':'full_action_update','completed_updates':0},
           'plan':{'target_updates':1},'progress':{'phase':'backpropagation'}}
    payload={'fresh_rl':fresh,'queued_successors':[{'description':'R64 waits for complete R63 acceptance.'}]}
    module.merge_fresh_training(previous,payload)
    assert previous['current_work']['run_id']=='arc2_fresh_rl_r63_20260924'
    assert previous['current_work']['queued_next'].startswith('R64 waits')
    fresh.update(run_id='arc2_fresh_rl_r64_20260924',source='/r64',
        plan={'mode':'fresh_pilot','target_updates':4},status={'phase':'full_action_update','completed_updates':2})
    payload['queued_successors']=[]
    module.merge_fresh_training(previous,payload)
    work=previous['current_work']
    assert work['title']=='Fresh RL pilot · R64' and work['target_updates']==4
    assert work['completed_updates']==2 and work['queued_next']==''
    assert 'optimizer preserved' in work['note'] and 'fresh optimizer' not in work['note']
    assert previous['details']=={'archive':'retained'}


def test_matched_dev_panel_keeps_missing_outputs_and_hides_unreturned_labels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('rlvr_dashboard_views')
    data = dict(run_id='r28', source='/runs/dev32',
        panel={'a':{'test':[{'input':[[0]]},{'input':[[1]]}]},'b':{'test':[{'input':[[2]]}]}},
        solutions={'a':[[[3]],[[4]]],'b':[[[5]]]},
        status={'phase':'evaluating','arm':'trained'},
        arms={'trained':{'score':{'correct_top1':1,'correct_top2':1,
            'rows':[{'task_id':'a','top1':True,'top2':True},{'task_id':'a','top1':False,'top2':False}]},
            'records':[{'task_id':'a','test_index':0},{'task_id':'a','test_index':1}]}})
    arms, details = module.matched_evaluation_arms(data)
    assert arms[1]['status'] == 'running'
    assert arms[1]['query_count'] == 3 and arms[1]['top2_hits'] == 1
    assert arms[1]['rows'][0]['status'] == 'PARTIAL'
    assert arms[1]['rows'][1]['status'] == 'PENDING'
    assert details['rlvr_dev32_trained/b']['expected'] is None
    assert details['rlvr_dev32_trained/a']['expected'] == [[[3]],[[4]]]


def test_absent_panel_has_no_invented_queued_runs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('rlvr_dashboard_views')
    assert module.matched_evaluation_arms({}) == ([], {})


def test_prompt_comparison_explicitly_labels_reused_control(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    panel={str(n):{'test':[{}]} for n in range(30)}
    panel['0']['test']*=21
    snapshot=dict(run_id='arc2_prompt_boards_r57_20260924',source='/r57',panel=panel,
        plan={'arms':['base','inline'],'comparison':'inline_training',
              'arm_sources':{'base':'/r56/base'},
              'arm_labels':{'base':'Base external (R56 reused)','inline':'Base inline boards'}},
        status={'phase':'evaluating','arm':'inline'},arms={
            'base':{'score':{'correct_top2':9,'charged_seconds':3582}},'inline':{}})
    result=module.merge_active_snapshot({}, {'snapshot':snapshot,'generated_unix':1,'gpu':'100%'})
    assert result['arms'][0]['reused_from']=='/r56/base'
    assert result['arms'][0]['status']=='complete' and result['arms'][1]['status']=='running'
    group=result['recent_evaluations'][0]
    assert group['title']=='Training boards: external vs in prompt'
    assert 'reused' in group['conclusion']
    assert 'ThinkingCap' not in result['current_work']['note']


def test_invalidated_run_cannot_look_completed_or_scored(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('rlvr_dashboard_views')
    data = dict(run_id='r43', source='/runs/dev32', panel={'a': {'test': [{}]}},
                invalidation={'reason': 'parser failure'}, result={'arms': {'base': {}}},
                arms={'base': {'score': {'correct_top2': 1, 'charged_seconds': 1}, 'records': []}})
    arms, _ = module.matched_evaluation_arms(data)
    assert all(arm['status'] == 'invalid' and arm['top2_hits'] is None
               and not arm['comparison_eligible'] for arm in arms)
    assert all(row['official_top2_points'] is None for arm in arms for row in arm['rows'])


def test_optional_second_answer_is_not_labelled_a_new_model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    panel={str(n):{'test':[{}]} for n in range(30)};panel['0']['test']*=21
    snapshot=dict(run_id='arc2_second_answer_r58_20260924',source='/r58',panel=panel,
        plan={'arms':['base','second'],'comparison':'optional_second_answer',
              'arm_sources':{'base':'/r57/inline'},'arm_labels':{'base':'Selected control reused','second':'Two answers'}},
        status={'phase':'evaluating','arm':'second'},arms={'base':{'score':{'correct_top2':9,'charged_seconds':3582}},'second':{}})
    result=module.merge_active_snapshot({}, {'snapshot':snapshot,'generated_unix':1,'gpu':'100%'})
    assert result['recent_evaluations'][0]['title']=='Optional second executable answer'
    assert 'ThinkingCap' not in result['current_work']['note']
    assert 'checkpoint' not in result['current_work']['title']


@pytest.mark.parametrize('count,kind',[(4,'fresh_rl_four'),(2,'fresh_rl_two'),(8,'fresh_rl_eight')])
def test_fresh_pilot_evaluation_has_new_lineage_and_no_reused_control_label(monkeypatch,count,kind):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    panel={str(n):{'test':[{}]} for n in range(30)};panel['0']['test']*=21
    snapshot=dict(run_id='arc2_fresh_rl_eval_r65_20260924',source='/r65',panel=panel,
        plan={'arms':['trained','base'],'comparison':kind,
            'pilot_stop_reason':'Four-group bound reached' if count==2 else None,
            'arm_labels':{'base':'Fresh unmodified base','trained':f'Fresh RL · {count} updates'}},
        status={'phase':'evaluating','arm':'trained'},arms={'base':{},'trained':{}})
    result=module.merge_active_snapshot({'details':{'archive':'preserved'}},
        {'snapshot':snapshot,'generated_unix':1,'gpu':'100%'})
    work=result['current_work']
    assert work['title']==f'Fresh base vs fresh RL · {count} updates · R65'
    assert work['accepted_candidate_updates']==count
    if count==2:assert 'Four-group bound reached' in work['note']
    assert 'Training used unfiltered BF16' in work['note']
    assert result['recent_evaluations'][0]['title']==f'Fresh base vs fresh RL · {count} updates'
    assert result['details']['archive']=='preserved'
    assert all('checkpoint74' not in a['model_label'] for a in result['arms'])
    assert all(a['reused_from'] is None for a in result['arms'])


def test_source_scores_use_full_source_denominators(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('rlvr_dashboard_views')
    snapshot=dict(run_id='r46',source='/r46',panel={'a':{'test':[{}]},'b':{'test':[{},{}]}},
        source_by_task={'a':'official_training','b':'official_evaluation'},
        status={'phase':'stopped','arm':'base'},
        arms={'base':{'score':{'correct_top2':1,'rows':[{'task_id':'a','top1':True,'top2':True}]},
                       'records':[{'task_id':'a','test_index':0}]}})
    arms,_=module.matched_evaluation_arms(snapshot)
    assert arms[0]['status']=='stopped'
    assert arms[0]['source_scores']['official_training']==dict(correct=1,total=1,returned=1)
    assert arms[0]['source_scores']['official_evaluation']==dict(correct=0,total=2,returned=0)
    assert arms[0]['rows'][1]['status']=='NOT RETURNED'


def test_model_comparison_does_not_mislabel_thinkingcap_as_trained(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('rlvr_dashboard_views')
    data = dict(run_id='r52', source='/r52', panel={'a': {'test': [{}]}},
        plan={'arms': ['base','thinkingcap'], 'panel': 'public holdout30'},
        status={'phase': 'evaluating', 'arm': 'thinkingcap'},
        arms={'thinkingcap': {'records': [{'task_id': 'a', 'test_index': 0,
                        'execution_status': 'not_started_deadline_exhausted'}]}})
    arms, _ = module.matched_evaluation_arms(data)
    assert arms[1]['arm'].endswith('_thinkingcap')
    assert arms[1]['status'] == 'running'
    assert arms[1]['rows'][0]['status'] == 'NOT ATTEMPTED'


def test_live_refresh_keeps_full_archived_traces(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('collect_rlvr_untimed_dashboard')
    archived = {'run_id': 'old', 'arm': 'old_base'}
    previous = {'arms': [archived], 'details': {'old/a': {'reasoning': ['full archived trace']}}, 'current_work': {}}
    snapshot = dict(run_id='arc2_r53_20260923',source='/r53',panel={'a':{'test':[{}]}},
                    plan={'arms':['base','thinkingcap']},status={'phase':'starting_server','arm':'base'},arms={})
    result=module.merge_active_snapshot(previous, {'snapshot':snapshot,'generated_unix':100,'gpu':'100%',
               'stopped_runs': {'old': {'reason': 'superseded before scoring'}}})
    assert archived in result['arms']
    assert result['details']['old/a']['reasoning']==['full archived trace']
    assert result['current_work']['run_id']=='arc2_r53_20260923'
    assert archived['status']=='stopped' and archived['comparison_eligible'] is False
    assert archived['top2_hits'] is None
    compile(module.REMOTE_ACTIVE,'remote active refresh','exec')


def test_missed_terminal_transition_is_backfilled_without_replacing_current_run(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('collect_rlvr_untimed_dashboard')
    panel = {str(n): {'test': [{}]} for n in range(30)}
    panel['0']['test'] *= 21
    finished = dict(run_id='arc2_prompt_boards_r57_20260924', source='/r57', arm_namespace='r57', panel=panel,
        plan={'arms':['base','inline'], 'comparison':'inline_training'},
        status={'phase':'evaluating','arm':'inline'}, arms={
            'base':{'score':{'correct_top2':9,'charged_seconds':3582},'details_unchanged':True},
            'inline':{'score':{'correct_top2':6}}})
    trace = {'reasoning':['full archived solver trace']}
    previous = module.merge_active_snapshot({'details':{'r57_base/0':trace}},
        {'snapshot':finished,'generated_unix':1,'gpu':'100%'})
    assert module.terminal_runs_synced(previous) == []
    finished['status'] = {'phase':'completed'}
    finished['arms']['inline']['score']['charged_seconds'] = 3578
    current = dict(run_id='arc2_second_answer_r59_20260924',source='/r59',panel=panel,
        plan={'arms':['base','second'],'comparison':'optional_second_answer'},
        status={'phase':'evaluating','arm':'second'},arms={})
    result = module.merge_active_snapshot(previous, {'snapshot':current,'terminal_snapshots':[finished],
        'generated_unix':2,'gpu':'100%'})
    groups = {g['run_label']:g for g in result['recent_evaluations']}
    assert groups['R57']['status'] == 'complete'
    assert [a['top2_hits'] for a in groups['R57']['arms']] == [9,6]
    assert groups['R59']['status'] == 'running'
    assert result['current_work']['run_id'] == current['run_id']
    assert result['details']['r57_base/0'] == trace
    assert module.terminal_runs_synced(result) == [finished['run_id']]


def test_charged_arms_do_not_skip_unobserved_pair_check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('collect_rlvr_untimed_dashboard')
    previous = {'arms':[{'run_id':'r57','status':'complete','comparison_phase':'evaluating'},
                        {'run_id':'r56','status':'complete','comparison_phase':'failed'}]}
    assert module.terminal_runs_synced(previous) == ['r56']


def test_checkpoint_comparison_is_not_labelled_thinkingcap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('collect_rlvr_untimed_dashboard')
    snapshot = dict(run_id='arc2_r54_20260923', source='/r54', panel={'a': {'test': [{}]}},
        plan={'arms': ['trained', 'base'], 'comparison': 'checkpoint74'},
        status={'phase': 'evaluating', 'arm': 'trained'}, arms={})
    result = module.merge_active_snapshot({}, {'snapshot': snapshot, 'generated_unix': 1, 'gpu': '100%'})
    assert 'checkpoint 74' in result['current_work']['title']
    assert 'checkpoint 74' in result['arms'][0]['title']
    assert 'unmodified base' in result['arms'][1]['title']
    assert 'ThinkingCap' not in result['current_work']['note']


def test_loader_audit_invalidates_comparison_without_losing_historical_scores_or_traces(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('collect_rlvr_untimed_dashboard')
    old = {'run_id': 'old', 'top1_hits': 6, 'top2_hits': 6,
           'rows': [{'top1_hits': 1, 'top2_hits': 1, 'status': 'PASS'}]}
    previous = {'arms': [old], 'details': {'old/a': {'reasoning': ['full trace']}}}
    snapshot = dict(run_id='arc2_r56_20260923', source='/r56', panel={'a': {'test': [{}]}},
        plan={'arms': ['trained', 'base'], 'comparison': 'checkpoint74'},
        status={'phase': 'evaluating', 'arm': 'trained'}, arms={})
    payload = {'snapshot': snapshot, 'generated_unix': 1, 'gpu': '100%',
               'comparison_invalidations': {'old': {'reason': 'adapter namespace mismatch'}}}
    result = module.merge_active_snapshot(previous, payload)
    result = module.merge_active_snapshot(result, payload)
    assert old['status'] == 'invalid' and old['comparison_eligible'] is False
    assert old['top2_hits'] is None and old['observed_top2_hits'] == 6
    assert old['rows'][0]['top2_hits'] is None and old['rows'][0]['observed_top2_hits'] == 1
    assert result['details']['old/a']['reasoning'] == ['full trace']
    assert result['current_work']['run_id'] == 'arc2_r56_20260923'


def test_finished_checkpoint_is_visible_while_base_control_is_running(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('collect_rlvr_untimed_dashboard')
    panel = {str(n): {'test': [{}]} for n in range(30)}
    panel['0']['test'] *= 21  # 30 tasks, 50 output rows.
    snapshot = dict(run_id='arc2_r56_20260923', source='/r56', panel=panel,
        plan={'arms': ['trained','base'], 'comparison':'checkpoint74'},
        status={'phase':'evaluating','arm':'base'}, arms={
            'trained': {'score': {'correct_top2':4,'charged_seconds':3577},
                        'adapter_effect': {'status':'PASS'}},
            'base': {'score': {'correct_top2':3}}})
    result=module.merge_active_snapshot({}, {'snapshot':snapshot,'generated_unix':1,'gpu':'100%'})
    group=result['recent_evaluations'][0]
    assert group['status']=='running' and 'pending' in group['conclusion']
    assert [(a['status'],a['top2_hits']) for a in group['arms']]==[('complete',4),('running',3)]
    assert group['arms'][0]['adapter_effect_status']=='PASS'
    assert result['current_work']['active_arm']=='base'


def test_recent_groups_keep_invalid_comparisons_and_sort_newest_first(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('rlvr_dashboard_views')
    arms=[]
    for n in (49,53):
        for name in ('base','thinkingcap' if n==53 else 'trained'):
            arms.append(dict(arm=f'r{n}_{name}',run_id=f'arc2_r{n}_20260923',
                status='complete' if n==53 else 'invalid',task_count=30,query_count=50,
                comparison_eligible=n==53,top2_hits=10 if n==53 else None))
    groups=module.recent_evaluations(arms)
    assert [g['run_label'] for g in groups]==['R53','R49']
    assert groups[0]['status']=='complete' and 'no RL adapter' in groups[0]['conclusion']
    assert groups[1]['status']=='invalid'
    assert all(a['top2_hits'] is None for a in groups[1]['arms'])


def test_summary_omits_traces_without_deleting_archived_details(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('rlvr_dashboard_views')
    original={'arms':[{'arm':'x','rows':[{'task_id':'a'}]}],
              'details':{'x/a':{'reasoning':['complete trace']}},'generated_unix':1}
    compact=module.public_dashboard_payload(original)
    assert 'details' not in compact
    assert compact['arms'][0]['rows']==[{'task_id':'a'}]
    assert original['details']['x/a']['reasoning']==['complete trace']


def test_finished_arm_refresh_preserves_full_traces_when_remote_omits_them(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('collect_rlvr_untimed_dashboard')
    detail={'reasoning':['complete finished-arm trace'],'source':'solver body'}
    previous={'details':{'r56_trained/a':detail}}
    snapshot=dict(run_id='arc2_r56_20260923',arm_namespace='r56',source='/r56',
        plan={'arms':['trained','base'],'comparison':'checkpoint74'},
        panel={'a':{'test':[{}]}},status={'phase':'evaluating','arm':'base'},
        arms={'trained':{'details_unchanged':True,'score':{'charged_seconds':3577,'correct_top2':1},
                         'records':[{'task_id':'a','test_index':0,'training_ok_final':True}]}})
    result=module.merge_active_snapshot(previous,{'snapshot':snapshot,'generated_unix':1,'gpu':'100%'})
    assert result['details']['r56_trained/a']==detail
    assert result['arms'][0]['rows'][0]['complete'] is True
    assert result['arms'][0]['top2_hits']==1


def test_finished_arms_do_not_hide_failed_pair_contract(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('collect_rlvr_untimed_dashboard')
    panel = {str(n): {'test': [{}]} for n in range(30)}
    panel['0']['test'] *= 21
    snapshot = dict(run_id='arc2_r56_20260923', source='/r56', panel=panel,
        plan={'arms':['trained','base'],'comparison':'checkpoint74'},
        status={'phase':'failed','error':'system prompt mismatch'},
        arms={name:{'score':{'correct_top2':hits,'charged_seconds':3577}}
              for name,hits in [('trained',4),('base',9)]})
    result = module.merge_active_snapshot({}, {'snapshot':snapshot,'generated_unix':1,'gpu':'0%'})
    group = result['recent_evaluations'][0]
    assert group['status'] == 'comparison_failed'
    assert 'system prompt mismatch' in group['conclusion']
    assert [a['top2_hits'] for a in group['arms']] == [4,9]
    assert all(a['status']=='complete' and a['score_valid'] and not a['comparison_eligible'] for a in group['arms'])
    snapshot['comparison_review'] = {'status':'COMPLETED_ARMS_WITH_DATE_ONLY_CONTRACT_FAILURE'}
    result = module.merge_active_snapshot(result, {'snapshot':snapshot,'generated_unix':2,'gpu':'0%'})
    assert 'calendar date' in result['recent_evaluations'][0]['conclusion']
    assert result['recent_evaluations'][0]['status'] == 'comparison_failed'
