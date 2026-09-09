"""Report a completed frozen modality comparison without solver feedback."""
from pathlib import Path
import argparse, hashlib, json, statistics


def report(control, archive):
    status_path = control/'LIVE_STATUS.json'
    live = json.loads(status_path.read_text())
    plan_path = control/'bundle/PLAN.json'
    plan = json.loads(plan_path.read_text())
    dispatch = json.loads((control/'DISPATCH_RECEIPT.json').read_text())
    runtime = Path(dispatch['runtime_bundle'])
    actual_plan = json.loads((runtime/'PLAN.json').read_text())
    for field in ['task_ids','challenge_sha256','seed','concurrency','model_id',
                  'root_context_size','root_output_limit','server_context_limit','arms']:
        assert actual_plan[field] == plan[field], f'Runtime protocol differs: {field}'
    result = {'schema':'rlm-vision-pair-completed-report-v1', 'run_id':control.name,
              'scope':'ARC-AGI-2 PUBLIC TRAINING', 'promotion_evidence':False,
              'panel_sha256':plan['challenge_sha256'], 'seed':plan['seed'],
              'concurrency':plan['concurrency'], 'model':plan['model'],
              'source_sha256':{'LIVE_STATUS.json':hashlib.sha256(status_path.read_bytes()).hexdigest(),
                               'PLAN.json':hashlib.sha256(plan_path.read_bytes()).hexdigest()}, 'arms':{}}
    result['runtime_manifest_sha256'] = hashlib.sha256((runtime/'SHA256SUMS').read_bytes()).hexdigest()
    assert result['runtime_manifest_sha256'] == dispatch['manifest_sha256']
    assert (archive/'TERMINAL').exists() and (archive/'COMPLETED').exists()
    expected = set(plan['task_ids'])
    arm_rows = {}
    for arm in live['arms']:
        name = arm['arm']; root = archive/name
        assert name in {'text','images'}
        assert (root/'GENERATION_EXIT_CODE').read_text().strip() == '0'
        assert arm['completed_tasks'] == len(expected) and arm['status']=='complete'
        assert {r['task_id'] for r in arm['rows']}==expected
        assert arm['tokens']['available']
        clock = json.loads((root/'CLOCK.json').read_text())
        started = float((root/'STARTED').read_text()); ready=float((root/'READY').read_text())
        wall = clock['startup_inclusive_elapsed_seconds']; startup=ready-started
        post_health=wall-startup
        score = arm['training_top2_points']
        arm_rows[name] = {r['task_id']:r for r in arm['rows']}
        result['arms'][name] = {
            'top1_points':arm['training_top1_points'], 'top2_points':score,
            'denominator':len(expected), 'wall_seconds_startup_inclusive':wall,
            'server_start_to_ready_seconds':startup, 'post_health_seconds':post_health,
            'post_health_definition':'includes synthetic preflight, proxy setup and generation; not pure decode time',
            'points_per_hour_startup_inclusive':3600*score/wall,
            'points_per_hour_post_health':3600*score/post_health,
            'tokens':arm['tokens'], 'tokens_per_task':arm['tokens']['total']/len(expected),
            'token_scope':'Reported root/helper usage; lower bound until native compaction accounting is reconciled.',
            'median_task_seconds':statistics.median(r['seconds'] for r in arm['rows']),
            'task_seconds_sum':sum(r['seconds'] for r in arm['rows']),
        }
    assert set(result['arms'])=={'text','images'}
    t=result['arms']['text'];v=result['arms']['images']
    result['image_vs_text']={
        'top2_points_delta':v['top2_points']-t['top2_points'],
        'wall_ratio':v['wall_seconds_startup_inclusive']/t['wall_seconds_startup_inclusive'],
        'post_health_ratio':v['post_health_seconds']/t['post_health_seconds'],
        'token_ratio':v['tokens']['total']/t['tokens']['total'],
        'token_ratio_is_complete_total':False,
        'startup_inclusive_points_per_hour_ratio':v['points_per_hour_startup_inclusive']/t['points_per_hour_startup_inclusive'],
        'post_health_points_per_hour_ratio':v['points_per_hour_post_health']/t['points_per_hour_post_health'],
        'improved_task_ids':[tid for tid in plan['task_ids'] if arm_rows['images'][tid]['training_top2_points']>arm_rows['text'][tid]['training_top2_points']],
        'regressed_task_ids':[tid for tid in plan['task_ids'] if arm_rows['images'][tid]['training_top2_points']<arm_rows['text'][tid]['training_top2_points']],
    }
    result['limitations']=['Training15 only, not public-evaluation evidence.',
      'Fixed text-then-images order; same container reused compile/cache artifacts across restarts.',
      'Startup difference materially changes points-per-hour interpretation.',
      'No independent repetition, confidence interval or matched original OpenCode runtime claim.',
      'Token ratio compares reported root/helper usage, not complete inference consumption; native compaction is not reconciled.']
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--control',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=report(a.control,a.archive);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
