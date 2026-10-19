"""Embedded notebook observer; scores and diagnostics stay outside solver workspaces."""
LIVE_CHECKPOINT = {}
LIVE_HISTORY = []
LIVE_LAST_PRINT = -1e+30
LIVE_MILESTONES = set()

def live_checkpoint(payload, bound, score, checkpoint_id, observed):
    global LIVE_CHECKPOINT
    try:
        genuine = set()
        for row in bound['payload'].get('records', []):
            if not row.get('training_verified') or not row.get('audit', {}).get('protocol_clean'):
                continue
            task_id, index = (row['task_id'], row['test_index'])
            for attempt in ('attempt_1', 'attempt_2'):
                grid = row.get(attempt)
                if _valid_grid(grid) and payload[task_id][index][attempt] == grid:
                    genuine.add((task_id, index))
        meta = bound['metadata']
        LIVE_CHECKPOINT = {'checkpoint_id': checkpoint_id, 'sequence': meta['checkpoint_sequence'], 'checkpoint_unix': meta.get('last_checkpoint_unix', observed), 'observed_unix': observed, 'verified_published_queries': len(genuine), 'submission_sha256': meta['last_checkpoint_submission_sha256'], 'query_top1_hits': None, 'query_top2_hits': None, 'task_macro_rate': None, 'score_status': 'unavailable', 'solver_query_labels_available': False}
        if score is not None and (not HIDDEN_RERUN) and (COMPETITION_MODE == 'visible_evaluation'):
            LIVE_CHECKPOINT.update(query_top1_hits=score['query_top1_hits'], query_top2_hits=score['query_top2_hits'], task_macro_rate=score['official_top2_rate'], score_status='scored')
        LIVE_HISTORY.append(dict(LIVE_CHECKPOINT))
        live_tick(force=True)
    except Exception as exc:
        STATE['live_reporting_error'] = f'{type(exc).__name__}: {exc}'[:300]

def live_summary(observed):
    competition = STATE.get('competition', {})
    tasks = []
    for path in sorted((WORK / 'competition' / 'lifecycle').glob('*.json')):
        try:
            item = json.loads(path.read_text())
            item['age_seconds'] = max(0.0, observed - item['started_unix'])
            if item.get('stage_started_unix'):
                item['stage_age_seconds'] = max(0.0, observed - item['stage_started_unix'])
            tasks.append(item)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    active = [t for t in tasks if t['status'] == 'running']
    total = competition.get('task_count', 0)
    denominator = competition.get('query_count', 0)
    cp = dict(LIVE_CHECKPOINT)
    if HIDDEN_RERUN:
        cp.update(query_top1_hits=None, query_top2_hits=None, task_macro_rate=None, score_status='hidden_rerun')
    hits = cp.get('query_top2_hits')
    return {'schema': 'arc-live-public-v1', 'elapsed_seconds': observed - STARTED, 'observed_unix': observed, 'total_tasks': total, 'total_queries': denominator, 'started_tasks': len(tasks), 'active_tasks': len(active), 'completed_tasks': sum((t['status'] == 'completed' for t in tasks)), 'censored_tasks': sum((t['status'] == 'deadline_censored' for t in tasks)), 'worker_errors': sum((t['status'] == 'worker_error' for t in tasks)), 'unstarted_tasks': max(0, total - len(tasks)), 'training_pass_tasks': sum((bool(t.get('training_verified')) for t in tasks)), 'verified_published_queries': cp.get('verified_published_queries', 0), 'query_top2_hits': hits, 'query_top2_rate': hits / denominator if hits is not None and denominator else None, 'task_macro_rate': cp.get('task_macro_rate'), 'score_status': cp.get('score_status', 'waiting_for_checkpoint'), 'checkpoint_age_seconds': observed - cp['checkpoint_unix'] if cp.get('checkpoint_unix') is not None else None, 'checkpoint': cp, 'active': active, 'scorer_state': STATE.get('public_scorer', {}).get('reason'), 'reporting_error': STATE.get('live_reporting_error'), 'solver_query_labels_available': False}

def live_tick(force=False, final=False):
    global LIVE_LAST_PRINT
    observed = now()
    if not force and (not final) and (observed - LIVE_LAST_PRINT < 30):
        return
    try:
        report = live_summary(observed)
        report['final'] = final
        report['budget_seconds'] = MAX_SECONDS
        destination = WORK / 'live_progress.json'
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, sort_keys=True) + '\n')
        os.replace(temporary, destination)
        with (WORK / 'live_progress.jsonl').open('a') as stream:
            stream.write(json.dumps(report, sort_keys=True) + '\n')
        rate = report['query_top2_rate']
        score_text = f'{report['query_top2_hits']}/{report['total_queries']} ({100 * rate:.2f}%)' if rate is not None else 'N/A: ' + report['score_status']
        macro = report['task_macro_rate']
        macro_text = f'{100 * macro:.2f}%' if macro is not None else 'N/A'
        print(f'ARC_LIVE {report['elapsed_seconds'] / 60:.1f}m | PUBLIC top2={score_text} | task-average={macro_text} | verified predictions={report['verified_published_queries']}/{report['total_queries']} | tasks: started={report['started_tasks']} active={report['active_tasks']} completed={report['completed_tasks']} censored={report['censored_tasks']} errors={report['worker_errors']} unstarted={report['unstarted_tasks']}', flush=True)
        if report['active']:
            print('ARC_ACTIVE ' + ' | '.join((f'{t['task_id']}:{t.get('stage')} task={t['age_seconds'] / 60:.1f}m stage={t.get('stage_age_seconds', 0) / 60:.1f}m' for t in report['active'])), flush=True)
        LIVE_LAST_PRINT = observed
        live_milestones(report, final=final)
    except Exception as exc:
        STATE['live_reporting_error'] = f'{type(exc).__name__}: {exc}'[:300]
        print('ARC_LIVE_ERROR ' + STATE['live_reporting_error'], flush=True)

def live_milestones(report, final=False):
    elapsed = report['elapsed_seconds']
    for target in (1800, 3600, 5400, 7200):
        if target in LIVE_MILESTONES or (elapsed < target and (not (final and target == 7200))):
            continue
        eligible = [cp for cp in LIVE_HISTORY if cp['checkpoint_unix'] <= STARTED + target]
        snapshot = dict(report, target_seconds=target, observation_lag_seconds=elapsed - target, run_finished_before_target=bool(final and elapsed < target), lifecycle_time_basis='observed_unix; not interpolated', checkpoint_at_or_before_target=eligible[-1] if eligible else None)
        path = WORK / f'snapshot_{target // 60:04d}m.json'
        path.write_text(json.dumps(snapshot, sort_keys=True, indent=2) + '\n')
        LIVE_MILESTONES.add(target)
        print(f'ARC_SNAPSHOT target={target // 60}m observed={elapsed / 60:.2f}m file={path.name}', flush=True)
    if final:
        (WORK / 'snapshot_final.json').write_text(json.dumps(report, sort_keys=True, indent=2) + '\n')
