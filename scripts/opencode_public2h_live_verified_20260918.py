"""Embedded notebook observer; scores and diagnostics stay outside solver workspaces."""
LIVE_CHECKPOINT = {}
LIVE_HISTORY = []
LIVE_LAST_PRINT = -1e30
LIVE_MILESTONES = set()


def live_checkpoint(payload, bound, score, checkpoint_id, observed):
    global LIVE_CHECKPOINT
    try:
        genuine = set()
        for row in bound['payload'].get('records', []):
            if not row.get('training_verified') or not row.get('audit', {}).get('protocol_clean'):
                continue
            task_id, index = row['task_id'], row['test_index']
            for attempt in ('attempt_1', 'attempt_2'):
                grid = row.get(attempt)
                if _valid_grid(grid) and payload[task_id][index][attempt] == grid:
                    genuine.add((task_id, index))
        meta = bound['metadata']
        LIVE_CHECKPOINT = {
            'checkpoint_id': checkpoint_id, 'sequence': meta['checkpoint_sequence'],
            'checkpoint_unix': meta.get('last_checkpoint_unix', observed),
            'observed_unix': observed, 'verified_published_queries': len(genuine),
            'submission_sha256': meta['last_checkpoint_submission_sha256'],
            'query_top1_hits': None, 'query_top2_hits': None, 'task_macro_rate': None,
            'score_status': ('hidden_rerun' if HIDDEN_RERUN else 'scorer unavailable'), 'solver_query_labels_available': False,
        }
        if score is not None and not HIDDEN_RERUN and COMPETITION_MODE == 'visible_evaluation':
            LIVE_CHECKPOINT.update(query_top1_hits=score['query_top1_hits'],
                query_top2_hits=score['query_top2_hits'],
                task_macro_rate=score['official_top2_rate'], score_status='scored')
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
            item['age_seconds'] = max(0.0, item.get('finished_unix', observed) - item['started_unix'])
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
        cp.update(query_top1_hits=None, query_top2_hits=None, task_macro_rate=None,
                  score_status='hidden_rerun')
    return {
        'elapsed_seconds': observed - STARTED, 'observed_unix': observed,
        'phase': STATE.get('live_phase', 'setup'), 'task_count': total,
        'query_count': denominator, 'admitted': len(tasks), 'active': len(active),
        'completed': sum(t['status'] == 'completed' for t in tasks),
        'censored': sum(t['status'] == 'deadline_censored' for t in tasks),
        'worker_errors': sum(t['status'] == 'worker_error' for t in tasks),
        'unstarted': max(0, total - len(tasks)),
        'training_passes': sum(bool(t.get('training_verified')) for t in tasks),
        'active_tasks': active, 'checkpoint': cp,
        'checkpoint_age_seconds': (max(0, observed - cp['checkpoint_unix'])
                                   if cp.get('checkpoint_unix') else None),
        'query_top2_percent': (100 * cp['query_top2_hits'] / denominator
                              if denominator and cp.get('query_top2_hits') is not None else None),
        'task_macro_percent': (100 * cp['task_macro_rate']
                               if cp.get('task_macro_rate') is not None else None),
        'solver_query_labels_available': False,
    }


def live_save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2) + '\n')
    os.replace(temporary, path)


def live_snapshot(summary, nominal_seconds, final=False):
    cutoff = STARTED + nominal_seconds
    candidates = [p for p in LIVE_HISTORY if p['checkpoint_unix'] <= cutoff]
    checkpoint = dict(candidates[-1]) if candidates else {}
    checkpoint_id = checkpoint.get('checkpoint_id')
    snapshot = {
        'nominal_budget_seconds': nominal_seconds, 'final': final,
        'actually_observed_elapsed_seconds': summary['elapsed_seconds'],
        'score_basis': 'latest serialized checkpoint at or before nominal boundary',
        'lifecycle_basis': 'observed counters; exact event times retained separately',
        'checkpoint': checkpoint, 'observed_lifecycle': summary,
        'immutable_submission': (f'score_observations/{checkpoint_id}.submission.json'
                                if checkpoint_id else None),
        'immutable_records': (f'score_observations/{checkpoint_id}.records.json'
                             if checkpoint_id else None),
    }
    name = 'final' if final else str(int(nominal_seconds))
    live_save(WORK / 'live' / 'snapshots' / (name + '.json'), snapshot)


def live_tick(force=False, final=False):
    global LIVE_LAST_PRINT
    observed = now()
    if not force and not final and observed - LIVE_LAST_PRINT < 30:
        return
    try:
        summary = live_summary(observed)
        cp = summary['checkpoint']
        percent = summary['query_top2_percent']
        score_text = (f"{cp['query_top2_hits']}/{summary['query_count']} ({percent:.2f}%)"
                      if percent is not None else 'N/A - ' + cp.get('score_status', 'no checkpoint'))
        macro = summary['task_macro_percent']
        age = summary['checkpoint_age_seconds']
        print(f"ARC_LIVE {summary['elapsed_seconds']/60:.1f}m | {summary['phase']} | "
              f"PUBLIC TOP2 {score_text} | verified predictions "
              f"{cp.get('verified_published_queries', 0)}/{summary['query_count']} | "
              f"tasks {summary['admitted']} admitted / {summary['active']} active / "
              f"{summary['completed']} completed / {summary['censored']} censored / "
              f"{summary['worker_errors']} worker errors / {summary['unstarted']} unstarted | "
              f"training passes {summary['training_passes']} | "
              f"task-average {f'{macro:.2f}%' if macro is not None else 'N/A'} | "
              f"checkpoint age {f'{age:.0f}s' if age is not None else 'N/A'}", flush=True)
        if summary['active_tasks']:
            detail = '; '.join(f"{t['task_id']}:{t.get('stage') or 'finalizing'} "
                f"task={t['age_seconds']/60:.1f}m stage={t.get('stage_age_seconds',0)/60:.1f}m"
                for t in summary['active_tasks'])
            print('ARC_ACTIVE ' + detail, flush=True)
        live_save(WORK / 'live' / 'latest.json', summary)
        with (WORK / 'live' / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(summary, sort_keys=True) + '\n')
        live_save(WORK / 'live' / 'score_history.json', LIVE_HISTORY)
        for seconds in (1800, 3600, 5400, 7200):
            if summary['elapsed_seconds'] >= seconds and seconds not in LIVE_MILESTONES:
                live_snapshot(summary, seconds)
                LIVE_MILESTONES.add(seconds)
        if final:
            live_snapshot(summary, META['visible_max_seconds'], final=True)
        LIVE_LAST_PRINT = observed
        return summary
    except Exception as exc:
        STATE['live_reporting_error'] = f'{type(exc).__name__}: {exc}'[:300]
