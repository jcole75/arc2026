"""Pure formatting of host-scored matched RLVR evaluation evidence."""


def matched_evaluation_arms(snapshot):
    panel = snapshot.get('panel') or {}
    if not panel:
        return [], {}
    state = snapshot.get('status') or {}
    invalidation = snapshot.get('invalidation') or {}
    caveat = snapshot.get('policy_caveat') or {}
    plan = snapshot.get('plan') or {}
    panel_title = plan.get('panel') or 'mixed sanity dev32'
    sources = snapshot.get('source_by_task') or plan.get('source_by_task') or {}
    arms, details = [], {}
    run_parts = snapshot['run_id'].split('_')
    run_label = next((part.upper() for part in run_parts if part.startswith('r') and part[1:].isdigit()), snapshot['run_id'])
    for name in plan.get('arms', ('base', 'trained')):
        evidence = (snapshot.get('arms') or {}).get(name) or {}
        score = evidence.get('score') or {}
        records = evidence.get('records') or []
        done = name in ((snapshot.get('result') or {}).get('arms') or {}) or bool(score.get('charged_seconds'))
        active = state.get('arm') == name and state.get('phase') == 'evaluating'
        status = 'complete' if done else 'running' if active else 'failed' if state.get('phase') == 'failed' else 'queued'
        if not done and state.get('arm') == name and state.get('phase') == 'starting_server':
            status = 'starting_server'
        if state.get('phase') == 'stopped' and not done:
            status = 'stopped'
        if invalidation:
            status = 'invalid'
        rows = []
        arm_id = snapshot.get('arm_namespace', 'rlvr_dev32') + '_' + name
        for tid, task in panel.items():
            returned = [r for r in records if r.get('task_id') == tid]
            complete = {r.get('test_index') for r in returned} == set(range(len(task['test'])))
            scores = [r for r in score.get('rows', []) if r['task_id'] == tid]
            hits1, hits2 = sum(r['top1'] for r in scores), sum(r['top2'] for r in scores)
            outcome = 'PASS' if hits2 == len(task['test']) else 'PARTIAL' if hits2 else 'FAIL'
            if any(str(r.get('error') or '').startswith(('fallback worker failed:', 'AIRV ')) for r in returned):
                outcome = 'HARNESS ERROR'
            elif returned and all(r.get('execution_status') == 'not_started_deadline_exhausted' for r in returned):
                outcome = 'NOT ATTEMPTED'
            rows.append(dict(task_id=tid, query_count=len(task['test']), complete=complete,
                status='INVALID RUN' if invalidation else outcome if complete else 'NOT RETURNED' if done or status=='stopped' else 'PENDING',
                dataset_source=sources.get(tid, 'unknown'),
                top1_hits=None if invalidation else hits1, top2_hits=None if invalidation else hits2,
                official_top1_points=None if invalidation else hits1/len(task['test']),
                official_top2_points=None if invalidation else hits2/len(task['test']),
                training_ok=all(r.get('training_ok_final') for r in returned) if returned else None,
                seconds=max((r.get('seconds') or 0 for r in returned), default=None)))
            first = returned[0] if returned else {}
            details[arm_id+'/'+tid] = dict(task_id=tid, arm=arm_id, task=task,
                status=rows[-1]['status'], score_status='invalid infrastructure' if invalidation else 'host-scored',
                prompts=[first['prompt']] if first.get('prompt') else [],
                reasoning=[first.get('reasoning')], source=first.get('solver_source_final'),
                tool_trace=[first.get('tool_trace')],
                error=[r['error'] for r in returned if r.get('error')],
                output=[{key:r.get(key) for key in ('test_index','attempt_1','attempt_2')} for r in returned],
                second_answer=first.get('second_answer'),
                second_answer_records=[r['second_answer_record'] for r in returned if r.get('second_answer_record')],
                expected=(snapshot.get('solutions') or {}).get(tid) if complete else None,
                rlm=[], provenance=panel_title + ('; existing holdout30, excluded from RL training' if plan.get('evaluation_is_holdout30') else '; task-disjoint from RL training and holdout30'))
        source_scores = {}
        for source in ('official_training', 'official_evaluation'):
            source_rows = [r for r in rows if r['dataset_source'] == source]
            if source_rows:
                source_scores[source] = dict(correct=sum(r['top2_hits'] or 0 for r in source_rows),
                    total=sum(r['query_count'] for r in source_rows),
                    returned=sum(r['query_count'] for r in source_rows if r['complete']))
        source_note = ' · '.join(f"{source.replace('official_', '')}: {values['correct']}/{values['total']} outputs"
                               for source, values in source_scores.items())
        arms.append(dict(arm=arm_id, run_id=snapshot['run_id'],
            model_label=(plan.get('arm_labels') or {}).get(name) or {'base': 'Unmodified base', 'trained': 'RL checkpoint74',
                         'thinkingcap': 'ThinkingCap'}.get(name, name),
            comparison_type=plan.get('comparison'), reused_from=(plan.get('arm_sources') or {}).get(name),
            acceptance_status=(evidence.get('acceptance') or {}).get('status'),
            adapter_effect_status=(evidence.get('adapter_effect') or {}).get('status'),
            comparison_phase=state.get('phase'), comparison_error=state.get('error'),
            comparison_review=snapshot.get('comparison_review') or {},
            score_valid=not bool(invalidation),
            title=f'RLVR {run_label} {name} · {panel_title} · matched c15', status=status,
            phase=('Invalid: ' + str(invalidation.get('reason', 'infrastructure failure'))) if invalidation else
                  str(caveat.get('note') or 'Host-scored progressively · all fixed outputs remain in denominator')
                  + (' · ' + source_note if source_note else ''),
            source_scores=source_scores,
            rows=rows, task_count=len(panel), query_count=sum(len(t['test']) for t in panel.values()),
            complete_tasks=sum(row['complete'] for row in rows), concurrency=15,
            budget_seconds=(snapshot.get('plan') or {}).get('arm_budget_seconds',3600),
            elapsed_seconds=score.get('charged_seconds') or (state.get('elapsed_seconds') if active else None),
            source=snapshot['source'], top1_hits=None if invalidation else score.get('correct_top1',0),
            top2_hits=None if invalidation else score.get('correct_top2',0),
            comparison_eligible=not (invalidation or caveat or state.get('phase') in ('failed', 'stopped')),
            execution_coverage={key: score.get(key) for key in ('administrative_returned_outputs',
                'model_attempted_outputs', 'solver_written_outputs', 'training_verified_outputs',
                'execution_error_outputs', 'deadline_skipped_outputs')},
            tokens={'total':(score.get('tokens') or {}).get('total_tokens')}))
    return arms, details


def recent_evaluations(arms, current_run_id=None):
    """Group matched arms without mistaking a finished arm for a finished pair."""
    groups = {}
    for arm in arms:
        if arm.get('task_count') != 30 or arm.get('query_count') != 50:
            continue
        run_id = arm.get('run_id') or ''
        number = next((int(p[1:]) for p in run_id.split('_')
                       if p.startswith('r') and p[1:].isdigit()), None)
        if number is None:
            continue
        group = groups.setdefault(run_id, dict(run_id=run_id, run_label=f'R{number}',
            run_number=number, current=run_id == current_run_id, arms=[]))
        name = arm['arm'].rsplit('_', 1)[-1]
        group['arms'].append({key: arm.get(key) for key in (
            'arm', 'status', 'top2_hits', 'query_count', 'elapsed_seconds',
            'comparison_eligible', 'execution_coverage', 'acceptance_status',
            'adapter_effect_status', 'phase', 'comparison_phase', 'comparison_error',
            'comparison_review', 'score_valid', 'comparison_type', 'reused_from')})
        group['arms'][-1]['model_label'] = arm.get('model_label') or {
            'base': 'Unmodified base', 'trained': 'RL checkpoint74',
            'thinkingcap': 'ThinkingCap'}.get(name, name)
    for group in groups.values():
        values = group['arms']
        if any(a['status'] == 'invalid' for a in values):
            group.update(status='invalid', title='Invalid checkpoint comparison',
                conclusion='The trained weights were not applied. These scores cannot measure RL improvement.')
        elif any(a.get('comparison_phase') == 'failed' for a in values):
            review = next((a['comparison_review'] for a in values if a.get('comparison_review')), {})
            finished = len(values) == 2 and all(a['status'] == 'complete' for a in values)
            note = ('Both models finished, but the final comparison check failed. Scores below are individual observations. '
                    if finished else 'The comparison failed before both models finished. ')
            if review.get('status') == 'COMPLETED_ARMS_WITH_DATE_ONLY_CONTRACT_FAILURE':
                note += 'Only the automatic calendar date changed at midnight; task prompts, other instructions and tools matched. The original check remains failed.'
            else:
                note += next((a.get('comparison_error') for a in values if a.get('comparison_error')), 'Diagnosis pending.')
            group.update(status='comparison_failed', title='Comparison check failed', conclusion=note)
        elif any(a['status'] in ('stopped', 'failed') for a in values):
            group.update(status='stopped', title='Stopped attempt',
                conclusion='No accepted comparison. Evidence retained for diagnosis.')
        else:
            thinkingcap = any(a['model_label'] == 'ThinkingCap' for a in values)
            presentation = any(a.get('comparison_type') == 'inline_training' for a in values)
            second = any(a.get('comparison_type') == 'optional_second_answer' for a in values)
            counts = {'fresh_rl_two':2,'fresh_rl_four':4,'fresh_rl_eight':8}
            accepted_updates = next((counts[a['comparison_type']] for a in values if a.get('comparison_type') in counts),None)
            fresh = accepted_updates is not None
            complete = len(values) == 2 and all(a['status'] == 'complete' for a in values)
            group.update(status='complete' if complete else 'running',
                title=f'Fresh base vs fresh RL · {accepted_updates} updates' if fresh else 'Optional second executable answer' if second else 'Training boards: external vs in prompt' if presentation else 'Base vs ThinkingCap' if thinkingcap else 'Base vs RL checkpoint74',
                conclusion=((f'Fresh matched comparison of the accepted lineage after {accepted_updates} updates and unmodified base; one sequential seed on reused development holdout30.' if complete else 'Fresh comparison pending until both arms and the final pair checks finish.') if fresh else 'A separate second executable answer inside the same clock; selected first-answer control is explicitly reused. No training.' if second else 'One new inline-board arm against the explicitly reused R56 base control. No training; all other settings matched.' if presentation else
                            ('Completed model comparison; no RL adapter used.' if thinkingcap else
                            'Corrected test of saved weights; it does not validate the earlier training process.')
                            if complete else 'Comparison pending until both models finish. Running scores are provisional.'))
    return sorted(groups.values(), key=lambda g: g['run_number'], reverse=True)


def public_dashboard_payload(snapshot):
    """Task traces remain available on demand, never retransferred on every poll."""
    return {key: value for key, value in snapshot.items() if key != 'details'}
