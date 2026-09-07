#!/usr/bin/env python3
"""Audit encoding delivery and apply the frozen paired gate to complete arms."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess(candidate, control):
    if len(candidate) != 2 or len(control) != 2:
        raise ValueError('two paired replicates required')
    for row in candidate + control:
        if not 0 <= row['score'] <= 1 or not math.isfinite(row['seconds']) or row['seconds'] < 0:
            raise ValueError('invalid comparison metric')
    if not all(row['clean'] for row in candidate + control):
        return {'eligible': False, 'reason': 'protocol_audit_failed'}
    if any(c['score'] < b['score'] for c, b in zip(candidate, control)):
        return {'eligible': False, 'reason': 'per_replicate_quality_regression'}
    score = sum(r['score'] for r in candidate) / 2
    baseline = sum(r['score'] for r in control) / 2
    seconds = sum(r['seconds'] for r in candidate) / 2
    baseline_seconds = sum(r['seconds'] for r in control) / 2
    eligible = score > baseline or (score == baseline and seconds <= .85 * baseline_seconds)
    return {'eligible': eligible, 'reason': 'paired_gate_pass' if eligible else 'insufficient_gain',
            'pooled_score': score, 'mean_seconds': seconds}


def text_content(messages):
    texts = []
    for message in messages:
        content = message.get('content', '')
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(part.get('text', '') for part in content if isinstance(part, dict))
    return '\n'.join(texts)


def request_seed_clean(body, replicate, matched_prompts):
    """Distinguish seeded OpenCode traffic from unchanged host finalization."""
    if body.get('stream') is True:
        return body.get('seed') == 20260905 + replicate
    messages = body.get('messages', [])
    if (body.get('stream') is not False or len(messages) != 1
            or messages[0].get('role') != 'user' or not matched_prompts
            or body.get('temperature') != 1.0 or body.get('top_p') != .95
            or body.get('top_k') != 20 or body.get('max_tokens') != 12288):
        return False
    prompt = text_content(messages)
    if prompt.startswith('Produce a coherent second-best ARC answer for this task.'):
        return body.get('seed') == 1
    if prompt.startswith('The executable shared solver did not produce a valid candidate for\n'):
        return body.get('seed') == 2
    # Formatting retries preserve the parent host request's fixed seed.
    if prompt.startswith('Your direct ARC answer could not be parsed as the required JSON.'):
        return body.get('seed') in (1, 2)
    return False


def audit_arm(root, encoding, replicate, tasks, runner):
    failures = []
    sources = {}
    (root / 'GENERATION_FROZEN').read_bytes()
    records_path = root / 'pilot/records.json'
    records = json.loads(records_path.read_text())['records']
    sources[str(records_path)] = sha(records_path)
    for record in records:
        if record.get('audit', {}).get('protocol_clean') is not True:
            failures.append('production protocol failed: ' + record['task_id'])
    expected_queries = {(tid, i) for tid, task in tasks.items() for i in range(len(task['test']))}
    seen = [(r['task_id'], int(r['test_index'])) for r in records]
    if len(seen) != len(set(seen)) or not set(seen) <= expected_queries:
        failures.append('invalid record coverage')
    prompts = {tid: runner.build_task_user_prompt(task, board_encoding=encoding) for tid, task in tasks.items()}
    seen_prompts = set()
    request_count = 0
    for path in sorted((root / 'pilot/http_capture').glob('*/request.body')):
        body = json.loads(path.read_text()) if path.stat().st_size else {}
        if 'messages' not in body:
            continue
        request_count += 1
        sources[str(path)] = sha(path)
        text = text_content(body['messages'])
        matched = {tid for tid, prompt in prompts.items() if prompt in text}
        if not request_seed_clean(body, replicate, matched):
            failures.append('request seed or call path differs: ' + path.parent.name)
        seen_prompts.update(matched)
    if not request_count:
        failures.append('no captured model requests')
    # Deadline starvation can leave tasks undispatched. Every recorded task must
    # nevertheless be linked to a captured, exactly encoded initial prompt.
    if not {r['task_id'] for r in records} <= seen_prompts:
        failures.append('recorded task lacks exact encoded prompt')
    seen_workspaces = set()
    for readme in (root / 'pilot/scratch').glob('*/README.md'):
        task_id = readme.parent.name.removeprefix('scratch_')
        if task_id not in tasks:
            continue
        seen_workspaces.add(task_id)
        sources[str(readme)] = sha(readme)
        if runner.build_training_user_prompt(tasks[task_id], board_encoding=encoding) not in readme.read_text():
            failures.append('workspace encoding differs: ' + task_id)
        fixture = readme.parent / 'arc_data.json'
        sources[str(fixture)] = sha(fixture)
        if json.loads(fixture.read_text()) != {'train': tasks[task_id]['train']}:
            failures.append('integer training fixture differs: ' + task_id)
    if not {r['task_id'] for r in records} <= seen_workspaces:
        failures.append('recorded task lacks audited workspace')
    if any(sha(Path(path)) != expected for path, expected in sources.items()):
        raise ValueError('audit source changed during inspection')
    return {'protocol_clean': not failures, 'failures': failures, 'requests': request_count,
            'captured_task_prompts': sorted(seen_prompts), 'source_sha256': sources}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['scores', 'runs', 'challenges', 'runner', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    scores = json.loads(args.scores.read_text())
    tasks = json.loads(args.challenges.read_text())
    specs = json.loads(args.runs.read_text())
    assert scores['labels_used_only_after_all_arms_frozen'] is True
    assert scores['challenges_sha256'] == sha(args.challenges)
    assert all(set(q) == {'input'} for t in tasks.values() for q in t['test'])
    assert {s['name'] for s in specs} == set(scores['results'])
    for path, expected in scores['source_sha256'].items():
        if path == scores['solutions_path']:
            continue  # The audit never opens query labels.
        if sha(Path(path)) != expected:
            raise ValueError('scored source changed before encoding audit')
    module = importlib.util.spec_from_file_location('frozen_encoding_runner', args.runner)
    runner = importlib.util.module_from_spec(module)
    module.loader.exec_module(runner)
    audits = {}
    groups = {}
    for spec in specs:
        name = spec['name']; encoding, suffix = name.rsplit('-r', 1); replicate = int(suffix)
        assert replicate in (0, 1) and spec['replicate'] == replicate
        audits[name] = audit_arm(Path(spec['root']), encoding, replicate, tasks, runner)
        final = [r for r in scores['results'][name] if r['cutoff_seconds'] == 3600]
        assert len(final) == 1
        groups.setdefault(encoding, {})[replicate] = {
            'score': final[0]['task_macro'],
            'seconds': scores['arm_metadata'][name]['observed_completion_seconds'],
            'clean': audits[name]['protocol_clean']}
    assert set(groups) <= set(runner.BOARD_ENCODING_ALPHABETS) and 'digits' in groups
    assert all(set(g) == {0, 1} for g in groups.values())
    control = [groups['digits'][i] for i in (0, 1)]
    results = {name: assess([g[i] for i in (0, 1)], control) for name, g in groups.items() if name != 'digits'}
    passed = [name for name, result in results.items() if result['eligible']]
    selected = min(passed, key=lambda n: (-results[n]['pooled_score'], results[n]['mean_seconds'], n)) if passed else None
    report = {'status': 'ENCODING_STAGE_ASSESSED', 'selected_encoding': selected,
              'panel': scores['panel'], 'candidate_results': results, 'arms': audits,
              'scores_sha256': sha(args.scores), 'runner_sha256': sha(args.runner),
              'runs_sha256': sha(args.runs), 'query_labels_read_by_audit': False,
              'promoted': False, 'limitation': 'Mechanical audit; nondeterministic GPU scheduling remains possible.'}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'selected_encoding': selected, 'candidate_results': results}))


if __name__ == '__main__':
    main()
