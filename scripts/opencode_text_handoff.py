"""Export verified teacher text without exposing teacher code to the student."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_digest(tasks):
    return hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build_handoff(root, tasks, started):
    from run_opencode_compact_policy import parse_response
    sources = {}

    def read(path):
        sources[str(path.resolve())] = sha(path)
        return json.loads(path.read_text())

    run = read(root/'run.json')
    complete = read(root/'COMPLETE.json')
    frozen = read(root/'GENERATION_FROZEN.json')
    if (run['global_started_unix'] != started or run['global_budget_seconds'] != 900
            or complete['status'] != 'TEACHER_GENERATION_FROZEN_NO_QUERY_EXECUTION'
            or complete['query_inputs_executed'] is not False
            or not started <= frozen['unix'] <= complete['completed_unix'] <= started+900):
        raise ValueError('teacher scope or shared budget differs')
    if set(frozen['candidate_records']) != set(tasks):
        raise ValueError('teacher panel differs')
    entries = {}
    for task, candidates in frozen['candidate_records'].items():
        for candidate in candidates:
            if not candidate['full_training_pass']:
                continue
            directory = root/task/f"step-{candidate['step']}"
            verifier = read(directory/'verifier.json')
            body = read(directory/'request.body')
            context = json.loads(body['messages'][1]['content'])
            if (set(context) != {'demonstrations','previous_program','training_feedback'}
                    or context['demonstrations'] != tasks[task]['train']):
                raise ValueError('teacher learner input scope differs')
            if (not verifier['full_pass'] or verifier['input_mutations'] or verifier['errors']
                    or verifier['training_only'] is not True or verifier['test_inputs_executed'] is not False
                    or verifier['total_pairs'] != len(tasks[task]['train'])):
                raise ValueError('teacher candidate is not strictly demonstration verified')
            program, explanation = parse_response(read(directory/'response.body'))
            if hashlib.sha256(program.encode()).hexdigest() != candidate['program_sha256']:
                raise ValueError('teacher verified program identity differs')
            if not started <= candidate['observed_unix'] <= frozen['unix']:
                raise ValueError('teacher candidate timestamp differs')
            entries[task] = {key:explanation[key] for key in ('rule','evidence')}
            break
    return {'schema':'opencode-text-handoff-v1','global_started_unix':started,'teacher_root':str(root.resolve()),
            'tasks_sha256':task_digest(tasks),'entries':entries,'source_sha256':sources,
            'coverage':len(entries),'query_correctness_claimed':False}


def load_handoff(path, tasks, started):
    value = json.loads(path.read_text())
    if (value['schema'] != 'opencode-text-handoff-v1' or value['global_started_unix'] != started
            or value['tasks_sha256'] != task_digest(tasks) or value['query_correctness_claimed'] is not False):
        raise ValueError('handoff identity differs')
    for source, expected in value['source_sha256'].items():
        if sha(Path(source)) != expected:
            raise ValueError('teacher source changed')
    entries = value['entries']
    if not set(entries) <= set(tasks) or value['coverage'] != len(entries):
        raise ValueError('handoff coverage differs')
    for entry in entries.values():
        if set(entry) != {'rule','evidence'} or any(not isinstance(v,str) for v in entry.values()):
            raise ValueError('student handoff must contain text rule and evidence only')
    if value != build_handoff(Path(value['teacher_root']),tasks,started):
        raise ValueError('handoff differs from verified teacher sources')
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('teacher','challenges','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--started-unix',type=float,required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    tasks = json.loads(args.challenges.read_text())
    if any(set(q) != {'input'} for task in tasks.values() for q in task['test']):
        raise ValueError('query labels forbidden')
    args.output.write_text(json.dumps(build_handoff(args.teacher,tasks,args.started_unix),indent=2)+'\n')


if __name__ == '__main__':
    main()
