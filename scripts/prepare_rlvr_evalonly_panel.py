"""Freeze an evaluation-only ARC2 development split without selecting on scores."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def visible_signature(task):
    """Ignore task IDs and pair order; never include hidden query outputs."""
    canonical = dict(
        train=sorted(json.dumps(p, sort_keys=True) for p in task['train']),
        test=sorted(json.dumps(p['input']) for p in task['test']),
    )
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def select_panel(evaluation, all_tasks, old_manifest, exposure, count=30, seed=None):
    """Use the existing holdout identity; reserve no additional tasks."""
    selected = sorted(old_manifest['heldout_ids'])
    if len(selected) != 30 or count != 30 or not set(selected) <= set(evaluation):
        raise ValueError('evaluation requires exactly the existing public holdout30')
    exposed = set(exposure['task_ids'])
    unknown = exposed - set(all_tasks)
    if unknown:
        raise ValueError('unresolved historical task identities: ' + str(sorted(unknown)))
    forbidden_signatures = {visible_signature(all_tasks[k]) for k in exposed}
    if set(selected) & exposed or any(visible_signature(all_tasks[k]) in forbidden_signatures for k in selected):
        raise ValueError('holdout30 has recorded RL exposure or a visible duplicate')
    return selected, dict(selection='Use the existing fixed holdout30 unchanged; no additional reservation',
        selected_without_query_outcomes=True, additional_reserved_tasks=0)


def build(repository, old_manifest_path, exposure_path, output, count=30):
    old = read(old_manifest_path)
    # Pin all official inputs to the prior campaign's source checksums.
    for relative, expected in old['sources'].items():
        if sha(repository / relative) != expected:
            raise ValueError('official source checksum mismatch: ' + relative)
    training = read(repository/'data/arc-agi-2_training_challenges.json')
    evaluation = read(repository/'data/arc-agi-2_evaluation_challenges.json')
    if set(training) & set(evaluation):
        raise ValueError('official source ID collision')
    all_tasks = {**training, **evaluation}
    exposure = read(exposure_path)
    selected, selection = select_panel(evaluation, all_tasks, old, exposure, count)
    protected = set(selected)
    protected_signatures = {visible_signature(all_tasks[k]) for k in protected}
    train_ids = [k for k in sorted(all_tasks)
                 if k not in protected and visible_signature(all_tasks[k]) not in protected_signatures]
    # Read labels only after the panel is frozen. They are written under grader/.
    gold = {**read(repository/'data/arc-agi-2_training_solutions.json'),
            **read(repository/'data/arc-agi-2_evaluation_solutions.json')}
    actor = lambda ids: {k: {'train': all_tasks[k]['train'],
                            'test': [{'input': q['input']} for q in all_tasks[k]['test']]} for k in ids}
    source = {k: 'official_evaluation' if k in evaluation else 'official_training' for k in all_tasks}
    split = lambda ids: dict(task_ids=sorted(ids), task_count=len(ids),
        query_count=sum(len(all_tasks[k]['test']) for k in ids),
        official_training_tasks=sum(k in training for k in ids),
        official_evaluation_tasks=sum(k in evaluation for k in ids))
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {'actor/train_challenges.json': actor(train_ids),
                 'actor/development_challenges.json': actor(selected),
                 'grader/train_solutions.json': {k: gold[k] for k in train_ids},
                 'grader/development_solutions.json': {k: gold[k] for k in selected},
                 'RL_EXPOSURE_AUDIT.json': exposure}
    for relative, value in artifacts.items():
        p=output/relative; p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(value, indent=2)+'\n')
    manifest = {**old, 'schema': 'arc2-rlvr-holdout30-development-v3',
        'parent_manifest_sha256': sha(old_manifest_path),
        'evaluation_only_development': True,
        'development_title': 'Public evaluation holdout30',
        'development_is_reserved_holdout': True,
        'holdout_excluded_from_all_generated_solutions': False,
        'holdout_excluded_from_rl_training': True,
        'development_query_labels_host_only': True,
        'development_selection': selection,
        'source_by_task': source,
        'legacy_sanity_ids': [],
        'splits': {'train': split(train_ids), 'development': split(selected)},
        'artifact_sha256': {k: sha(output/k) for k in artifacts},
        'exposed_rl_task_ids': exposure['task_ids'],
        'data_selection_uses_query_outcomes': False,
        'evaluation_warning': 'The existing holdout30 is used for development and remains excluded from RL. Repeated use to guide experiments means it is not an untouched final test. Unknown base-model pretraining exposure is not ruled out.',
        'exact_visible_duplicates_of_development_excluded': sorted(k for k in sorted(all_tasks)
             if k not in protected and visible_signature(all_tasks[k]) in protected_signatures)}
    (output/'MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',type=Path,required=True)
    p.add_argument('--old-manifest',type=Path,required=True)
    p.add_argument('--exposure',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=build(args.repository,args.old_manifest,args.exposure,args.output)
    print(json.dumps({'splits':result['splits'],'selection':result['development_selection']},indent=2))
