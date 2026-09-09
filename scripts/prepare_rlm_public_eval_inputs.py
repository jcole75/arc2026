"""Freeze existing evaluation panel inputs without reading query solutions."""
from pathlib import Path
import argparse, hashlib, json


def digest(data): return hashlib.sha256(data).hexdigest()

def prepare(root, output):
    if output.exists(): raise ValueError('Prepared inputs already exist; do not overwrite')
    source = root/'data/arc-agi-2_evaluation_challenges.json'
    source_bytes = source.read_bytes()
    expected_source='e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8'
    assert digest(source_bytes)==expected_source
    tasks=json.loads(source_bytes)
    audit_path=root/'docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json'
    audit=json.loads(audit_path.read_text())
    exposed={tid for s in audit['known_exposure_sets'].values() if isinstance(s,dict)
             for tid in s.get('task_ids',[])}
    panels=[('random15','eval_out/opencode_random_eval15_20260907/MANIFEST.json',
             '9efad2b107f94130711761b14e9d606f28d881897ec823d3e5a3b229b2385e5e'),
            ('confirmation15','eval_out/opencode_rlm_confirmation_eval15_20260908/PANEL_MANIFEST.json',
             '078410a2131ea72af093bd1ec0ab8fc2cad99d49885ef7159d80f461b6e3e98c')]
    seen=set(); receipts=[]
    for name,path,sha in panels:
        raw=(root/path).read_bytes();assert digest(raw)==sha
        manifest=json.loads(raw); ids=manifest['task_ids'];assert len(set(ids))==15
        assert not seen.intersection(ids);seen.update(ids)
        selected={tid:{'train':[{'input':p['input'],'output':p['output']} for p in tasks[tid]['train']],
                       'test':[{'input':p['input']} for p in tasks[tid]['test']]} for tid in ids}
        count=sum(len(task['test']) for task in selected.values())
        assert count==manifest.get('query_count',manifest.get('query_count_metadata_only'))
        overlap=sorted(exposed.intersection(ids))
        if name=='confirmation15':assert not overlap
        folder=output/name;folder.mkdir(parents=True)
        (folder/'SOURCE_PANEL_MANIFEST.json').write_bytes(raw)
        challenge=json.dumps(selected,indent=2)+'\n'
        (folder/'challenges.json').write_text(challenge)
        baseline={tid:[{'attempt_1':[[0]],'attempt_2':[[0]]} for _ in selected[tid]['test']] for tid in ids}
        (folder/'empty_baseline.json').write_text(json.dumps(baseline,indent=2)+'\n')
        receipt={'status':'inputs_prepared_no_solver_dispatch','panel':name,'source_sha256':expected_source,
          'source_manifest_sha256':sha,'task_ids':ids,'task_count':15,'query_count':count,
          'challenge_sha256':digest(challenge.encode()),'known_training_collection_overlap_ids':overlap,
          'exposure_audit_sha256':digest(audit_path.read_bytes()),'historically_untouched':False,
          'query_outputs_in_challenges':False,'query_solution_file_read':False,
          'selection_changed':False,'query_answers_used_for_selection':False,
          'paired_generation_seed':20260910,'official_top2_target_points':6.0,
          'runtime_target_ratio_to_matched_original':0.5,
          'limitation':'Known exposure exclusion is task-ID based; served base-model pretraining is unknown. This panel has prior evaluation history.'}
        (folder/'INPUT_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
        names=['SOURCE_PANEL_MANIFEST.json','challenges.json','empty_baseline.json','INPUT_RECEIPT.json']
        (folder/'SHA256SUMS').write_text(''.join(f'{digest((folder/n).read_bytes())}  {n}\n' for n in names))
        receipts.append(receipt)
    return receipts

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(prepare(Path(__file__).resolve().parents[1],a.output),indent=2))
