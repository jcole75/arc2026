#!/usr/bin/env python3
"""Independently execute extracted targets on demonstrations in isolated sandboxes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--requests',type=Path,required=True)
    p.add_argument('--runtime-bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise SystemExit('refusing overwrite')
    sys.path[:0]=[str(args.runtime_bundle),str(args.runtime_bundle/'scripts')]
    import eval_opencode_precommit_reconcile_arc2 as protocol
    from src.modules import opencode_arc_runner as harness
    source=args.requests/'requests.jsonl'
    raw=source.read_bytes()
    rows=[json.loads(line) for line in raw.splitlines() if line]
    manifest=args.requests/'SHA256SUMS'
    expected={name:digest for digest,name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    if hashlib.sha256(raw).hexdigest()!=expected['requests.jsonl']:raise ValueError('request corpus changed')
    args.output.mkdir(parents=True)
    results=[]
    for row in rows:
        prompt=json.loads(row['messages'][1]['content'])
        if set(prompt)!={'demonstrations','previous_program','previous_training_verifier','verified_program','new_training_verifier'}:
            raise ValueError('unexpected task fields')
        source_text=row['verified_target_program']
        if source_text!=prompt['verified_program'] or hashlib.sha256(source_text.encode()).hexdigest()!=row['provenance']['after_sha256']:
            raise ValueError('target source mismatch')
        workspace=Path(tempfile.mkdtemp(prefix='target-recheck-',dir=args.output))
        try:
            harness.seed_task_code_workspace({'train':prompt['demonstrations'],'test':[]},workspace,
                base_url='http://127.0.0.1:1',model_id='no-model',include_test_inputs=False)
            (workspace/'solver.py').write_text(source_text)
            (workspace/'atomic_training_score.py').write_text(protocol.ATOMIC_TRAINING_SCORE_SCRIPT)
            command=protocol._run_solver_command(workspace,['/usr/bin/python3','atomic_training_score.py'],
                bwrap_bin='/usr/bin/bwrap',sandbox=True,sandbox_network_mode='isolated',timeout_s=15)
            marker='ATOMIC_COMMIT_RESULT='
            encoded=[line[len(marker):] for line in command.stdout.splitlines() if line.startswith(marker)]
            if command.returncode!=0 or len(encoded)!=1:raise ValueError('ambiguous or missing training-verifier result')
            report=json.loads(encoded[0])
            if report['total_pairs']!=len(prompt['demonstrations']) or report['training_only'] is not True or report['test_inputs_executed'] is not False:
                raise ValueError('verifier contract failed')
            original=row['provenance']['after_training_verifier']
            match=(report['exact_pairs']==original['pair_passes'] and report['full_pass']==original['passed'])
            eligible=bool(match and report['compile_ok'] and not report['errors'] and report['input_mutations']==0)
            results.append({'id':row['id'],'task_id':row['task_id'],'source_sha256':row['provenance']['after_sha256'],
                'verifier':report,'matches_original_training_pass_counts':match,
                'eligible_for_explanation':eligible,'approved_for_training':False,
                'stdout_sha256':hashlib.sha256(command.stdout.encode()).hexdigest()})
        finally:shutil.rmtree(workspace)
    summary={'schema':'opencode-compaction-target-recheck-v1','status':'PASS' if all(r['eligible_for_explanation'] for r in results) else 'REJECTED_TARGETS',
             'request_sha256':hashlib.sha256(raw).hexdigest(),'verifier_script_sha256':hashlib.sha256(protocol.ATOMIC_TRAINING_SCORE_SCRIPT.encode()).hexdigest(),
             'targets':len(results),'full_training_passes':sum(r['verifier']['full_pass'] for r in results),
             'input_mutations':sum(r['verifier']['input_mutations'] for r in results),'results':results,
             'query_inputs_available':False,'query_outputs_read':False,'training_approved':False}
    (args.output/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))


if __name__=='__main__':main()
