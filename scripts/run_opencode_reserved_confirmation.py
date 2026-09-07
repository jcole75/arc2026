"""Execute only a frozen candidate and controls on the reserved panel."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from prepare_opencode_compaction_requests import verify_manifest


def command(description,bundle,runtime,root,replicate,unit):
    model=description['model'];kind=description['kind'];adapter=description.get('adapter') or ''
    if model not in ('teacher','student'):raise ValueError('unknown confirmation model')
    common=[str(bundle),str(runtime),str(root),str(replicate)]
    if kind=='compact':
        launcher='run_opencode_compact_bf16_arm.sh' if model=='teacher' else 'run_opencode_student_bf16_arm.sh'
        return ['/bin/bash',str(bundle/launcher),*common,adapter]
    if kind=='handoff' and model=='student' and not adapter:
        return ['/bin/bash',str(bundle/'run_opencode_text_handoff_arm.sh'),*common]
    if kind=='cascade':
        return ['/bin/bash',str(bundle/'run_opencode_escalation_arm.sh'),*common,unit,adapter,
                'teacher27b' if model=='teacher' else 'student']
    raise ValueError('unsupported confirmation policy')


def verify(policy,bundle,runtime):
    for source,expected in policy['source_sha256'].items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=expected:raise ValueError('frozen policy source changed')
    if verify_manifest(bundle,allow_python_cache=True)!=policy['bundle_sha256'] or verify_manifest(runtime,allow_python_cache=True)!=policy['runtime_sha256']:
        raise ValueError('frozen runtime changed')
    for args,expected in [(['image','inspect','vllm/vllm-openai:v0.27.1','--format','{{.Id}}'],policy['docker_image_id']),
                          (['inspect','qwen38-nvfp4-opencode-taskgroup-c30','--format','{{.Image}}'],policy['champion_image_id'])]:
        if subprocess.check_output(['sudo','docker',*args],text=True).strip()!=expected:raise ValueError('Docker image changed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('policy','bundle','runtime','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--unit',required=True)
    args=p.parse_args();policy=json.loads(args.policy.read_text())
    if args.output.exists():raise ValueError('refusing overwrite')
    if policy['status']!='POLICY_ARTIFACTS_FROZEN' or policy['confirmation_started'] or policy['promoted']:
        raise ValueError('policy was not frozen before execution')
    if (args.bundle/'EVALUATION_PANEL').read_text().strip()!='confirmation':raise ValueError('not a confirmation bundle')
    verify(policy,args.bundle,args.runtime)
    args.output.mkdir(parents=True)
    (args.output/'POLICY_SHA256').write_text(hashlib.sha256(args.policy.read_bytes()).hexdigest()+'\n')
    (args.output/'STARTED.json').write_text(json.dumps({'unix':time.time(),'replicates':[0,1],
        'order':['candidate','control','champion'],'query_labels_read':False})+'\n')
    for replicate in (0,1):
        for category in ('candidate','control','champion'):
            verify(policy,args.bundle,args.runtime)
            root=args.output/f'{category}-r{replicate}'
            if category=='champion':
                argv=['/bin/bash',str(args.bundle/'run_opencode_champion_arm.sh'),str(args.bundle),str(args.runtime),str(root),args.unit]
            else:argv=command(policy[category],args.bundle,args.runtime,root,replicate,args.unit)
            subprocess.run(argv,check=True)
            if category=='candidate' and policy['candidate']['kind']=='handoff':
                from audit_opencode_text_handoff import audit
                result=audit(root,json.loads((args.bundle/'challenges.json').read_text()))
                (root/'independent_protocol_audit.json').write_text(json.dumps(result,indent=2)+'\n')
                if not result['protocol_clean']:raise ValueError('confirmation handoff audit failed')
    (args.output/'ALL_CONFIRMATION_ARMS_FROZEN').write_text(str(time.time())+'\n')


if __name__=='__main__':main()
