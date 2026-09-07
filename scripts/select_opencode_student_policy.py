"""Select one standalone 4B policy and separately assess fresh text handoff."""
import argparse
import hashlib
import json
from pathlib import Path

from select_opencode_compact_checkpoint import assess


def select(scores,audit,mapping):
    if set(mapping)!= {'base','champion','adapters','handoff'} or set(mapping['adapters'])!={'7','14'}:
        raise ValueError('student arm mapping differs from frozen plan')
    pairs=[mapping['base'],mapping['champion'],mapping['handoff'],*mapping['adapters'].values()]
    names=[name for pair in pairs for name in pair]
    if len(names)!=len(set(names)) or set(names)!=set(scores['results']) or set(names)!=set(audit['arms']):
        raise ValueError('student comparison coverage differs')
    def arm(pair,kind):
        if len(pair)!=2 or [scores['arm_metadata'][n]['replicate'] for n in pair]!=[0,1]:
            raise ValueError('student replicates are not paired')
        rows=[]
        for name in pair:
            metadata=scores['arm_metadata'][name]
            if metadata['kind']!=kind:raise ValueError('arm kind differs')
            cutoff=[r for r in scores['results'][name] if r['cutoff_seconds']==3600]
            if len(cutoff)!=1:raise ValueError('global cutoff missing')
            rows.append({'score':cutoff[0]['task_macro'],'seconds':metadata['observed_completion_seconds'],
                         'protocol_clean':audit['arms'][name]['protocol_clean'] is True})
        return rows
    controls=[arm(mapping['base'],'compact'),arm(mapping['champion'],'champion')]
    adapters={key:assess(arm(pair,'compact'),controls) for key,pair in mapping['adapters'].items()}
    handoff=assess(arm(mapping['handoff'],'compact'),controls)
    eligible=[key for key,result in adapters.items() if result['eligible']]
    selected=sorted(eligible,key=lambda key:(-adapters[key]['pooled_score'],adapters[key]['mean_seconds'],key))[0] if eligible else None
    clean=all(audit['arms'][name]['protocol_clean'] is True for name in names)
    return {'status':'STUDENT_DEVELOPMENT_ASSESSED','selected_standalone_adapter':selected,
            'escalation_student_policy':('adapter-'+selected if selected else 'base') if clean else None,
            'adapter_results':adapters,'text_handoff_result':handoff,
            'latent_prerequisite_observed':bool(clean and handoff['eligible']),
            'latent_experiment_authorized_by_this_receipt':False,
            'selection_scope':'Standalone policy for subsequent bounded escalation; handoff is a separate end-to-end comparison.',
            'confirmation_complete':False,'four_l4_complete':False,'promoted':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scores','protocol-audit','mapping','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    raw=args.scores.read_bytes();audit=json.loads(args.protocol_audit.read_text())
    if audit['status']!='COMPLETE' or audit['score_file_sha256']!=hashlib.sha256(raw).hexdigest():
        raise ValueError('protocol audit does not bind these scores')
    result=select(json.loads(raw),audit,json.loads(args.mapping.read_text()))
    result['artifact_sha256']={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
        [('scores',args.scores),('protocol_audit',args.protocol_audit),('mapping',args.mapping)]}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
