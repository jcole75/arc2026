"""Choose at most one development-qualified policy before reserved confirmation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from select_opencode_compact_checkpoint import assess


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def choose(candidates):
    if len({c['policy_id'] for c in candidates})!=len(candidates):raise ValueError('duplicate policy identities')
    for c in candidates:
        if not math.isfinite(c['pooled_score']) or not 0<=c['pooled_score']<=1 or not math.isfinite(c['mean_seconds']) or c['mean_seconds']<0:
            raise ValueError('invalid development metric')
    return sorted(candidates,key=lambda c:(-c['pooled_score'],c['mean_seconds'],c['policy_id']))[0] if candidates else None


def stage(root,kind):
    scores_path=root/'scores.json';audit_path=root/'protocol_audit.json';mapping_path=root/'mapping.json'
    scores=json.loads(scores_path.read_text());audit=json.loads(audit_path.read_text());mapping=json.loads(mapping_path.read_text())
    if audit['status']!='COMPLETE' or audit['score_file_sha256']!=sha(scores_path):raise ValueError('stage audit binding differs')
    for name,expected in scores['source_sha256'].items():
        if name==scores['solutions_path']:continue
        if sha(Path(name))!=expected:raise ValueError('scored stage evidence changed')
    def rows(pair):
        if len(pair)!=2 or [scores['arm_metadata'][n]['replicate'] for n in pair]!=[0,1]:raise ValueError('unpaired stage')
        result=[]
        for name in pair:
            cutoff=[r for r in scores['results'][name] if r['cutoff_seconds']==3600]
            if len(cutoff)!=1:raise ValueError('stage cutoff differs')
            result.append({'score':cutoff[0]['task_macro'],'seconds':scores['arm_metadata'][name]['observed_completion_seconds'],
                           'protocol_clean':audit['arms'][name]['protocol_clean'] is True})
        return result
    controls=[rows(mapping['base']),rows(mapping['champion'])]
    candidates=mapping['adapters'] if kind=='student' else mapping['candidates']
    eligible=[]
    for key,pair in candidates.items():
        result=assess(rows(pair),controls)
        if result['eligible']:eligible.append({'policy_id':kind+'-'+key,**result,'paired_arms':pair})
    # Preserve each stage's at-most-one checkpoint selection before comparing policies.
    selected=choose(eligible)
    output=[selected] if selected else []
    if kind=='student':
        result=assess(rows(mapping['handoff']),controls)
        if result['eligible']:output.append({'policy_id':'student-text-handoff',**result,'paired_arms':mapping['handoff']})
    for candidate in output:
        candidate.update({'stage_root':str(root),'matched_control_arms':mapping['base'],
                          'champion_arms':mapping['champion']})
    hashes={str(p):sha(p) for p in [scores_path,audit_path,mapping_path]}
    return output,hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('teacher','student','escalation','fallback','plan','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    if sha(args.plan)!='b60ae834a8d6e1c340b0e2ae437783d4f117555dedbbc9651460762f317f0ea5':
        raise ValueError('confirmation preregistration changed')
    candidates=[];sources={str(args.plan):sha(args.plan)}
    # Require terminal gate evidence from every planned development stage.
    for root,kind,marker in [(args.teacher,'teacher','27B_GATE_COMPLETE.json'),
            (args.student,'student','STUDENT_GATE_COMPLETE.json'),(args.escalation,'escalation','ESCALATION_GATE_COMPLETE.json'),
            (args.fallback,'fallback','FALLBACK_GATE_COMPLETE.json')]:
        path=root/marker;gate=json.loads(path.read_text());sources[str(path)]=sha(path)
        if gate.get('promoted') is not False:raise ValueError('unexpected pre-confirmation promotion claim')
        if kind=='fallback' and gate.get('status')=='SKIPPED_NO_QUALIFYING_27B_CHECKPOINT':
            teacher=json.loads((args.teacher/'27B_GATE_COMPLETE.json').read_text())
            if teacher['selected_checkpoint'] is not None:raise ValueError('fallback skip contradicts teacher gate')
            continue
        values,hashes=stage(root,kind);candidates.extend(values);sources.update(hashes)
    chosen=choose(candidates)
    result={'status':'CANDIDATE_CHOSEN_REQUIRES_POLICY_FREEZE' if chosen else 'NO_DEVELOPMENT_CANDIDATE_QUALIFIED',
            'selected':chosen,'eligible_candidates':candidates,'source_sha256':sources,
            'confirmation_started':False,'policy_artifacts_frozen':False,'four_l4_complete':False,'promoted':False}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
