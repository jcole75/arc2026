"""Bind one selected policy to existing GH200 artifacts before confirmation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from prepare_opencode_compaction_requests import verify_manifest

NFS=Path('/lambda/nfs/east-3/arc2026-drm')
RUNS=NFS/'runs'
TEACHER=NFS/'models/Qwen3.8-27B-1d4bf0f2-20260829'
STUDENT=NFS/'models/Qwen3.5-4B-851bf6e8-opencode-student-20260904'
TOKENIZER=NFS/'qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def recipe(policy,student_gate,teacher_gate):
    def compact(model,checkpoint=None):return {'kind':'compact','model':model,'checkpoint':checkpoint}
    if policy in ('teacher-7','teacher-14'):
        return compact('teacher',policy.split('-')[1]),compact('teacher')
    if policy in ('student-7','student-14'):
        return compact('student',policy.split('-')[1]),compact('student')
    if policy=='student-text-handoff':return {'kind':'handoff','model':'student','checkpoint':None},compact('student')
    if policy=='escalation-selective-escalation':
        selected=student_gate['escalation_student_policy']
        if selected not in ('base','adapter-7','adapter-14'):raise ValueError('student cascade selection differs')
        checkpoint=selected.split('-')[1] if selected!='base' else None
        return {'kind':'cascade','model':'student','checkpoint':checkpoint},compact('student',checkpoint)
    if policy=='fallback-27b-fallback':
        checkpoint=teacher_gate['selected_checkpoint']
        if checkpoint not in ('7','14'):raise ValueError('teacher fallback checkpoint absent')
        return {'kind':'cascade','model':'teacher','checkpoint':checkpoint},compact('teacher',checkpoint)
    raise ValueError('unknown selected policy')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('decision','bundle','runtime','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    if not Path('/lambda/nfs/east-3').is_mount() or not args.output.resolve().is_relative_to(NFS):
        raise ValueError('policy receipt must remain on mounted NFS')
    decision=json.loads(args.decision.read_text())
    if decision['status']!='CANDIDATE_CHOSEN_REQUIRES_POLICY_FREEZE' or decision['confirmation_started']:
        raise ValueError('no unexecuted selected policy')
    sources={str(args.decision):sha(args.decision)}
    gates={}
    for kind,folder,name in [('teacher','opencode_pro_development_after_repair_20260904','27B_GATE_COMPLETE.json'),
        ('student','opencode_pro_student_alone_20260904','STUDENT_GATE_COMPLETE.json')]:
        path=RUNS/folder/name
        expected=[v for k,v in decision['source_sha256'].items() if Path(k).name==name]
        if expected!=[sha(path)]:raise ValueError('remote development gate differs from decision')
        sources[str(path)]=sha(path);gates[kind]=json.loads(path.read_text())
    candidate,control=recipe(decision['selected']['policy_id'],gates['student'],gates['teacher'])
    for description in (candidate,control):
        checkpoint=description['checkpoint'];model=description['model']
        description['adapter']=None
        if checkpoint:
            training=RUNS/('opencode_pro_targeted_repair_pipeline_20260904' if model=='teacher' else 'opencode_pro_student_alone_20260904')/'training'
            adapter=training/f'checkpoint-{checkpoint}/adapter'
            comparison=RUNS/('opencode_pro_development_after_repair_20260904' if model=='teacher' else 'opencode_pro_student_alone_20260904')
            for replicate in (0,1):
                evidence=comparison/f'adapter-u{checkpoint}-r{replicate}/ADAPTER_SHA256SUMS'
                hashes={Path(line.split(maxsplit=1)[1]).name:line.split()[0] for line in evidence.read_text().splitlines()}
                for name in ('adapter_model.safetensors','adapter_config.json'):
                    if hashes[name]!=sha(adapter/name):raise ValueError('adapter changed since paired evaluation')
                    sources[str(adapter/name)]=hashes[name]
                sources[str(evidence)]=sha(evidence)
            description['adapter']=str(adapter)
    expected_markers={TEACHER:'4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962',
                      STUDENT:'76656cbb063b1678442948c859afb80e78d894a70a2a5fa12789a06d7255f85c'}
    for model,expected in expected_markers.items():
        path=model/'SNAPSHOT_COMPLETE.json'
        if sha(path)!=expected:raise ValueError('model snapshot marker changed')
        for name in ('SNAPSHOT_COMPLETE.json','config.json'):sources[str(model/name)]=sha(model/name)
    tokenizer_pins={TOKENIZER:['06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523','529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa', '12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce'],
        STUDENT:['5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42','316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8','a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715']}
    for tokenizer,pins in tokenizer_pins.items():
        for name,expected in zip(('tokenizer.json','tokenizer_config.json','chat_template.jinja'),pins):
            if sha(tokenizer/name)!=expected:raise ValueError('tokenizer changed since training')
            sources[str(tokenizer/name)]=expected
    bundle_sha=verify_manifest(args.bundle,allow_python_cache=True)
    if bundle_sha!='c74ce4dc07a2315b6948198a936cf21db6be2cda4adbc29e87dc1c541c05be5e':raise ValueError('confirmation runtime differs')
    runtime_sha=verify_manifest(args.runtime,allow_python_cache=True)
    if runtime_sha!='761034ff837f43e4bb26c72847b71ec64d1034a3f83f6b134a457a78f5d6b94b':raise ValueError('production runtime differs')
    image=subprocess.check_output(['sudo','docker','image','inspect','vllm/vllm-openai:v0.27.1','--format','{{.Id}}'],text=True).strip()
    champion_image=subprocess.check_output(['sudo','docker','inspect','qwen38-nvfp4-opencode-taskgroup-c30','--format','{{.Image}}'],text=True).strip()
    result={'status':'POLICY_ARTIFACTS_FROZEN','policy_id':decision['selected']['policy_id'],'candidate':candidate,'control':control,
            'source_sha256':sources,'bundle_sha256':bundle_sha,'runtime_sha256':runtime_sha,'docker_image_id':image,
            'champion_image_id':champion_image,'replicates':[0,1],'global_budget_seconds':3600,
            'base_weight_identity':'Pinned previously verified snapshot marker; all base shards are not rehashed here.',
            'confirmation_started':False,'four_l4_complete':False,'promoted':False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'policy_id':result['policy_id']}))


if __name__=='__main__':main()
