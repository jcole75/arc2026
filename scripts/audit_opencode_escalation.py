"""Reconstruct every delivered cascade snapshot without correctness labels."""
import hashlib
import json
from pathlib import Path

from audit_opencode_comparison_protocol import audit_compact
from observe_opencode_escalation import recorded_predictions
from opencode_selective_escalation import preserve_and_merge
from prepare_opencode_escalation import prepare


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root,tasks):
    failures=[];student=root/'student/evaluation'
    run=json.loads((student/'run.json').read_text());started=run['global_started_unix']
    student_audit=audit_compact(student,tasks)
    panel=run.get('panel','development')
    prepared=prepare(student,tasks,{panel+'_ids':list(tasks)},started,panel)
    routed=json.loads((root/'routing/challenges.json').read_text())
    if routed!=prepared['challenges']:failures.append('teacher routing differs from frozen student holes')
    primary=json.loads((student/'submission.json').read_text());primary_sha=sha(student/'submission.json')
    final=primary;count=0;previous=started
    for path in sorted((root/'publication_observations').glob('*.receipt.json')):
        receipt=json.loads(path.read_text());source=receipt['source'];count+=1
        snapshot=path.with_name(path.name.replace('.receipt.json','.submission.json'))
        if sha(snapshot)!=receipt['submission_sha256']:failures.append('cascade snapshot hash differs')
        if not previous<=receipt['observed_unix']<=started+3600:failures.append('cascade publication outside clock')
        previous=receipt['observed_unix']
        if source['phase']=='student':
            expected=primary
            if source['submission_sha256']!=primary_sha:failures.append('student source differs')
        elif source['phase']=='teacher':
            prefix=root/'publication_observations'/f"teacher_{receipt['checkpoint_sequence']:06d}"
            records_path=Path(str(prefix)+'.records.json');submission_path=Path(str(prefix)+'.submission.json')
            if sha(records_path)!=source['records_sha256'] or sha(submission_path)!=source['submission_sha256']:
                failures.append('teacher source hash differs')
            records=json.loads(records_path.read_text());published=json.loads(submission_path.read_text())
            if set(published)!=set(routed):failures.append('teacher publication panel differs')
            if source['student_submission_sha256']!=primary_sha:failures.append('teacher merge primary differs')
            canonical=json.dumps(published,sort_keys=True,separators=(',',':')).encode()
            if records['metadata']['last_checkpoint_submission_sha256']!=hashlib.sha256(canonical).hexdigest():
                failures.append('teacher records are not coherent with publication')
            for record in records['records']:
                if record.get('audit',{}).get('protocol_clean') is not True:
                    failures.append('teacher production protocol audit not clean')
            expected,replacements=preserve_and_merge(primary,recorded_predictions(published,records['records']),tasks)
            if replacements!=source['replacements']:failures.append('replacement receipt differs')
        else:raise ValueError('unexpected cascade publication source')
        final=json.loads(snapshot.read_text())
        if final!=expected:failures.append('cascade snapshot differs from primary-preserving reconstruction')
    if not count:failures.append('no cascade publication receipts')
    if json.loads((root/'submission.json').read_text())!=final:failures.append('cascade final differs from last snapshot')
    done=json.loads((root/'CASCADE_FROZEN.json').read_text())
    if done['global_started_unix']!=started or done['global_deadline_unix']!=started+3600:
        failures.append('cascade final clock differs')
    return {'protocol_clean':student_audit['protocol_clean'] and not failures,'failures':failures,
            'student_audit':student_audit,'snapshot_count':count,'query_labels_read':False,
            'scope':'frozen student routing, production teacher audits, snapshot reconstruction and shared cutoff'}
