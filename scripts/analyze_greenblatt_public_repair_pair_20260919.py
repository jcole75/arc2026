#!/usr/bin/env python3
"""Paired reused-search repair comparison; never a fresh-run leaderboard score."""
import json
from pathlib import Path
from analyze_arc2_greenblatt_policy_v1 import rows

base = Path('eval_out/qwen27_greenblatt_public_dev15_k4_repair_20260919_v1')
direct = Path('eval_out/qwen27_greenblatt_public_dev15_direct_repair_20260919_v1')
for f in ['challenges.json', 'selection.json']:
    assert (base/f).read_bytes() == (direct/f).read_bytes(), f
challenges = json.loads((base/'challenges.json').read_text())
selection = json.loads((base/'selection.json').read_text())
search = {(r['task_id'], r['sample_index']): r['normalized']['verification'] for r in rows(base/'search/scored_attempts.jsonl')}
result = {'scope':'paired repair ablation; inherited search; excluded from fresh-run leaderboard', 'query_count':sum(len(c['test']) for c in challenges.values()),'arms':{}}
for label, root in [('reasoning',base),('direct',direct)]:
    repairs = {r['task_id']:r['normalized']['verification'] for r in rows(root/'reasoning_repair/scored_attempts.jsonl')}
    assert (root/'COMPLETE').exists()
    details=[]
    for row in selection['selections']:
        t=row['task_id']; selected=row.get('selected'); original=search.get((t,selected['sample_index'])) if selected else None
        repaired=repairs.get(t)
        candidates=([original,repaired] if original and original.get('demo_exact') else [repaired,original])
        candidates=[x for x in candidates if x is not None]
        n=len(challenges[t]['test'])
        details.append({'task_id':t,'top2_hits':sum(any(c['test_query_exact'][i] for c in candidates) for i in range(n)), 'repair_training_pass':bool(repaired and repaired.get('demo_exact'))})
    plan=json.loads((root/'reasoning_repair/generation_plan.json').read_text())
    attempts=rows(root/'reasoning_repair/generation_attempts.jsonl')
    result['arms'][label]={'top2_hits':sum(x['top2_hits'] for x in details),'repair_completion_tokens':sum((x.get('usage') or {}).get('completion_tokens',0) for x in attempts),'repair_through_cleanup_seconds':float((root/'FINISHED_UNIX').read_text())-plan['started_unix'],'observed_startup_through_cleanup_seconds':float((root/'FINISHED_UNIX').read_text())-float((root/'STARTED_UNIX').read_text()),'includes_search_in_observed_clock':label=='reasoning','tasks':details}
result['warning']='Direct observed clock excludes inherited search. Do not compare its raw end-to-end rate against the full reasoning pipeline.'
(direct/'PAIRED_REPAIR_RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:{a:b for a,b in v.items() if a!='tasks'} for k,v in result['arms'].items()},indent=2))
