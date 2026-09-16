from pathlib import Path
import hashlib,json
b=Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910_prepared/bundle')
p=b/'scripts/run_rlm_vision_pair.py';s=p.read_text()
a=s.index('        from scripts.opencode_early_submission import publish_submission',s.index('def freeze_candidate_checkpoint'))
e=s.index('        # Preserve the strict arm',a)
s=s[:a]+'''        from scripts.opencode_early_answer_worker import publish_immutable
        # Choose an already durable immutable snapshot. Never republish from
        # worker records after the cutoff: shutdown may finish late records.
        cutoff = started + float(plan['solver_startup_inclusive_cutoff_seconds'])
        eligible = []
        for marker in Path(capture_commands['checkpoint_root']).glob('snapshots/*/COMPLETE.json'):
            if marker.stat().st_mtime > cutoff:
                continue
            complete = json.loads(marker.read_text())
            values = {}
            for name in ('submission', 'manifest', 'receipt'):
                raw = (marker.parent / (name + '.json')).read_bytes()
                if hashlib.sha256(raw).hexdigest() != complete.get(name + '_sha256'):
                    raise RuntimeError('candidate checkpoint hash mismatch')
                values[name] = json.loads(raw)
            candidate_receipt = values['receipt']
            if (candidate_receipt.get('run_id') != plan['run_id'] or
                    values['manifest'].get('selection_uses_query_labels') is not False):
                raise RuntimeError('candidate checkpoint provenance mismatch')
            durable = float(candidate_receipt['submission_durable_unix'])
            if durable <= cutoff:
                eligible.append((durable, str(marker.parent), candidate_receipt))
        if not eligible:
            raise RuntimeError('no durable candidate checkpoint before cutoff')
        _, frozen_snapshot_dir, receipt = max(eligible)
''' +s[e:]
s=s.replace("snapshot_dir = Path(receipt['submission_path']).parent", "snapshot_dir = Path(frozen_snapshot_dir)")
s=s.replace("        def valid_grid(value):\n            return isinstance(value, list) and bool(value) and value != [[0]]",'''        records_path = output / 'pilot' / 'records.json'
        records = json.loads(records_path.read_text()).get('records', []) if records_path.is_file() else []
        strict_available = {(r.get('task_id'), r.get('test_index')) for r in records
                            if r.get('submission_candidate_available') is True}

        def valid_grid(value):
            if not isinstance(value, list) or not 1 <= len(value) <= 30:
                return False
            width = len(value[0]) if isinstance(value[0], list) else 0
            return 1 <= width <= 30 and all(
                isinstance(row, list) and len(row) == width and all(
                    type(cell) is int and 0 <= cell <= 9 for cell in row)
                for row in value)
''')
s=s.replace("                if valid_grid(strict1):", "                if (task_id, index) in strict_available and valid_grid(strict1):")
s=s.replace("'attempt_1': chosen[0] if chosen else [[0]], 'attempt_2': chosen[1] if len(chosen) > 1 else [[0]]", "'attempt_1': chosen[0] if chosen else [], 'attempt_2': chosen[1] if len(chosen) > 1 else []")
s=s.replace("        if not state.get('cutoff_frozen'):\n            state['consumer_exit_code']", "        if not state.get('cutoff_frozen'):\n            freeze_candidate_checkpoint(plan, capture_commands, bundle, output, started, reason='natural_generation_and_consumer_completion')\n            state['consumer_exit_code']")
compile(s,str(p),'exec');p.write_text(s)
for name in ['PLAN.json','BUDGET_POLICY.json']:
 q=b/name;x=json.loads(q.read_text());x['salvage_cutoff_policy']='latest immutable checkpoint whose COMPLETE mtime and durable receipt time are at or before STARTED+990; no post-cutoff republish';x['combined_strict_availability_policy']='records.submission_candidate_available true; valid grids include [[0]]; missing slots []';q.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
rows=[]
for q in sorted(b.rglob('*')):
 if q.is_file() and q.name!='SHA256SUMS':
  assert '__pycache__' not in q.parts
  rows.append(hashlib.sha256(q.read_bytes()).hexdigest()+'  '+str(q.relative_to(b)))
(b/'SHA256SUMS').write_text('\n'.join(rows)+'\n')
print(json.dumps({n:hashlib.sha256((b/n).read_bytes()).hexdigest() for n in ['PLAN.json','SHA256SUMS']}))
