"""Validate a frozen coder-only recovery without weakening its denominator."""
import hashlib
import json
import math
from pathlib import Path

try:
    from opencode_rlm_pseudocode_handoff import _checked_panel, load_handoff
except ModuleNotFoundError:
    from scripts.opencode_rlm_pseudocode_handoff import _checked_panel, load_handoff


def validate_recovery(plan):
    spec = plan.get('recovery_cohort')
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError('recovery_cohort must be an object')
    bundle = Path(plan['_bundle']).resolve()

    def checked(name):
        relative = Path(spec[name])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('recovery files must be inside the immutable bundle')
        path = bundle / relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(bundle):
            raise ValueError(f'invalid recovery file: {name}')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec.get(name+'_sha256'):
            raise ValueError(f'recovery hash mismatch: {name}')
        return path, json.loads(raw)

    _, manifest = checked('manifest')
    handoff, _ = checked('handoff')
    original_path, original = checked('original_panel')
    _, clock = checked('teacher_clock')
    panel_path = Path(plan['challenges'])
    if not panel_path.is_absolute():
        panel_path = bundle / panel_path
    panel_bytes = panel_path.read_bytes()
    panel = _checked_panel(json.loads(panel_bytes))
    original = _checked_panel(original)
    load_handoff(handoff,panel_bytes)
    if manifest.get('schema') != 'opencode-pseudocode-recovery-cohort-v1':
        raise ValueError('unknown recovery manifest')
    for key in ('query_labels_deployed','query_outputs_available','modifies_original_run'):
        if manifest.get(key) is not False:
            raise ValueError(f'unsafe recovery manifest: {key}')
    if (manifest.get('original_task_denominator') != len(original)
            or manifest.get('original_query_count') != sum(len(t['test']) for t in original.values())
            or manifest.get('coder_cohort_tasks') != len(panel)
            or manifest.get('included_task_ids') != sorted(panel)
            or set(manifest.get('excluded_task_reasons',{})) != set(original)-set(panel)):
        raise ValueError('recovery denominator or task coverage differs')
    if any(key not in original or task != original[key] for key,task in panel.items()):
        raise ValueError('recovery panel is not an unchanged subset')
    if (manifest.get('cohort_panel_sha256') != hashlib.sha256(panel_bytes).hexdigest()
            or manifest.get('handoff_sha256') != spec['handoff_sha256']
            or manifest.get('source',{}).get('original_panel_sha256') != spec['original_panel_sha256']):
        raise ValueError('recovery source bindings differ')
    start,finish = clock.get('container_create_invoked_unix',clock.get('container_create_invoked')),clock.get('terminal_unix')
    if not all(isinstance(v,(int,float)) and math.isfinite(v) and v>0 for v in (start,finish)) or finish<=start:
        raise ValueError('full startup-inclusive teacher clock is required')
    source = manifest.get('source',{})
    panel_start,task_finish = source.get('teacher_panel_started_unix'),source.get('teacher_tasks_finished_unix')
    if (not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (panel_start,task_finish))
            or start>panel_start or finish<task_finish or clock.get('stage')!='teacher27'):
        raise ValueError('teacher clock must cover the full original panel')
    return {'handoff':str(handoff),'handoff_sha256':spec['handoff_sha256'],
            'original_panel':str(original_path),'original_task_denominator':len(original),
            'coder_cohort_tasks':len(panel),'excluded_task_ids':sorted(set(original)-set(panel)),
            'teacher_startup_inclusive_seconds':finish-start,
            'query_labels_deployed':False,'official_score_claimed':False}
