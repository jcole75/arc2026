"""Build the evidence-selected DRM-only submission candidate."""
import ast
import json
from pathlib import Path

from create_drm_w1280_best_submission_notebook import build_code, _replace_once

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'notebooks/arc-2026-drm-audited-candidate.ipynb'


def build():
    code = build_code().split('if __name__ == "__main__":')[0]
    code = code.replace('arc2026-drm-w1280-code-20260814', 'arc2026-drm-audited-code-20260905')
    settings = {'DRM_TASK_GROUP_SIZE': '3', 'DRM_TTT_MAX_STEPS': '1750',
                'DRM_TTT_BATCH_SIZE': '12', 'DRM_TTT_AUGMENTATION_POOL_PER_PARENT': '0',
                'DRM_SEED': '20260817', 'DRM_EVAL_SEED': '20260817',
                'DRM_EVAL_BATCH_SIZE': '32', 'DRM_RESUME': 'false'}
    tree = ast.parse(code)
    config = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'USER_CONFIG' for t in n.targets))
    for key, value in zip(config.keys, config.values, strict=True):
        name = ast.literal_eval(key)
        if name in settings:
            old = ast.get_source_segment(code, value)
            code = _replace_once(code, f'"{name}": {old}', f'"{name}": {json.dumps(settings[name])}')
    code = code.replace('def main() -> int:', 'def run_drm_pipeline() -> int:', 1)
    code = _replace_once(code, '    drm_root = copy_code_dataset()',
                         '    drm_root = copy_code_dataset()\n    verify_runtime(drm_root)')
    code = _replace_once(code, '    checkpoint = resolve_checkpoint()',
                         '    checkpoint = resolve_checkpoint()\n'
                         '    assert sha256_file(checkpoint) == EXPECTED_CHECKPOINT_SHA')
    # Remove stale recipe comments inherited from the older g30 generator.
    start = code.index('# Proven width-1280')
    end = code.index('USER_CONFIG =', start)
    code = code[:start] + '# Provisional g3 candidate; not a proven explanation of the score gap.\n' + code[end:]
    plan = json.loads((Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904') / 'plan.json').read_text())
    code += '\nEXPECTED_RUNTIME_HASHES = ' + repr(plan['runtime_sha256']) + '\n'
    code += 'EXPECTED_CHECKPOINT_SHA = "d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00"\n'
    code += (ROOT / 'scripts/drm_submission_coverage.py').read_text() + '\n'
    code += '''
def verify_runtime(root):
    for relative, digest in EXPECTED_RUNTIME_HASHES.items():
        if sha256_file(root / relative) != digest:
            raise RuntimeError(f"Published runtime mismatch: {relative}")

def main():
    rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").lower() in {"1", "true", "yes"}
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    if not rerun:
        # Structural smoke only: no dataset copy, checkpoint load, pip or solver.
        smoke = {"status": "VISIBLE_FAST_COMPLETE", "solver_started": False,
                 "candidate_status": "BEST_GUESS_NOT_SCORED", "settings": USER_CONFIG}
        paths = sorted(Path('/kaggle/input').rglob('arc-agi_test_challenges.json'))
        if paths:
            challenges = json.loads(paths[0].read_text())
            placeholder = {k: [{"attempt_1": [], "attempt_2": []} for q in v['test']]
                           for k, v in challenges.items()}
            (WORKING_ROOT / 'submission.json').write_text(json.dumps(placeholder))
        (WORKING_ROOT / "visible_smoke.json").write_text(json.dumps(smoke, indent=2))
        print("VISIBLE_FAST_COMPLETE: neither training nor inference started")
        return 0
    # Reject stale inherited DRM overrides; apply one authoritative config.
    for key in list(os.environ):
        if key.startswith("DRM_"):
            del os.environ[key]
    os.environ.update({k: str(v) for k, v in USER_CONFIG.items()})
    run_drm_pipeline()
    report = json.loads((Path(os.environ["DRM_OUTPUT_DIR"]) / "run_report.json").read_text())
    challenges = json.loads(Path(report["challenge_path"]).read_text())
    submission = json.loads(Path(os.environ["DRM_SUBMISSION_PATH"]).read_text())
    coverage = summarize_coverage(challenges, submission, report)
    (WORKING_ROOT / "coverage_audit.json").write_text(json.dumps(coverage, indent=2))
    print("DRM_COVERAGE", json.dumps(coverage))
    if not coverage["full_drm_coverage"]:
        print("WARNING: partial DRM coverage; completed predictions preserved, not a full-coverage pass")
    return 0

if __name__ == "__main__":
    main()
'''
    compile(code, str(DEST), 'exec')
    return code


def main():
    code = build()
    doc = {'nbformat': 4, 'nbformat_minor': 5,
           'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                        'kaggle': {'accelerator': 'nvidiaL4', 'isGpuEnabled': True, 'isInternetEnabled': False}},
           'cells': [{'cell_type': 'markdown', 'metadata': {}, 'id': 'status',
                      'source': ['DRM W1280: group3, 1750-update cap, 3500 epochs, pool0 plus online augmentation, AIRV128/batch32. Best-guess candidate; score gap unresolved. Public structural smoke only; full hidden rerun.']},
                     {'cell_type': 'code', 'metadata': {}, 'id': 'runner', 'outputs': [],
                      'execution_count': None, 'source': code.splitlines(keepends=True)}]}
    DEST.write_text(json.dumps(doc, indent=2) + '\n')
    print(DEST)


if __name__ == '__main__':
    main()
