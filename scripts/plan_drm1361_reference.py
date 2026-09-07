"""Prepare exact-recipe reference metadata only; never launch or read labels."""
import ast
import hashlib
import json
from pathlib import Path


def main():
    notebook = Path('/tmp/drm1361-review/drm-w1280-airv128-group-30-3-2k-paper-run.ipynb')
    doc = json.loads(notebook.read_text())
    source = '\n'.join(''.join(c.get('source', [])) for c in doc['cells'])
    tree = ast.parse(source)
    config = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'USER_CONFIG' for t in n.targets))
    settings = {}
    for key, value in zip(config.keys, config.values, strict=True):
        name = ast.literal_eval(key)
        if name in {'DRM_OUTPUT_DIR', 'DRM_SUBMISSION_PATH', 'DRM_SCORE_REPORT_PATH'}:
            continue
        settings[name] = ast.literal_eval(value)
    assert settings['DRM_TASK_GROUP_SIZE'] == '30'
    assert settings['DRM_TTT_MAX_STEPS'] == '3200'
    assert settings['DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM'] == '128'
    root = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904')
    prior = json.loads((root / 'plan.json').read_text())
    result = {
        'status': 'PREPARED_NOT_LAUNCHED',
        'notebook_sha256': hashlib.sha256(notebook.read_bytes()).hexdigest(),
        'settings': settings, 'runtime_sha256': prior['runtime_sha256'],
        'challenge_path': prior['challenge_path'],
        'challenge_sha256': hashlib.sha256(Path(prior['challenge_path']).read_bytes()).hexdigest(),
        'reference_comparison': 'Exact 13.61 recipe versus completed exact 5.69 recipe on same dev30',
        'not_single_factor_ablation': True,
        'labels': 'Scorer-only after all generation freezes; no model or routing feedback',
        'hardware_difference': 'One RTX3090 instead of Kaggle L4x4',
        'launch_gate': 'External owner must release GPU; fresh full process and NVML checks required',
        'no_upload_or_submission_authorization': True,
    }
    target = Path('docs/experiments/drm1361_reference_plan_20260905.json')
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        with target.open('x') as handle:
            handle.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'runtime_sha256'}, indent=2))


if __name__ == '__main__':
    main()
