"""CPU-only reproduction of the published trainer's optimizer-budget formula."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

ARCHIVE = Path('/tmp/drm569-runtime')
SOURCE = Path('/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500')
DEST = Path(__file__).resolve().parents[1] / 'eval_out/drm569_update_budget_audit_20260904'


def main():
    # Execute only the archived pure estimator, not trainer imports or GPU code.
    tree = ast.parse((ARCHIVE / 'finetune_checkpoint.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_estimated_total_steps')
    scope = {'Any': object}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<archived-estimator>', 'exec'), scope)
    estimate = scope['_estimated_total_steps']
    def steps(epochs, groups, mean, cap, batch):
        return estimate(SimpleNamespace(epochs=epochs, global_batch_size=batch, max_steps=cap),
                        SimpleNamespace(total_groups=groups, mean_puzzle_examples=mean))
    assert steps(1750, 3, 3, 1750, 12) == 1312
    assert steps(3500, 3, 3, 1750, 12) == 1750
    assert steps(3200, 30, 3, 3200, 32) == 3200
    report = json.loads((SOURCE / 'output/run_report.json').read_text())
    rows = []
    for name, cohort in sorted(report['cohorts'].items()):
        meta = json.loads((Path(cohort['dataset_manifest']['ttt_data_path']) / 'train/dataset.json').read_text())
        groups, mean = meta['total_groups'], meta['mean_puzzle_examples']
        rows.append({'cohort': name, 'groups': groups, 'mean_support_pairs': mean,
                     'submitted_recipe_target_on_local_metadata': steps(1750, groups, mean, 1750, 12),
                     'local_recipe_target': steps(3500, groups, mean, 1750, 12),
                     'verified_saved_checkpoint': Path(cohort['adapted_checkpoint']).name})
    payload = {'scope': 'Counterfactual on frozen local cohort metadata, not hidden-run observations',
               'cohorts': rows,
               'submitted_recipe_total': sum(r['submitted_recipe_target_on_local_metadata'] for r in rows),
               'local_recipe_total': sum(r['local_recipe_target'] for r in rows),
               'archived_source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in ARCHIVE.iterdir() if p.is_file()}}
    DEST.mkdir(parents=True, exist_ok=True)
    for p in ARCHIVE.iterdir():
        if p.is_file():
            shutil.copy2(p, DEST / p.name)
    (DEST / 'audit.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
