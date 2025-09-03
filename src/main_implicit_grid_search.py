#!/usr/bin/env python3
"""Driver for implicit grid search using list-valued parameters in MODEL_SETTINGS.

Workflow:
1. Import MODEL_SETTINGS from config and expand combinations via expand_model_configurations.
2. For each combination: override config.MODEL_SETTINGS in-memory, run src.main.main() once.
3. After run, attempt to extract a score (heuristic) and duration.
4. Collect results and emit HTML + JSON report via implicit_grid_reporting.

Notes:
- This lightweight approach runs combinations serially in one process. If a run mutates
  global state beyond MODEL_SETTINGS, you may need to reset more fields.
- Each run re-imports src.main to call main(); we guard with reload to minimize cross-run leakage.
"""
from __future__ import annotations
import time, copy, importlib, argparse, traceback, os
from typing import List, Dict, Any

from .modules import config as config_mod
from .modules.config import expand_model_configurations, MODEL_SETTINGS
from .modules.implicit_grid_reporting import write_reports, extract_score_from_latest_run, calculate_arc_scores


def run_single_combination(expanded_settings: Dict[str, Any], combination_id: int) -> Dict[str, Any]:
    """Run one configuration combination, returning metadata dict."""
    # Backup original
    original = copy.deepcopy(config_mod.MODEL_SETTINGS)
    config_mod.MODEL_SETTINGS.clear()
    for k, v in expanded_settings.items():
        config_mod.MODEL_SETTINGS[k] = v

    start = time.time()
    status = 'success'
    error = None
    score = None
    submission_path = None
    try:
        # Reload main to ensure fresh globals inside main module if needed
        main_module = importlib.import_module('src.main')
        importlib.reload(main_module)
        # Execute
        if hasattr(main_module, 'main'):
            main_module.main()
        else:
            raise RuntimeError('src.main.main not found')
        # Try extracting heuristic score from logs first (fallback)
        log_score = extract_score_from_latest_run()
        # Submission location (heuristic)
        submission_path = getattr(config_mod, 'SUBMISSION_PATH', None) or '/kaggle/working/submission.json'
        
        # Calculate proper ARC scores from submission file
        if submission_path and os.path.exists(submission_path):
            score = calculate_arc_scores(submission_path)
        else:
            # Fallback to log-based score if available
            score = {'top1_score': log_score} if log_score is not None else None
    except Exception as e:
        status = 'failed'
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        # Restore original settings so next run gets a clean base
        config_mod.MODEL_SETTINGS.clear()
        for k, v in original.items():
            config_mod.MODEL_SETTINGS[k] = v
    duration = time.time() - start
    return {
        'combination_id': combination_id,
        'parameters_used': {},  # filled later by caller
        'status': status,
        'duration_sec': duration,
        'score': score,
        'submission_path': submission_path,
        'error': error,
    }


def main():
    ap = argparse.ArgumentParser(description='Implicit Grid Search Runner')
    ap.add_argument('--report-prefix', default='implicit_grid_search', help='Base filename (without extension) for reports')
    ap.add_argument('--max-combinations', type=int, default=None, help='Limit number of combinations')
    args = ap.parse_args()

    combinations = expand_model_configurations(config_mod.MODEL_SETTINGS)
    if args.max_combinations is not None:
        combinations = combinations[:args.max_combinations]

    print(f"📊 Implicit grid search: {len(combinations)} combinations detected")

    results: List[Dict[str, Any]] = []
    for combo in combinations:
        cid = combo['combination_id']
        params_used = combo['parameters_used']
        print(f"\n▶ Running combination {cid}: {params_used}")
        run_meta = run_single_combination(combo['model_settings'], cid)
        run_meta['parameters_used'] = params_used
        print(f"   ↳ Status: {run_meta['status']} | Score: {run_meta['score']} | Duration: {run_meta['duration_sec']:.1f}s")
        if run_meta.get('error'):
            print(f"   ⚠ Error: {run_meta['error']}")
        results.append(run_meta)

    # Build report
    run_id = time.strftime('%Y%m%d_%H%M%S')
    paths = write_reports('Implicit Grid Search', run_id, results, args.report_prefix)
    print(f"\n📝 Reports written: {paths['html']} | {paths['json']}")
    # Simple best summary
    successful = [r for r in results if r['status'] == 'success' and isinstance(r.get('score'), dict) and r.get('score', {}).get('top1_score') is not None]
    if successful:
        best = max(successful, key=lambda r: r['score']['top1_score'])
        scores = best['score']
        print(f"🏆 Best combination: {best['combination_id']}")
        print(f"   Top-1: {scores['top1_score']:.4f} | Top-2: {scores['top2_score']:.4f}")
        print(f"   Pixel Acc (Top-1): {scores['pixel_acc_top1']:.4f} | Pixel Acc (Top-2): {scores['pixel_acc_top2']:.4f}")
        print(f"   Test Cases: {scores['num_test_cases']} | Params: {best['parameters_used']}")

if __name__ == '__main__':
    main()
